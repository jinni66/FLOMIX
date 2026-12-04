from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from router.router_config import FEATURES, MODELS
from adapter.router_header_features import extract_router_header_features
from inference.run_confidence_cascade_mint import (
    etbert_stage, cnn_stage, longflow_statistics_task, parallel_extract,
    pcap_index, tree_stage,
)

TREE_MODELS = ("DT", "RF", "XGB")


def header_router_task(item):
    flow_id, pcap_path = item
    feature = extract_router_header_features(str(pcap_path), validate=False)
    if feature is not None:
        feature["flow_id"] = str(flow_id)
    return feature


def parse_args():
    p = argparse.ArgumentParser(description="Run one-shot pre-routed, parallel MINT on final_test.")
    p.add_argument("--dataset", default="app-2023")
    p.add_argument("--manifest", type=Path, default=None,
                   help="validated manifest; defaults to data/splits/<dataset>/router_development_manifest_valid.csv")
    p.add_argument("--router-dir", type=Path, default=None)
    p.add_argument("--cnn-gpu", type=int, default=0)
    p.add_argument("--etbert-gpu", type=int, default=1)
    p.add_argument("--cnn-batch-size", type=int, default=1)
    p.add_argument("--etbert-batch-size", type=int, default=1)
    p.add_argument("--etbert-seq-length", type=int, default=None,
                   help="override the promoted checkpoint sequence length")
    p.add_argument("--cnn-instances", type=int, default=1)
    p.add_argument("--etbert-instances", type=int, default=1)
    p.add_argument("--statistical-workers", type=int, default=24)
    p.add_argument("--feature-workers", type=int, default=24)
    p.add_argument("--longflow-workers", type=int, default=24)
    p.add_argument("--long-flow-packet-threshold", type=int, default=None,
                   help="optional MINT-LF guard; guarded long flows bypass the router")
    p.add_argument("--longflow-model", choices=("CNN", "ETBERT"), default="ETBERT")
    p.add_argument("--disable-overlap-router-feature-extraction", action="store_true",
                   help="extract shared statistics and Router header features serially (debug/CPU-contention mode)")
    p.add_argument("--etbert-root", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args()


def run_timed(function, *args):
    started = time.perf_counter()
    value = function(*args)
    return value, time.perf_counter() - started


def route_once(frame, router_dir):

    package_path = router_dir / "pre_router.pkl"
    sequence_path = router_dir / "sequence_router.pt"
    multitask_path = router_dir / "multitask_router.pt"
    anchor_safe_path = router_dir / "anchor_safe_router.pt"
    additional_group_path = router_dir / "additional_group_router.pt"
    cluster_path = router_dir / "correct_flow_cluster_router.pkl"
    contrastive_cluster_path = router_dir / "contrastive_cluster_router.pkl"
    reliability_gated_path = router_dir / "reliability_gated_router.pkl"
    shared_statistics_gmm_path = router_dir / "shared_statistics_gmm_router.pkl"
    simple_baseline_path = router_dir / "simple_router_baseline.pkl"
    if simple_baseline_path.exists():
        package = joblib.load(simple_baseline_path)
        X = frame[list(package["features"])].replace([np.inf, -np.inf], np.nan)
        X = X.fillna(pd.Series(package.get("impute_values", {}))).fillna(0.0).astype(np.float32)
        values = package["scaler"].transform(X)
        if package["kind"] == "kmeans":
            cluster = package["model"].predict(values)
            selected = np.asarray([package["cluster_models"][int(item)] for item in cluster], dtype=str)
        else:
            selected = package["model"].predict(values).astype(str)
        return selected, selected.copy(), np.ones(len(selected), dtype=float)
    if (contrastive_cluster_path.exists() or reliability_gated_path.exists()
            or shared_statistics_gmm_path.exists()):
        from scipy.special import expit
        if reliability_gated_path.exists():
            package = joblib.load(reliability_gated_path)
        elif contrastive_cluster_path.exists():
            package = joblib.load(contrastive_cluster_path)
        else:
            package = joblib.load(shared_statistics_gmm_path)
        X = frame[list(package["features"])].replace([np.inf, -np.inf], np.nan)
        X = X.fillna(pd.Series(package.get("impute_values", {}))).fillna(0.0).astype(np.float32)
        values = package["scaler"].transform(X)
        order = list(package["model_order"])
        probabilities = {}
        for name in order:
            log_odds = (package["positive_models"][name].score_samples(values)
                        - package["negative_models"][name].score_samples(values)
                        + np.log(float(package["priors"][name]) / (1.0 - float(package["priors"][name]))))
            raw_probability = expit(np.clip(log_odds, -40.0, 40.0))
            probabilities[name] = package["calibrators"][name].predict_proba(raw_probability.reshape(-1, 1))[:, 1]
        matrix = np.column_stack([probabilities[name] for name in order])
        if package.get("selection_rule") in (
                "per_expert_reliability_gate_then_lowest_cost",
                "per_expert_reliability_thresholds_then_lowest_cost"):
            thresholds = package["reliability_thresholds"]
            eligible = matrix >= np.asarray([float(thresholds[name]) for name in order])
            selected_values = []
            for row, score in zip(eligible, matrix):
                candidates = [name for name, yes in zip(order, row) if yes]
                if candidates:
                    selected_values.append(min(candidates, key=lambda name: (package["model_costs"][name], name)))
                else:
                    best = score.max()
                    candidates = [name for name, value in zip(order, score) if value == best]
                    selected_values.append(min(candidates, key=lambda name: (package["model_costs"][name], name)))
            selected = np.asarray(selected_values, dtype=str)
        else:
            eligible = matrix >= matrix.max(axis=1, keepdims=True) - float(package["epsilon"])
            selected = np.asarray([
                min((name for name, yes in zip(order, row) if yes), key=lambda name: (package["model_costs"][name], name))
                for row in eligible
            ], dtype=str)
        confidence = np.asarray([probabilities[name][row] for row, name in enumerate(selected)], dtype=float)
        return selected, selected.copy(), confidence
    if cluster_path.exists():
        package = joblib.load(cluster_path)
        X = frame[list(package["features"])].replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0.0).astype(np.float32)
        values = package["scaler"].transform(X)
        order = list(package["cost_order"])
        scores, components, probabilities = {}, {}, {}
        for model_name in order:
            model = package["models"][model_name]
            score = model.score_samples(values)
            scores[model_name] = score
            components[model_name] = model.predict(values)
            quantiles = np.asarray(package["score_quantiles"][model_name], dtype=float)
            membership = np.interp(score, quantiles, np.linspace(0.0, 1.0, len(quantiles)), left=0.0, right=1.0)
            calibrator = package.get("fallback_calibrators", {}).get(model_name)
            probabilities[model_name] = (calibrator.predict_proba(membership.reshape(-1, 1))[:, 1]
                                         if calibrator is not None else np.full(len(frame), float(package.get("fallback_base_rates", {}).get(model_name, 0.0))))
        selected = np.empty(len(frame), dtype=object)
        raw = np.empty(len(frame), dtype=object)
        confidence = np.empty(len(frame), dtype=float)
        for row in range(len(frame)):
            accepted = []
            for model_name in order:
                component = int(components[model_name][row])
                metadata = package["cluster_metadata"][model_name][str(component)]
                if metadata["accepted"] and scores[model_name][row] >= float(metadata["density_threshold"]):
                    accepted.append((model_name, float(metadata.get("val_relative_gain", 0.0)),
                                     float(metadata["val_precision"]), component))
            if accepted:
                if package.get("selection_mode") == "reference_advantage":
                    model_name, gain, quality, component = sorted(
                        accepted, key=lambda item: (-item[1], package["model_costs"][item[0]], item[0]),
                    )[0]
                    selected[row], raw[row], confidence[row] = model_name, "{}:cluster{}".format(model_name, component), gain
                else:
                    model_name, gain, quality, component = accepted[0]
                    selected[row], raw[row], confidence[row] = model_name, "{}:cluster{}".format(model_name, component), quality
            else:
                if package.get("selection_mode") == "reference_advantage":
                    selected[row] = package["reference_model"]
                    raw[row] = "reference_fallback"
                    confidence[row] = 0.0
                    continue
                probability, _, model_name = sorted(
                    ((probabilities[name][row], package["model_costs"][name], name) for name in order),
                    key=lambda item: (-item[0], item[1], item[2]),
                )[0]
                selected[row], raw[row], confidence[row] = model_name, "membership_fallback", probability
        return selected.astype(str), raw.astype(str), confidence
    if additional_group_path.exists():
        import torch
        from router.sequence_router_model import HeaderSequenceRouter
        package = torch.load(additional_group_path, map_location="cpu")
        length = frame[list(package["length_features"])].to_numpy(np.float32)
        iat = frame[list(package["iat_features"])].to_numpy(np.float32)
        sequence = np.stack([length, iat], axis=1)
        global_x = frame[list(package["global_features"])].to_numpy(np.float32)
        global_x = (global_x - np.asarray(package["global_mean"], dtype=np.float32)) / np.asarray(package["global_std"], dtype=np.float32)
        model = HeaderSequenceRouter(global_x.shape[1], len(package["classes"]), package["channels"], package["dropout"])
        model.load_state_dict(package["state_dict"]); model.eval()
        with torch.no_grad():
            probability = torch.softmax(model(torch.from_numpy(sequence), torch.from_numpy(global_x)), dim=1).numpy()
        raw = np.asarray(package["classes"], dtype=str)[probability.argmax(axis=1)]
        selected = np.where(raw == "UNRESOLVED", package["unresolved_model"], raw).astype(str)
        return selected, raw, probability.max(axis=1)
    if anchor_safe_path.exists():
        import torch
        from router.sequence_router_model import MultiTaskHeaderCorrectnessRouter
        package = torch.load(anchor_safe_path, map_location="cpu")
        calibrators_path = router_dir / "anchor_calibrators.pkl"
        if not calibrators_path.exists():
            raise FileNotFoundError("Missing calibrated correctness heads: {}".format(calibrators_path))
        calibrators = joblib.load(calibrators_path)
        length = frame[list(package["length_features"])].to_numpy(np.float32)
        iat = frame[list(package["iat_features"])].to_numpy(np.float32)
        sequence = np.stack([length, iat], axis=1)
        global_x = frame[list(package["global_features"])].to_numpy(np.float32)
        global_x = (global_x - np.asarray(package["global_mean"], dtype=np.float32)) / np.asarray(package["global_std"], dtype=np.float32)
        model = MultiTaskHeaderCorrectnessRouter(global_x.shape[1], len(package["models"]), package["channels"], package["dropout"])
        model.load_state_dict(package["state_dict"]); model.eval()
        with torch.no_grad():
            raw_probability = torch.sigmoid(model(torch.from_numpy(sequence), torch.from_numpy(global_x))).numpy()
        probability = raw_probability.copy()
        for index, model_name in enumerate(package["models"]):
            calibrator = calibrators.get(model_name)
            if calibrator is not None:
                probability[:, index] = calibrator.predict_proba(raw_probability[:, [index]])[:, 1]
        anchor = package["anchor_model"]
        selected = np.full(len(frame), anchor, dtype=object)
        assigned = np.zeros(len(frame), dtype=bool)
        order = sorted((name for name in package["models"] if name != anchor),
                       key=lambda name: (package["model_costs"][name], name))
        for model_name in order:
            score = probability[:, list(package["models"]).index(model_name)]
            take = (~assigned) & (score >= float(package["thresholds"][model_name]))
            selected[take] = model_name
            assigned[take] = True
        confidence = np.asarray([
            probability[row, list(package["models"]).index(model_name)]
            for row, model_name in enumerate(selected)
        ])
        return selected.astype(str), selected.astype(str).copy(), confidence
    if multitask_path.exists():
        import torch
        from router.sequence_router_model import MultiTaskHeaderCorrectnessRouter
        package = torch.load(multitask_path, map_location="cpu")
        length = frame[list(package["length_features"])].to_numpy(np.float32); iat = frame[list(package["iat_features"])].to_numpy(np.float32)
        sequence = np.stack([length, iat], axis=1); global_x = frame[list(package["global_features"])].to_numpy(np.float32)
        global_x = (global_x - np.asarray(package["global_mean"], dtype=np.float32)) / np.asarray(package["global_std"], dtype=np.float32)
        model = MultiTaskHeaderCorrectnessRouter(global_x.shape[1], len(package["models"]), package["channels"], package["dropout"])
        model.load_state_dict(package["state_dict"]); model.eval()
        with torch.no_grad(): probability = torch.sigmoid(model(torch.from_numpy(sequence), torch.from_numpy(global_x))).numpy()
        costs = np.asarray([package["model_costs"][name] for name in package["models"]], dtype=np.float32); utility = probability - float(package["lambda"]) * costs / costs.max()
        selected = np.asarray(package["models"], dtype=str)[utility.argmax(axis=1)]
        return selected, selected.copy(), probability.max(axis=1)
    group_path = router_dir / "group_aware_router.pkl"
    detector_path = router_dir / "group_detectors.pkl"
    correctness_path = router_dir / "model_correctness_router.pkl"
    if correctness_path.exists():
        package = joblib.load(correctness_path); X = frame[list(package["features"])]
        selected = np.full(len(X), package["unresolved_model"], dtype=object)
        raw = np.full(len(X), "UNRESOLVED", dtype=object); assigned = np.zeros(len(X), dtype=bool); scores = {}
        for model in package["model_order"]:
            probability = package["detectors"][model].predict_proba(X); classes = list(package["detectors"][model].classes_)
            scores[model] = probability[:, classes.index(1)] if 1 in classes else np.zeros(len(X))
            take = (~assigned) & (scores[model] >= float(package["thresholds"][model]))
            selected[take], raw[take], assigned[take] = model, model, True
        confidence = np.asarray([scores[str(model)][i] if str(model) in scores else 0.0 for i, model in enumerate(selected)])
        return selected.astype(str), raw.astype(str), confidence
    if detector_path.exists():
        package = joblib.load(detector_path); X = frame[list(package["features"])]
        selected = np.full(len(X), package["unresolved_model"], dtype=object)
        raw = np.full(len(X), "UNRESOLVED", dtype=object); assigned = np.zeros(len(X), dtype=bool); scores = {}
        for model in package["model_order"]:
            probability = package["detectors"][model].predict_proba(X); classes = list(package["detectors"][model].classes_)
            scores[model] = probability[:, classes.index(1)] if 1 in classes else np.zeros(len(X))
            take = (~assigned) & (scores[model] >= float(package["thresholds"][model]))
            selected[take], raw[take], assigned[take] = model, model, True
        confidence = np.asarray([scores[str(model)][i] if str(model) in scores else 0.0 for i, model in enumerate(selected)])
        return selected.astype(str), raw.astype(str), confidence
    if group_path.exists():
        package = joblib.load(group_path)
        probability = package["model"].predict_proba(frame[list(package["features"])])
        raw = package["model"].classes_[probability.argmax(axis=1)].astype(str)
        selected = np.where(raw == "UNRESOLVED", package["unresolved_model"], raw).astype(str)
        return selected, raw, probability.max(axis=1)
    if sequence_path.exists():
        import torch
        from router.sequence_router_model import HeaderSequenceRouter
        package = torch.load(sequence_path, map_location="cpu")
        length = frame[list(package["length_features"])].to_numpy(np.float32)
        iat = frame[list(package["iat_features"])].to_numpy(np.float32)
        sequence = np.stack([length, iat], axis=1)
        global_x = frame[list(package["global_features"])].to_numpy(np.float32)
        global_x = (global_x - np.asarray(package["global_mean"], dtype=np.float32)) / np.asarray(package["global_std"], dtype=np.float32)
        model = HeaderSequenceRouter(global_x.shape[1], len(package["classes"]), package["channels"], package["dropout"])
        model.load_state_dict(package["state_dict"]); model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(sequence), torch.from_numpy(global_x))
            probability = torch.softmax(logits, dim=1).numpy()
        raw = np.asarray(package["classes"], dtype=str)[probability.argmax(axis=1)]
        confidence = probability.max(axis=1)
        selected = np.where(confidence >= float(package["threshold"]), raw, package["fallback_model"]).astype(str)
        return selected, raw, confidence
    if package_path.exists():
        package = joblib.load(package_path)
        X = frame[list(package["features"])]
        if package.get("policy_type") in {"oracle_cost_aware", "header_sequence_oracle_cost"}:
            probability = package["model"].predict_proba(X)
            selected = package["model"].classes_[probability.argmax(axis=1)].astype(str)
            return selected, selected.copy(), probability.max(axis=1)
        if package.get("policy_type") == "correctness_aware":
            selected = np.full(len(X), package["fallback_model"], dtype=object)
            raw = np.full(len(X), "fallback", dtype=object)
            assigned = np.zeros(len(X), dtype=bool)
            probabilities = {}
            for model in package["candidate_models"]:
                gate = package["gate_models"][model]
                probability = gate.predict_proba(X)
                classes = list(gate.classes_)
                probabilities[model] = probability[:, classes.index(1)] if 1 in classes else np.zeros(len(X), dtype=float)
            for model in package["candidate_models"]:
                take = ~assigned & (probabilities[model] >= float(package["thresholds"][model]))
                selected[take], raw[take], assigned[take] = model, model, True
            confidence = np.asarray([probabilities[str(model)][i] for i, model in enumerate(selected)], dtype=float)
            return selected.astype(str), raw.astype(str), confidence
        probability = package["model"].predict_proba(X)
        raw = package["model"].classes_[probability.argmax(axis=1)].astype(str)
        confidence = probability.max(axis=1)
        selected = np.where(confidence >= float(package["threshold"]), raw, package["fallback_model"]).astype(str)
        return selected, raw, confidence

    router = MINTRouter(str(router_dir))
    selected = np.asarray(router.route_batch(frame[FEATURES]), dtype=str)
    return selected, selected.copy(), np.ones(len(selected), dtype=float)


HEADER_ROUTER_POLICIES = {
    "contrastive_correct_flow_cluster_router",
    "reliability_gated_contrastive_router",
    "simple_router_baseline",
}


def load_router_package(router_dir):

    simple_baseline_path = router_dir / "simple_router_baseline.pkl"
    contrastive_cluster_path = router_dir / "contrastive_cluster_router.pkl"
    reliability_gated_path = router_dir / "reliability_gated_router.pkl"
    shared_statistics_gmm_path = router_dir / "shared_statistics_gmm_router.pkl"
    if simple_baseline_path.exists():
        return joblib.load(simple_baseline_path)
    if contrastive_cluster_path.exists():
        return joblib.load(contrastive_cluster_path)
    if reliability_gated_path.exists():
        return joblib.load(reliability_gated_path)
    if shared_statistics_gmm_path.exists():
        return joblib.load(shared_statistics_gmm_path)
    legacy_path = router_dir / "pre_router.pkl"
    if legacy_path.exists():
        return joblib.load(legacy_path)
    return None


def router_needs_header_features(router_dir):
    package = load_router_package(router_dir)
    return package is not None and package.get("policy_type") in HEADER_ROUTER_POLICIES


def extract_header_features(flow_ids, index, workers):
    extracted = parallel_extract(
        [(flow_id, index[str(flow_id)]) for flow_id in flow_ids], header_router_task, workers,
    )
    return pd.DataFrame([item for item in extracted if item is not None])


def enrich_header_router_features(frame, index, router_dir, workers, extracted_headers=None):


    package = load_router_package(router_dir)
    if package is None:
        return frame
    if package.get("policy_type") not in HEADER_ROUTER_POLICIES:
        return frame
    headers = (extract_header_features(frame["flow_id"].astype(str), index, workers)
               if extracted_headers is None else extracted_headers.copy())
    if not headers.empty:
        headers["flow_id"] = headers["flow_id"].astype(str)
        headers = headers.loc[headers["flow_id"].isin(frame["flow_id"].astype(str))].copy()
    expected = set(frame["flow_id"].astype(str))
    actual = set(headers.get("flow_id", pd.Series(dtype=str)).astype(str))
    if len(headers) != len(frame) or actual != expected:
        missing = sorted(expected.difference(actual))
        raise RuntimeError("Header Router feature extraction missed {} final-test flows: {}".format(len(missing), missing[:5]))


    extra_columns = [name for name in headers.columns if name == "flow_id" or name not in frame.columns]
    return frame.merge(headers[extra_columns], on="flow_id", how="inner", validate="one_to_one")


def prediction_frame(model, source, labels):
    if source.empty:
        return pd.DataFrame(columns=["flow_id", "label", "pred", "model"])
    result = source[["flow_id", "pred"]].copy()
    result["flow_id"] = result["flow_id"].astype(str)
    result["label"] = result["flow_id"].map(labels)
    if result["label"].isna().any() or result["flow_id"].duplicated().any():
        raise RuntimeError("{} branch produced invalid flow IDs".format(model))
    result["model"] = model
    return result[["flow_id", "label", "pred", "model"]]


def final_test_index(manifest: Path):

    if not manifest.exists():
        raise FileNotFoundError("Missing validated manifest: {}. Run build/validate_flow_manifest.py first.".format(manifest))
    frame = pd.read_csv(manifest, dtype={"flow_id": str})
    required = {"flow_id", "label", "partition", "pcap_path"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Manifest misses {}".format(sorted(missing)))
    frame = frame.loc[frame["partition"].eq("final_test")].copy()
    if frame.empty or frame["flow_id"].duplicated().any():
        raise ValueError("Validated manifest has no final_test flows or duplicate flow IDs")
    absent = [path for path in frame["pcap_path"] if not Path(path).is_file()]
    if absent:
        raise FileNotFoundError("Manifest references missing PCAP: {}".format(absent[0]))
    return (dict(zip(frame["flow_id"].astype(str), frame["pcap_path"].map(Path))),
            dict(zip(frame["flow_id"].astype(str), frame["label"].astype(str))))


def validate_expert_label_vocabularies(model_dir: Path, expected_labels):


    expected = set(map(str, expected_labels))
    for name, filename in {"DT": "dt.pkl", "RF": "rf_best.pkl", "XGB": "xgb_best.pkl"}.items():
        path = model_dir / filename
        if not path.exists():
            raise FileNotFoundError("Missing {} checkpoint: {}".format(name, path))
        checkpoint = joblib.load(path)
        encoder = checkpoint.get("label_encoder")
        if encoder is None:
            continue
        actual = set(map(str, encoder.classes_))
        if actual != expected:
            raise RuntimeError(
                "{} checkpoint label set does not match final-test labels. "
                "Checkpoint-only labels: {}; test-only labels: {}. "
                "Rebuild and retrain models/{}/{} for this dataset.".format(
                    name, sorted(actual - expected)[:8], sorted(expected - actual)[:8], model_dir.name, name)
            )
    cnn_path = model_dir / "cnn_best.pt"
    if not cnn_path.exists():
        raise FileNotFoundError("Missing CNN checkpoint: {}".format(cnn_path))
    import torch
    cnn_checkpoint = torch.load(cnn_path, map_location="cpu")
    actual = set(map(str, cnn_checkpoint.get("classes", [])))
    if actual and actual != expected:
        raise RuntimeError(
            "CNN checkpoint label set does not match final-test labels. "
            "Checkpoint-only labels: {}; test-only labels: {}. "
            "Rebuild and retrain models/{}/cnn_best.pt for this dataset.".format(
                sorted(actual - expected)[:8], sorted(expected - actual)[:8], model_dir.name)
        )
    label_map_path = ROOT / "outputs" / "training_datasets" / model_dir.name / "etbert" / "label_mapping.json"
    if not label_map_path.exists():
        raise FileNotFoundError("Missing ET-BERT label mapping: {}".format(label_map_path))
    actual = set(map(str, json.loads(label_map_path.read_text(encoding="utf-8")).keys()))
    if actual != expected:
        raise RuntimeError(
            "ET-BERT label mapping does not match final-test labels. "
            "Mapping-only labels: {}; test-only labels: {}. "
            "Rebuild the app-specific ET-BERT dataset and checkpoint.".format(
                sorted(actual - expected)[:8], sorted(expected - actual)[:8])
        )


def main():
    args = parse_args()
    if min(args.cnn_batch_size, args.etbert_batch_size, args.cnn_instances, args.etbert_instances,
           args.statistical_workers, args.feature_workers, args.longflow_workers) < 1:
        raise ValueError("batch sizes, instances, and worker counts must be at least one")
    router_dir = args.router_dir or ROOT / "router_models" / "parallel_mint" / args.dataset


    policy_paths = (
        router_dir / "contrastive_cluster_policy.json",
        router_dir / "reliability_gated_policy.json",
        router_dir / "shared_statistics_gmm_policy.json",
        router_dir / "per_expert_reliability_policy.json",
        router_dir / "simple_router_baseline_policy.json",
        router_dir / "parallel_mint_policy.json",
    )
    if not any(path.exists() for path in policy_paths):
        raise FileNotFoundError(
            "Missing a Router policy file in {}. Train the Contrastive Router, "
            "a simple baseline, or the legacy one-shot baseline first.".format(router_dir)
        )
    if not any((router_dir / name).exists() for name in (
        "contrastive_cluster_router.pkl", "reliability_gated_router.pkl",
        "shared_statistics_gmm_router.pkl", "simple_router_baseline.pkl", "pre_router.pkl"
    )):
        raise FileNotFoundError("Missing a Router package in {}".format(router_dir))
    output = args.output_dir or ROOT / "outputs" / "results" / "parallel_routed_mint" / args.dataset


    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    manifest = args.manifest or ROOT / "data" / "splits" / args.dataset / "router_development_manifest_valid.csv"
    index, labels = final_test_index(manifest)
    if not index:
        raise FileNotFoundError("No final-test PCAPs found for {}".format(args.dataset))
    model_dir = ROOT / "models" / args.dataset
    validate_expert_label_vocabularies(model_dir, labels.values())
    guard_threshold = args.long_flow_packet_threshold
    jobs = [(flow_id, labels[flow_id], str(path), guard_threshold) for flow_id, path in index.items()]
    needs_header = router_needs_header_features(router_dir)
    header_feature_time = 0.0
    header_features_overlapped = False
    preextracted_headers = None


    if needs_header and guard_threshold is None and not args.disable_overlap_router_feature_extraction:
        with ThreadPoolExecutor(max_workers=2) as executor:
            statistical_future = executor.submit(
                run_timed, parallel_extract, jobs, longflow_statistics_task, args.statistical_workers,
            )
            header_future = executor.submit(
                run_timed, extract_header_features, list(index), index, args.feature_workers,
            )
            guarded, feature_time = statistical_future.result()
            preextracted_headers, header_feature_time = header_future.result()
        header_features_overlapped = True
    else:
        guarded, feature_time = run_timed(
            parallel_extract, jobs, longflow_statistics_task,
            args.longflow_workers if guard_threshold is not None else args.statistical_workers,
        )
    active = pd.DataFrame([row["feature"] for row in guarded if row["kind"] == "short"])
    long_ids = [row["flow_id"] for row in guarded if row["kind"] == "long"]
    if active.empty and not long_ids:
        raise RuntimeError("No valid flow produced router features")
    if not active.empty:
        missing = set(FEATURES).difference(active.columns)
        if missing:
            raise ValueError("Router feature extraction misses {}".format(sorted(missing)))
        route_started = time.perf_counter()
        active = enrich_header_router_features(
            active, index, router_dir, args.feature_workers, preextracted_headers,
        )
        header_merge_time = time.perf_counter() - route_started
        decision_started = time.perf_counter()
        active["selected_model"], active["router_raw_model"], active["router_confidence"] = route_once(active, router_dir)
        router_decision_time = time.perf_counter() - decision_started


        router_time = (header_feature_time if header_features_overlapped else header_merge_time) + router_decision_time
    else:
        active = pd.DataFrame(columns=["flow_id", "label", "selected_model", *FEATURES])
        router_time = router_decision_time = 0.0
    if long_ids:
        long = pd.DataFrame({"flow_id": long_ids, "label": [labels[item] for item in long_ids],
                             "selected_model": args.longflow_model, "router_raw_model": "longflow_guard",
                             "router_confidence": np.nan})
        assignments = pd.concat([active[["flow_id", "label", "selected_model", "router_raw_model", "router_confidence"]], long], ignore_index=True)
    else:
        assignments = active[["flow_id", "label", "selected_model", "router_raw_model", "router_confidence"]].copy()
    assignments["flow_id"] = assignments["flow_id"].astype(str)
    if assignments["flow_id"].duplicated().any() or set(assignments["flow_id"]) != set(index):
        raise RuntimeError("Router assignments do not cover each final-test flow exactly once")
    assignments.to_csv(output / "router_assignments.csv", index=False)

    predicted = []
    branch_times = {}
    tree_inputs = {model: active.loc[active["selected_model"].eq(model)].copy() for model in TREE_MODELS}

    cnn_input = assignments.loc[assignments["selected_model"].eq("CNN"), ["flow_id", "label"]].copy()
    etbert_input = assignments.loc[assignments["selected_model"].eq("ETBERT"), ["flow_id", "label"]].copy()


    with ThreadPoolExecutor(max_workers=len(MODELS)) as executor:
        futures = {}
        for model, part in tree_inputs.items():
            if not part.empty:
                futures[model] = executor.submit(run_timed, tree_stage, model, part, model_dir)
        if not cnn_input.empty:
            futures["CNN"] = executor.submit(run_timed, cnn_stage, args.dataset, cnn_input, index, model_dir,
                                             args.cnn_gpu, args.cnn_batch_size, args.feature_workers,
                                             args.cnn_instances, output)
        if not etbert_input.empty:
            futures["ETBERT"] = executor.submit(run_timed, etbert_stage, args, etbert_input, index, output)
        for model, future in futures.items():
            raw, elapsed = future.result()
            if model in TREE_MODELS:
                part = tree_inputs[model]
                pred, _confidence, _margin, _entropy = raw
                raw = pd.DataFrame({"flow_id": part["flow_id"].astype(str), "pred": pred})
                expected = part
            else:
                expected = cnn_input if model == "CNN" else etbert_input
            expected_ids = set(expected["flow_id"].astype(str))
            actual_ids = set(raw["flow_id"].astype(str))
            if actual_ids != expected_ids or len(raw) != len(expected):
                missing_ids = sorted(expected_ids.difference(actual_ids))
                report = output / "unsupported_{}_flow_ids.csv".format(model.lower())
                pd.DataFrame({"flow_id": missing_ids}).to_csv(report, index=False)
                raise RuntimeError(
                    "{} branch covered {}/{} assigned flows; wrote unsupported IDs to {}. "
                    "Regenerate the validated manifest before evaluating.".format(model, len(raw), len(expected), report)
                )
            predicted.append(prediction_frame(model, raw, labels)); branch_times[model] = elapsed

    result = pd.concat(predicted, ignore_index=True)
    if result["flow_id"].duplicated().any() or set(result["flow_id"]) != set(index):
        raise RuntimeError("Merged predictions do not cover each final-test flow exactly once")
    accuracy = accuracy_score(result["label"].astype(str), result["pred"].astype(str))
    macro_f1 = f1_score(result["label"].astype(str), result["pred"].astype(str), average="macro", zero_division=0)
    wall = time.perf_counter() - started
    counts = result["model"].value_counts().reindex(MODELS, fill_value=0)
    summary = {
        "Method": "one_shot_pre_router_parallel_experts",
        "Dataset": args.dataset,
        "Validated_Manifest": str(manifest),
        "Flows": len(result), "Coverage": len(result) / len(index),
        "Accuracy": accuracy, "Macro_F1": macro_f1,
        "E2E_Wall_Time_s": wall, "TTD_Per_Flow_s": wall / len(result),
        "Throughput_flows_per_s": len(result) / wall,
        "Shared_Router_Feature_Time_s": feature_time,
        "Router_Header_Feature_Time_s": header_feature_time if header_features_overlapped else "",
        "Router_Decision_Time_s": router_decision_time,
        "Router_Features_Overlapped": header_features_overlapped,
        "Router_Time_s": router_time,
        "Long_Flow_Packet_Threshold": guard_threshold if guard_threshold is not None else "",
        "Long_Flow_Forced_Model": args.longflow_model if guard_threshold is not None else "",
        "Long_Flow_Flows": len(long_ids),
        **{"Routed_{}_Flows".format(model): int(counts[model]) for model in MODELS},
        **{"{}_Branch_Time_s".format(model): branch_times.get(model, 0.0) for model in MODELS},
    }
    result.to_csv(output / "parallel_routed_predictions.csv", index=False)
    pd.DataFrame([summary]).to_csv(output / "parallel_routed_summary.csv", index=False)
    print(pd.DataFrame([summary]).to_string(index=False))
    print("Saved: {}".format(output))


if __name__ == "__main__":
    main()
