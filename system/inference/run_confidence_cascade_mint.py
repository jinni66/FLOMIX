from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "inference"))
from build import build_test_sta
from adapter.cnn_adapter import extract_cnn_features
from adapter.etbert_adapter import extract_etbert_features
from router.router_config import FEATURES
from etbert_config import sequence_length as etbert_sequence_length

ALL_MODELS = ("DT", "RF", "XGB", "CNN", "ETBERT")


def etbert_label_count(label_map: Path) -> int:

    if not label_map.exists():
        raise FileNotFoundError("Missing ET-BERT label mapping: {}".format(label_map))
    mapping = json.loads(label_map.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("ET-BERT label mapping must be a non-empty JSON object: {}".format(label_map))
    return len(mapping)


def extract_cnn_task(item):
    flow_id, pcap_path = item
    return flow_id, extract_cnn_features(pcap_path)


def extract_etbert_task(item):
    flow_id, pcap_path = item
    return flow_id, extract_etbert_features(pcap_path)


def longflow_statistics_task(item):

    flow_id, label, pcap_path, threshold = item
    from adapter.statistical_adapter import extract_statistical_features
    feature = extract_statistical_features(pcap_path, stop_at_valid_packets=threshold)
    if feature is None:
        return {"kind": "long", "flow_id": flow_id, "label": label,
                "observed_ip_packets": 0, "reason": "invalid_flow"}
    if feature.pop("_long_flow", False):
        return {"kind": "long", "flow_id": flow_id, "label": label,
                "observed_ip_packets": feature["_observed_ip_packets"]}
    feature.update({"flow_id": flow_id, "label": label,
                    "observed_ip_packets": feature["pkt_num"]})
    return {"kind": "short", "feature": feature}


def parallel_extract(items, worker, workers):
    if workers <= 1:
        return [worker(item) for item in items]


    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(worker, items, chunksize=16))


def uncertainty_features(probability):
    probability = np.asarray(probability, dtype=float)
    ordered = np.sort(probability, axis=1)
    confidence = ordered[:, -1]
    margin = ordered[:, -1] - ordered[:, -2] if probability.shape[1] > 1 else confidence
    entropy = -(probability * np.log(np.clip(probability, 1e-12, 1.0))).sum(axis=1)
    entropy /= np.log(probability.shape[1]) if probability.shape[1] > 1 else 1.0
    return confidence, margin, entropy


def gate_score(prediction, confidence, margin, entropy, gate_package, statistics):
    label_to_id = gate_package["label_to_id"]
    pred_ids = pd.Series(prediction).astype(str).map(label_to_id).fillna(-1).to_numpy(float)
    required = gate_package.get("statistics_features")
    if required is None:
        raise ValueError("Old output-only gate detected. Re-run router/train_confidence_cascade.py to train feature-aware gates.")
    X = np.column_stack([confidence, margin, entropy, pred_ids, statistics[list(required)].to_numpy(float)])
    probability = gate_package["model"].predict_proba(X)
    classes = list(gate_package["model"].classes_)
    return probability[:, classes.index(1)] if 1 in classes else np.zeros(len(X), dtype=float)


def parse_args():
    p = argparse.ArgumentParser(description="Run feedback confidence-cascade MINT on the final test set.")
    p.add_argument("--dataset", default="app-2023",
                   help="dataset name; ET-BERT class count is derived from its generated label mapping")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--cnn-gpu", type=int, default=0)
    p.add_argument("--etbert-gpu", type=int, default=1)
    p.add_argument("--cnn-batch-size", type=int, default=256)
    p.add_argument("--cnn-instances", type=int, default=1,
                   help="concurrent CNN subprocess workers on --cnn-gpu; each loads one model copy")
    p.add_argument("--etbert-batch-size", type=int, default=64)
    p.add_argument("--etbert-seq-length", type=int, default=None,
                   help="override the promoted checkpoint sequence length")
    p.add_argument("--etbert-instances", type=int, default=1,
                   help="concurrent ETBERT subprocess workers on --etbert-gpu; each loads one model copy")
    p.add_argument(
        "--batch-size", type=int, default=None,
        help=("global batch-size ablation override for DT/RF/XGB prediction chunks and "
              "CNN/ETBERT GPU inference; omit for native per-model settings"),
    )
    p.add_argument("--feature-workers", type=int, default=min(16, os.cpu_count() or 1),
                   help="CPU workers for CNN/ETBERT PCAP sequence extraction")
    p.add_argument("--statistical-workers", type=int, default=min(24, os.cpu_count() or 1),
                   help="CPU workers for ordinary shared statistical feature extraction")
    p.add_argument("--feature-cache", type=Path, default=None,
                   help=("optional CSV cache for shared statistics (MINT) or the long-flow guard "
                         "(MINT-LF); a dataset-specific cache is written by default"))
    p.add_argument("--reuse-feature-cache", action="store_true",
                   help=("warm-cache evaluation: reuse --feature-cache instead of reparsing test PCAPs. "
                         "Report this separately from cold end-to-end timing."))
    p.add_argument("--long-flow-packet-threshold", type=int, default=None,
                   help="valid IP packet count at/above which a flow uses the selected long-flow policy")
    p.add_argument("--longflow-policy", choices=("etbert", "cnn-gated", "cnn-final"), default="etbert",
                   help="etbert: historical direct fallback; cnn-gated: CNN gate then ETBERT; cnn-final: direct CNN for long flows")
    p.add_argument("--longflow-workers", type=int, default=min(24, os.cpu_count() or 1),
                   help="CPU workers for the long-flow guard and short-flow statistical extraction")
    p.add_argument("--replay-cycles", type=int, default=1,
                   help=("performance-only trace replay count. Each cycle receives distinct logical flow IDs; "
                         "Accuracy/F1 remain computed on unique source flows."))
    p.add_argument("--etbert-root", type=Path, default=None)
    p.add_argument(
        "--gate-policy", choices=("learned", "random", "static"), default="learned",
        help="learned uses correctness gates; random/static are short-flow router ablations",
    )
    p.add_argument("--random-seed", type=int, default=42,
                   help="seed for random short-flow routing (default: 42)")
    p.add_argument(
        "--random-proportion-reference", type=Path, default=None,
        help=("learned MINT-LF cascade_predictions.csv from the same test set; used only "
              "to retain short-flow final-model counts in random routing"),
    )
    p.add_argument("--static-feature", choices=("pkt_num",), default="pkt_num",
                   help="short-flow feature used by the static router (default: pkt_num)")
    p.add_argument("--static-thresholds", default="30,50,100,200",
                   help="four thresholds mapping short flows to DT,RF,XGB,CNN,ETBERT")
    p.add_argument("--run-name", default=None,
                   help="optional isolated output directory name under outputs/results")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="explicit result directory; overrides the default outputs/results location")
    return p.parse_args()


def parse_static_thresholds(value):
    try:
        thresholds = [float(item.strip()) for item in value.split(",")]
    except ValueError as error:
        raise ValueError("--static-thresholds must be comma-separated numbers") from error
    if thresholds != sorted(thresholds):
        raise ValueError("--static-thresholds must be in ascending order")
    return thresholds


def build_ablation_targets(args, active, model_order, default_reference):


    if args.gate_policy == "learned":
        return None
    if active.empty:
        return pd.Series(dtype="object")
    if args.gate_policy == "random":
        reference_file = args.random_proportion_reference or default_reference
        if not reference_file.exists():
            raise FileNotFoundError(
                "Random gate policy needs a learned MINT-LF reference at {}. "
                "Run the learned policy first on the same test set, or pass "
                "--random-proportion-reference.".format(reference_file)
            )
        reference = pd.read_csv(reference_file, dtype={"flow_id": str})
        if not {"flow_id", "model"}.issubset(reference.columns):
            raise ValueError("{} must contain flow_id and model".format(reference_file))
        short_ids = active["flow_id"].astype(str)
        reference = reference.loc[reference["flow_id"].isin(short_ids), ["flow_id", "model"]].copy()
        if len(reference) != len(short_ids) or reference["flow_id"].duplicated().any():
            raise ValueError(
                "The random-routing reference does not contain every current short flow exactly once. "
                "Ensure it was generated with the same dataset and long-flow threshold."
            )
        counts = reference["model"].astype(str).str.upper().replace({"ET-BERT": "ETBERT"})
        counts = counts.value_counts().reindex(model_order, fill_value=0)
        labels = np.repeat(np.asarray(model_order, dtype=object), counts.to_numpy(dtype=int))
        target = np.random.default_rng(args.random_seed).permutation(labels)
        return pd.Series(target, index=short_ids.to_numpy(), dtype="object")

    thresholds = parse_static_thresholds(args.static_thresholds)
    if len(thresholds) != len(model_order) - 1:
        raise ValueError(
            "Static routing needs {} thresholds for configured model order {}; got {}".format(
                len(model_order) - 1, ",".join(model_order), len(thresholds)
            )
        )
    values = pd.to_numeric(active[args.static_feature], errors="raise").to_numpy()
    target = np.asarray(pd.cut(
        values, bins=[float("-inf"), *thresholds, float("inf")],
        labels=list(model_order), right=False,
    ).astype(str), dtype=object)
    return pd.Series(target, index=active["flow_id"].astype(str).to_numpy(), dtype="object")


def tree_stage(name, frame, model_dir, batch_size=None):
    filename = {"DT": "dt.pkl", "RF": "rf_best.pkl", "XGB": "xgb_best.pkl"}[name]
    check = joblib.load(model_dir / filename); X = frame[check["features"]].astype("float32")
    if batch_size is None or batch_size >= len(X):
        probability = check["model"].predict_proba(X); raw = check["model"].predict(X)
    else:
        probabilities, predictions = [], []
        for start in range(0, len(X), batch_size):
            batch = X.iloc[start:start + batch_size]
            probabilities.append(check["model"].predict_proba(batch))
            predictions.append(check["model"].predict(batch))
        probability = np.concatenate(probabilities, axis=0)
        raw = np.concatenate(predictions, axis=0)
    encoder = check.get("label_encoder")
    pred = encoder.inverse_transform(raw.astype(int)) if encoder is not None else raw
    confidence, margin, entropy = uncertainty_features(probability)
    return np.asarray(pred).astype(str), confidence, margin, entropy


def tree_predict_stage(name, frame, model_dir, batch_size=None):


    filename = {"DT": "dt.pkl", "RF": "rf_best.pkl", "XGB": "xgb_best.pkl"}[name]
    check = joblib.load(model_dir / filename)
    values = frame[check["features"]].astype("float32")
    if batch_size is None or batch_size >= len(values):
        raw = check["model"].predict(values)
    else:
        raw = np.concatenate([
            check["model"].predict(values.iloc[start:start + batch_size])
            for start in range(0, len(values), batch_size)
        ])
    encoder = check.get("label_encoder")
    return encoder.inverse_transform(np.asarray(raw).astype(int)) if encoder is not None else np.asarray(raw).astype(str)


def pcap_index(dataset):
    result = {}
    root = ROOT.parent / "data" / "splitted_flow_pcaps" / dataset / "test"
    for label_dir in root.iterdir():
        if label_dir.is_dir():
            for pcap in label_dir.glob("*.pcap"):
                result[pcap.stem] = pcap
    return result


def cnn_stage(dataset, frame, index, model_dir, gpu, batch_size, feature_workers, instances, output_dir,
              return_timings=False):

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(model_dir).resolve()
    feature_started = time.perf_counter()
    features, ids = [], []
    jobs = [(flow_id, str(index[flow_id])) for flow_id in frame["flow_id"].astype(str)]
    for flow_id, feature in parallel_extract(jobs, extract_cnn_task, feature_workers):
        if feature is not None:
            features.append(feature); ids.append(flow_id)
    feature_elapsed = time.perf_counter() - feature_started
    if not features:
        empty = pd.DataFrame(columns=["flow_id", "pred", "confidence", "margin", "entropy"])
        return (empty, {"feature_extraction_s": feature_elapsed, "model_inference_s": 0.0}) if return_timings else empty
    if instances < 1:
        raise ValueError("--cnn-instances must be at least one")


    inference_started = time.perf_counter()
    worker_count = min(instances, len(features)); processes, outputs = [], []
    env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    worker = ROOT / "inference" / "run_cnn_worker.py"
    for worker_id in range(worker_count):
        selected = np.arange(worker_id, len(features), worker_count)
        input_file = output_dir / "cnn_features_worker_{}.npy".format(worker_id)
        ids_file = output_dir / "cnn_ids_worker_{}.npy".format(worker_id)
        result_file = output_dir / "cnn_predictions_worker_{}.csv".format(worker_id)
        np.save(input_file, np.asarray([features[item] for item in selected], dtype=np.float32))
        np.save(ids_file, np.asarray([ids[item] for item in selected], dtype=object))
        processes.append(subprocess.Popen([sys.executable, str(worker), "--dataset", dataset,
            "--model-dir", str(model_dir), "--input", str(input_file), "--ids", str(ids_file),
            "--output", str(result_file), "--batch-size", str(batch_size)], env=env))
        outputs.append(result_file)
    for process in processes:
        if process.wait() != 0:
            raise RuntimeError("A CNN worker failed; reduce --cnn-instances or inspect its terminal output")
    result = pd.concat([pd.read_csv(path, dtype={"flow_id": str}) for path in outputs], ignore_index=True)
    if result["flow_id"].duplicated().any() or len(result) != len(ids):
        raise RuntimeError("CNN replica workers did not produce one prediction per input flow")
    inference_elapsed = time.perf_counter() - inference_started
    if return_timings:
        return result, {"feature_extraction_s": feature_elapsed, "model_inference_s": inference_elapsed}
    return result


def etbert_stage(args, frame, index, output_dir, return_timings=False):


    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    etbert_root = Path(args.etbert_root or ROOT.parent / "ET-BERT").resolve()
    model = ROOT / "models" / args.dataset / "finetuned_model.bin"
    seq_length = args.etbert_seq_length or etbert_sequence_length(model)
    label_map = ROOT / "outputs" / "training_datasets" / args.dataset / "etbert" / "label_mapping.json"
    vocab = ROOT.parent / "models" / "encryptd_vocab.txt"
    labels = dict(zip(frame["flow_id"].astype(str), frame["label"].astype(str)))
    jobs = [(flow_id, str(index[flow_id])) for flow_id in frame["flow_id"].astype(str)]
    feature_started = time.perf_counter()
    extracted = parallel_extract(jobs, extract_etbert_task, args.feature_workers)
    extracted = [(flow_id, tokens) for flow_id, tokens in extracted if tokens is not None]
    feature_elapsed = time.perf_counter() - feature_started
    if not extracted:
        empty = pd.DataFrame(columns=["flow_id", "pred"])
        return (empty, {"feature_extraction_s": feature_elapsed, "model_inference_s": 0.0}) if return_timings else empty
    if args.etbert_instances < 1:
        raise ValueError("--etbert-instances must be at least one")
    inference_started = time.perf_counter()
    worker_count = min(args.etbert_instances, len(extracted))
    env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = str(args.etbert_gpu); env["PYTHONPATH"] = env.get("PYTHONPATH", "") + os.pathsep + str(etbert_root)
    processes = []; prediction_files = []
    for worker_id in range(worker_count):
        part = extracted[worker_id::worker_count]
        input_file = output_dir / "etbert_remaining_worker_{}.tsv".format(worker_id)
        prediction_file = output_dir / "etbert_predictions_worker_{}.csv".format(worker_id)
        with input_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter="\t"); writer.writerow(["flow_id", "label", "text_a"])
            for flow_id, tokens in part:
                writer.writerow([flow_id, labels[flow_id], tokens])
        command = [sys.executable, str(etbert_root / "inference" / "infer_etbert.py"), "--test_path", str(input_file),
                   "--prediction_path", str(prediction_file), "--label_map_path", str(label_map),
                   "--labels_num", str(etbert_label_count(label_map)),
                   "--load_model_path", str(model), "--vocab_path", str(vocab), "--seq_length", str(seq_length), "--batch_size", str(args.etbert_batch_size)]
        if getattr(args,'etbert_io_mode','original')=='bulk':
            command=[sys.executable,str(ROOT/'inference/run_etbert_bulk_io.py'),
                '--source-file',str(etbert_root/'inference/infer_etbert.py'),'--',*command[2:]]
        elif getattr(args,'etbert_io_mode','original') in ['profile', 'exact', 'compiled']:
            command=[sys.executable,str(ROOT/'mlp_main/encoding/native_worker.py'),
                '--source-file',str(etbert_root/'inference/infer_etbert.py'),
                '--mode',{'profile':'reference','exact':'optimized','compiled':'compiled'}[args.etbert_io_mode],'--',*command[2:]]
        processes.append(subprocess.Popen(command, cwd=str(etbert_root), env=env))
        prediction_files.append(prediction_file)
    for process in processes:
        if process.wait() != 0:
            raise RuntimeError("An ETBERT worker failed; reduce --etbert-instances or inspect its terminal output")
    frames = []
    for prediction_file in prediction_files:
        result = pd.read_csv(prediction_file, sep="\t", dtype={"flow_id": str})
        if not {"flow_id", "true", "pred"}.issubset(result.columns):
            result = pd.read_csv(prediction_file, dtype={"flow_id": str})
        frames.append(result[["flow_id", "pred"]])
    result = pd.concat(frames, ignore_index=True)
    inference_elapsed = time.perf_counter() - inference_started
    if return_timings:
        return result, {"feature_extraction_s": feature_elapsed, "model_inference_s": inference_elapsed}
    return result


def main():
    args = parse_args(); config_path = args.config or ROOT / "router_models" / "confidence_cascade" / args.dataset / "confidence_cascade_config.json"
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("--batch-size must be at least 1")

        args.cnn_batch_size = args.batch_size
        args.etbert_batch_size = args.batch_size
    if args.cnn_instances < 1:
        raise ValueError("--cnn-instances must be at least one")
    if args.long_flow_packet_threshold is not None and args.long_flow_packet_threshold < 1:
        raise ValueError("--long-flow-packet-threshold must be at least 1")
    if args.replay_cycles < 1:
        raise ValueError("--replay-cycles must be at least 1")
    if args.replay_cycles > 1 and args.gate_policy == "random":
        raise ValueError("Random-routing replay is not supported; run the random ablation without replay cycles.")
    config = json.loads(config_path.read_text(encoding="utf-8")); thresholds = config["Thresholds"]
    model_order = tuple(config.get("Model_Order", ALL_MODELS))
    if "CNN" not in model_order:
        raise ValueError("Cascade configuration must include CNN")
    if "ETBERT" in model_order and model_order[-1] != "ETBERT":
        raise ValueError("ETBERT is only supported as the final fallback model")
    gated_models = model_order[:-1]
    gate_dir = config_path.parent / "gates"
    gates = {model: joblib.load(gate_dir / "{}_correctness_gate.pkl".format(model.lower()))
             for model in gated_models}
    longflow_fastpath = config.get("Longflow_CNN_Fastpath")
    if args.longflow_policy == "cnn-gated":
        if args.long_flow_packet_threshold is None:
            raise ValueError("--longflow-policy cnn-gated requires --long-flow-packet-threshold")
        if not longflow_fastpath:
            raise ValueError("The selected config has no long-flow CNN gate. Re-run train_confidence_cascade.py "
                             "with --long-flow-packet-threshold {}".format(args.long_flow_packet_threshold))
        if int(longflow_fastpath["Packet_Threshold"]) != args.long_flow_packet_threshold:
            raise ValueError("Long-flow threshold ({}) differs from the gate training threshold ({})".format(
                args.long_flow_packet_threshold, longflow_fastpath["Packet_Threshold"]))
        longflow_gate = joblib.load(gate_dir / "longflow_cnn_correctness_gate.pkl")
    else:
        longflow_gate = None
    if args.longflow_policy == "cnn-final" and model_order[-1] != "CNN":
        raise ValueError("--longflow-policy cnn-final requires CNN as the final configured model")
    if args.long_flow_packet_threshold is not None and "ETBERT" not in model_order and args.longflow_policy != "cnn-final":
        raise ValueError("Long-flow routing without ETBERT requires --longflow-policy cnn-final")
    base_result_name = "confidence_cascade_longflow" if args.long_flow_packet_threshold is not None else "confidence_cascade"
    if args.run_name:
        result_name = args.run_name.strip("/")
    elif args.gate_policy == "learned":
        result_name = base_result_name
    elif args.gate_policy == "random":
        result_name = "{}_router_ablation_random_seed{}".format(base_result_name, args.random_seed)
    else:
        result_name = "{}_router_ablation_static_{}".format(base_result_name, args.static_feature)
    if args.replay_cycles > 1:
        result_name += "_replay{}".format(args.replay_cycles)
    output = args.output_dir if args.output_dir is not None else ROOT / "outputs" / "results" / result_name / args.dataset
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter(); stages = []
    source_index = pcap_index(args.dataset)
    if args.replay_cycles == 1:
        index = source_index
        source_flow_id = {flow_id: flow_id for flow_id in index}
    else:


        index, source_flow_id = {}, {}
        for cycle in range(args.replay_cycles):
            for flow_id, path in source_index.items():
                logical_id = "{}__replay_{:03d}".format(flow_id, cycle + 1)
                index[logical_id] = path
                source_flow_id[logical_id] = flow_id
    total_flows = len(index)
    cache_path = args.feature_cache
    if cache_path is None:
        suffix = "_replay{}".format(args.replay_cycles) if args.replay_cycles > 1 else ""
        cache_name = ("longflow_guard_{}{}.csv".format(args.long_flow_packet_threshold, suffix)
                      if args.long_flow_packet_threshold is not None else "shared_statistics{}.csv".format(suffix))
        cache_path = ROOT / "outputs" / "cache" / "mint_features" / args.dataset / cache_name
    cache_mode = "warm" if args.reuse_feature_cache else "cold"
    long_pending = pd.DataFrame(columns=["flow_id", "label"])
    if args.long_flow_packet_threshold is None:


        if args.reuse_feature_cache:
            if not cache_path.exists():
                raise FileNotFoundError("Feature cache does not exist: {}. Run once without --reuse-feature-cache.".format(cache_path))
            t = time.perf_counter(); active = pd.read_csv(cache_path, dtype={"flow_id": str})
            stages.append(("shared statistical feature cache load", time.perf_counter() - t))
            required = {"flow_id", "label", *FEATURES}
            if required.difference(active.columns) or set(active["flow_id"].astype(str)) != set(index):
                raise ValueError("Feature cache is not a complete shared-statistics cache for this dataset: {}".format(cache_path))
        else:
            t = time.perf_counter()
            if args.replay_cycles > 1:


                jobs = [(flow_id, path.parent.name, str(path), None) for flow_id, path in index.items()]
                guarded = parallel_extract(jobs, longflow_statistics_task, args.statistical_workers)
                active = pd.DataFrame([item["feature"] for item in guarded if item["kind"] == "short"])
            else:
                build_test_sta.OUTPUT_ROOT = str(ROOT / "data")
                build_test_sta.process_dataset(args.dataset, workers=args.statistical_workers)
                active = pd.read_csv(ROOT / "data" / args.dataset / "statistical_features.csv", dtype={"flow_id": str})
            stages.append(("shared statistical feature extraction", time.perf_counter() - t))
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            active.to_csv(cache_path, index=False)
    else:
        if args.reuse_feature_cache:
            if not cache_path.exists():
                raise FileNotFoundError("Feature cache does not exist: {}. Run once without --reuse-feature-cache.".format(cache_path))
            t = time.perf_counter(); guarded_cache = pd.read_csv(cache_path, dtype={"flow_id": str})
            stages.append(("long-flow guard cache load", time.perf_counter() - t))
            required = {"flow_id", "label", "_mint_kind"}
            if required.difference(guarded_cache.columns) or set(guarded_cache["flow_id"].astype(str)) != set(index):
                raise ValueError("Feature cache is not a complete long-flow guard cache for this dataset: {}".format(cache_path))
            active = guarded_cache.loc[guarded_cache["_mint_kind"].eq("short")].drop(
                columns=[column for column in ("_mint_kind", "observed_ip_packets", "reason") if column in guarded_cache], errors="ignore"
            )
            long_pending = guarded_cache.loc[guarded_cache["_mint_kind"].eq("long"), ["flow_id", "label"]].copy()
        else:
            jobs = [(flow_id, path.parent.name, str(path), args.long_flow_packet_threshold)
                    for flow_id, path in index.items()]
            t = time.perf_counter()
            guarded = parallel_extract(jobs, longflow_statistics_task, args.longflow_workers)
            stages.append(("long-flow guard and short-flow statistics", time.perf_counter() - t))
            short_rows = [item["feature"] for item in guarded if item["kind"] == "short"]
            long_rows = [item for item in guarded if item["kind"] == "long"]
            active = pd.DataFrame(short_rows)
            long_pending = pd.DataFrame(long_rows)[["flow_id", "label"]] if long_rows else long_pending
            cache_rows = []
            for item in guarded:
                if item["kind"] == "short":
                    cache_rows.append({**item["feature"], "_mint_kind": "short"})
                else:
                    cache_rows.append({**item, "_mint_kind": "long"})
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(cache_rows).to_csv(cache_path, index=False)
    default_reference = ROOT / "outputs" / "results" / base_result_name / args.dataset / "cascade_predictions.csv"
    targets = build_ablation_targets(args, active, model_order, default_reference)
    if targets is not None:
        active = active.copy()
        active["ablation_target_model"] = active["flow_id"].astype(str).map(targets)
        if active["ablation_target_model"].isna().any():
            raise RuntimeError("Ablation routing did not assign every short flow")
        print("Short-flow {} routing allocation:".format(args.gate_policy))
        print(active["ablation_target_model"].value_counts().reindex(model_order, fill_value=0).to_string())
    stage_flows = {"statistics": len(active), "longflow_forced_etbert": len(long_pending)}
    model_dir = ROOT / "models" / args.dataset; accepted = []
    for model in model_order:
        if active.empty or model not in ("DT", "RF", "XGB"):
            break
        stage_flows[model] = len(active)
        t = time.perf_counter(); pred, conf, margin, entropy = tree_stage(
            model, active, model_dir, args.batch_size
        ); elapsed = time.perf_counter() - t
        decision = active.copy(); decision["pred"] = pred; decision["confidence"] = conf
        decision["margin"], decision["entropy"] = margin, entropy
        if model not in gates:
            raise ValueError("{} cannot be the final model; configure CNN or ETBERT as the last stage".format(model))
        if args.gate_policy == "learned":
            decision["gate_score"] = gate_score(pred, conf, margin, entropy, gates[model], decision)
        decision["model"] = model
        if args.gate_policy == "learned":
            take = decision["gate_score"].ge(float(thresholds[model]))
        else:
            take = decision["ablation_target_model"].eq(model)
        accepted.append(decision.loc[take]); active = active.loc[~take].copy()
        stages.append((model + " inference and gate", elapsed))


    cnn_input = active
    if args.longflow_policy in ("cnn-gated", "cnn-final") and not long_pending.empty:
        cnn_input = pd.concat([active, long_pending], ignore_index=True, sort=False)
    if not cnn_input.empty:
        stage_flows["CNN"] = len(cnn_input)
        t = time.perf_counter(); cnn = cnn_stage(args.dataset, cnn_input, index, model_dir, args.cnn_gpu, args.cnn_batch_size, args.feature_workers, args.cnn_instances, output); elapsed = time.perf_counter() - t
        cnn_regular = cnn.loc[cnn["flow_id"].isin(active["flow_id"])].copy()
        if not active.empty:
            decision = active.merge(cnn_regular, on="flow_id", how="inner"); decision["model"] = "CNN"
            if model_order[-1] == "CNN":


                if args.gate_policy != "learned" and not decision["ablation_target_model"].eq("CNN").all():
                    raise RuntimeError("Static/random target is incompatible with a CNN-final model order")
                accepted.append(decision)
                active = active.iloc[0:0].copy()
            else:
                if args.gate_policy == "learned":
                    decision["gate_score"] = gate_score(decision["pred"], decision["confidence"], decision["margin"], decision["entropy"], gates["CNN"], decision)
                    take = decision["gate_score"].ge(float(thresholds["CNN"]))
                else:
                    take = decision["ablation_target_model"].eq("CNN")
                accepted.append(decision.loc[take]); active = active.loc[~active["flow_id"].isin(decision.loc[take, "flow_id"])].copy()
        if args.longflow_policy == "cnn-final" and not long_pending.empty:
            long_cnn = cnn.loc[cnn["flow_id"].isin(long_pending["flow_id"])].copy()
            decision = long_pending.merge(long_cnn, on="flow_id", how="inner"); decision["model"] = "CNN"
            decision["route_reason"] = "longflow_cnn_final"
            accepted.append(decision)
            long_pending = long_pending.iloc[0:0].copy()
        elif longflow_gate is not None and not long_pending.empty:
            long_cnn = cnn.loc[cnn["flow_id"].isin(long_pending["flow_id"])].copy()
            decision = long_pending.merge(long_cnn, on="flow_id", how="inner"); decision["model"] = "CNN"
            decision["gate_score"] = gate_score(decision["pred"], decision["confidence"], decision["margin"], decision["entropy"], longflow_gate, decision)
            take = decision["gate_score"].ge(float(longflow_fastpath["Threshold"])); decision["route_reason"] = "longflow_cnn_fastpath"
            accepted.append(decision.loc[take]); long_pending = long_pending.loc[~long_pending["flow_id"].isin(decision.loc[take, "flow_id"])].copy()
        stages.append(("CNN feature inference and gate", elapsed))
    etbert_input = pd.concat([long_pending, active[["flow_id", "label"]]], ignore_index=True)
    if not etbert_input.empty and "ETBERT" not in model_order:
        raise RuntimeError("Flows remain after CNN even though ETBERT is absent from the configured model order")
    if not etbert_input.empty:
        stage_flows["ETBERT"] = len(etbert_input)
        t = time.perf_counter(); etbert = etbert_stage(args, etbert_input, index, output); elapsed = time.perf_counter() - t
        decision = etbert_input.merge(etbert, on="flow_id", how="inner"); decision["confidence"] = 1.0; decision["model"] = "ETBERT"
        decision["route_reason"] = np.where(decision["flow_id"].isin(long_pending["flow_id"]), "long_flow_guard_etbert", "cascade_escalation")
        accepted.append(decision)
        stages.append(("ETBERT feature and inference", elapsed))
    result = pd.concat(accepted, ignore_index=True).drop_duplicates("flow_id", keep="first")
    if result.empty:
        raise RuntimeError("The cascade produced no predictions; inspect the model checkpoints and ET-BERT command output.")
    result["source_flow_id"] = result["flow_id"].astype(str).map(source_flow_id)
    if result["source_flow_id"].isna().any():
        raise RuntimeError("A prediction has no source-flow mapping.")


    metric_result = result.drop_duplicates("source_flow_id", keep="first")
    accuracy = accuracy_score(metric_result["label"], metric_result["pred"])
    f1 = f1_score(metric_result["label"], metric_result["pred"], average="macro", zero_division=0)
    e2e = time.perf_counter() - started
    result.to_csv(output / "cascade_predictions.csv", index=False)
    routing_counts = result["model"].value_counts().reindex(ALL_MODELS, fill_value=0)
    stage_times = dict(stages)
    stage_time_names = {
        "DT": "DT inference and gate",
        "RF": "RF inference and gate",
        "XGB": "XGB inference and gate",
        "CNN": "CNN feature inference and gate",
        "ETBERT": "ETBERT feature and inference",
    }


    shared_stage = ("long-flow guard cache load" if args.long_flow_packet_threshold is not None and args.reuse_feature_cache
                    else "long-flow guard and short-flow statistics" if args.long_flow_packet_threshold is not None
                    else "shared statistical feature cache load" if args.reuse_feature_cache
                    else "shared statistical feature extraction")
    weighted_e2e = stage_times[shared_stage]
    for model in ALL_MODELS:
        reached = stage_flows.get(model, 0)
        weighted_e2e += stage_times.get(stage_time_names[model], 0.0) * reached / total_flows
    summary_row = {
        "Method": (
            "correctness_gated_feedback_cascade_longflow"
            if args.gate_policy == "learned" and args.long_flow_packet_threshold is not None
            else "correctness_gated_feedback_cascade"
            if args.gate_policy == "learned"
            else "{}_router_ablation_{}".format(base_result_name, args.gate_policy)
        ),
        "Dataset": args.dataset,
        "Replay_Cycles": args.replay_cycles,
        "Unique_Source_Flows": len(source_index),
        "Classification_Metric_Unit": "unique_source_flows",
        "Batch_Size": args.batch_size if args.batch_size is not None else "native",
        "CNN_Batch_Size": args.cnn_batch_size,
        "CNN_Instances": args.cnn_instances,
        "ETBERT_Batch_Size": args.etbert_batch_size,
        "ETBERT_Instances": args.etbert_instances,
        "Gate_Policy": args.gate_policy,
        "Random_Seed": args.random_seed if args.gate_policy == "random" else "",
        "Static_Feature": args.static_feature if args.gate_policy == "static" else "",
        "Static_Thresholds": args.static_thresholds if args.gate_policy == "static" else "",
        "Flows": len(result),
        "Coverage": len(result) / total_flows if total_flows else 0.0,
        "Accuracy": accuracy,
        "Macro_F1": f1,
        "E2E_Wall_Time_s": e2e,
        "Flow_Weighted_E2E_Time_s": weighted_e2e,
        "Weighted_Time_Per_Flow_s": weighted_e2e / len(result),
        "Mean_Offline_Service_Time_Per_Flow_s": e2e / len(result),
        "Throughput_flows_per_s": len(result) / e2e,
        "Weighted_Throughput_flows_per_s": len(result) / weighted_e2e,
        "Long_Flow_Packet_Threshold": args.long_flow_packet_threshold,
        "Long_Flow_Forced_ETBERT_Flows": len(long_pending),
        "Longflow_Policy": args.longflow_policy if args.long_flow_packet_threshold is not None else "N/A",
        "Feature_Cache_Mode": cache_mode,
        "Feature_Cache_File": str(cache_path),
    }
    for model in ALL_MODELS:
        summary_row["Routed_{}_Flows".format(model)] = int(routing_counts[model])
        summary_row["{}_Stage_Input_Flows".format(model)] = int(stage_flows.get(model, 0))
    summary = pd.DataFrame([summary_row])
    summary.to_csv(output / "summary.csv", index=False); pd.DataFrame(stages, columns=["Stage", "Wall_Time_s"]).to_csv(output / "timing.csv", index=False)
    print(summary.to_string(index=False)); print("Saved: {}".format(output))


if __name__ == "__main__":
    main()
