from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapter.cnn_adapter import extract_cnn_features
from adapter.etbert_adapter import extract_etbert_features
from adapter.statistical_adapter import extract_statistical_features


PARTITION_TO_SPLIT = {
    "base_train": "train", "base_val": "val",
    "router_train": "router_train", "router_val": "router_val",
    "router_audit": "router_audit",
    "final_test": "test",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Build MINT training features from a fixed manifest.")
    parser.add_argument("--dataset", default="app-2023")
    parser.add_argument("--feature-type", choices=("statistics", "cnn", "etbert"), required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--partitions", default="base_train,base_val,router_train,router_val",
        help="comma-separated manifest partitions; final_test is intentionally optional",
    )
    parser.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4) - 2)),
                        help="PCAP feature-extraction workers (default: up to 16)")
    parser.add_argument("--chunksize", type=int, default=32)
    return parser.parse_args()


def selected_rows(manifest, partitions):
    df = pd.read_csv(manifest, dtype={"flow_id": str})
    required = {"flow_id", "label", "partition", "pcap_path"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError("Manifest misses {}".format(sorted(missing)))
    df = df.loc[df["partition"].isin(partitions)].copy()
    if df.empty:
        raise ValueError("No rows match --partitions")
    return df.sort_values(["partition", "label", "flow_id"])


def statistical_worker(row):
    feature = extract_statistical_features(row["pcap_path"])
    if feature is None:
        return None
    feature["flow_id"] = row["flow_id"]
    feature["label"] = row["label"]
    feature["split"] = PARTITION_TO_SPLIT[row["partition"]]
    return feature


def cnn_worker(row):
    feature = extract_cnn_features(row["pcap_path"])
    if feature is None:
        return None
    return row["flow_id"], row["label"], feature


def etbert_worker(row):
    tokens = extract_etbert_features(row["pcap_path"])
    if tokens is None:
        return None
    return row["flow_id"], row["label"], tokens


def parallel_iter(worker, records, workers, chunksize, description):

    if workers <= 1:
        return tqdm(map(worker, records), total=len(records), desc=description)
    pool = Pool(processes=workers)
    iterator = tqdm(pool.imap(worker, records, chunksize=max(1, chunksize)), total=len(records), desc=description)

    iterator._mint_pool = pool
    return iterator


def close_parallel_iterator(iterator):
    pool = getattr(iterator, "_mint_pool", None)
    if pool is not None:
        pool.close()
        pool.join()


def build_statistics(rows, output, workers, chunksize):
    records = []
    iterator = parallel_iter(statistical_worker, rows.to_dict("records"), workers, chunksize, "statistics")
    try:
        for feature in iterator:
            if feature is not None:
                records.append(feature)
    finally:
        close_parallel_iterator(iterator)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "statistical_features.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    print("Saved: {} ({} flows)".format(path, len(records)))


def build_cnn(rows, output, workers, chunksize):
    output.mkdir(parents=True, exist_ok=True)


    for name in PARTITION_TO_SPLIT.values():
        for suffix in ("X_{}.npy".format(name), "y_{}.npy".format(name), "{}_ids.npy".format(name)):
            path = output / suffix
            if path.exists():
                path.unlink()
    for partition, group in rows.groupby("partition", sort=True):
        X, y, ids = [], [], []
        iterator = parallel_iter(cnn_worker, group.to_dict("records"), workers, chunksize, "cnn-{}".format(partition))
        try:
            for result in iterator:
                if result is None:
                    continue
                flow_id, label, feature = result
                X.append(feature)
                y.append(label)
                ids.append(flow_id)
        finally:
            close_parallel_iterator(iterator)
        name = PARTITION_TO_SPLIT[partition]
        np.save(output / "X_{}.npy".format(name), np.asarray(X, dtype=np.float32))
        np.save(output / "y_{}.npy".format(name), np.asarray(y, dtype=object))
        np.save(output / "{}_ids.npy".format(name), np.asarray(ids, dtype=object))
        print("Saved {}: {} flows".format(name, len(X)))
        del X, y, ids
        gc.collect()


def build_etbert(rows, output, workers, chunksize):
    output.mkdir(parents=True, exist_ok=True)
    for name in PARTITION_TO_SPLIT.values():
        path = output / "{}.tsv".format(name)
        if path.exists():
            path.unlink()


    labels = sorted(rows["label"].astype(str).unique())
    label_map = {label: index for index, label in enumerate(labels)}
    mapping_path = output / "label_mapping.json"
    with mapping_path.open("w", encoding="utf-8") as handle:
        json.dump(label_map, handle, ensure_ascii=False, indent=2, sort_keys=True)
    print("Saved: {} ({} labels)".format(mapping_path, len(label_map)))
    for partition, group in rows.groupby("partition", sort=True):
        name = PARTITION_TO_SPLIT[partition]
        path = output / "{}.tsv".format(name)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter="\t")
            has_ids = name in {"router_train", "router_val", "router_audit", "test"}
            writer.writerow(["flow_id", "label", "text_a"] if has_ids else ["label", "text_a"])
            count = 0
            iterator = parallel_iter(etbert_worker, group.to_dict("records"), workers, chunksize, "etbert-{}".format(partition))
            try:
                for result in iterator:
                    if result is None:
                        continue
                    flow_id, original_label, tokens = result


                    label = str(original_label) if has_ids else label_map[str(original_label)]
                    writer.writerow([flow_id, label, tokens] if has_ids else [label, tokens])
                    count += 1
            finally:
                close_parallel_iterator(iterator)
        print("Saved {}: {} flows".format(path, count))


def main():
    args = parse_args()
    manifest = args.manifest or ROOT / "data" / "splits" / args.dataset / "router_development_manifest.csv"
    output = args.output_dir or ROOT / "outputs" / "training_datasets" / args.dataset / args.feature_type
    partitions = [item.strip() for item in args.partitions.split(",") if item.strip()]
    invalid = set(partitions).difference(PARTITION_TO_SPLIT)
    if invalid:
        raise ValueError("Unknown partitions: {}".format(sorted(invalid)))
    if not manifest.exists():
        raise FileNotFoundError("Missing {}. Run create_router_development_split.py first.".format(manifest))
    rows = selected_rows(manifest, partitions)
    if args.feature_type == "statistics":
        build_statistics(rows, output, args.workers, args.chunksize)
    elif args.feature_type == "cnn":
        build_cnn(rows, output, args.workers, args.chunksize)
    else:
        build_etbert(rows, output, args.workers, args.chunksize)


if __name__ == "__main__":
    main()
