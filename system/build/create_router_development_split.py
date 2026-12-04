from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


DEFAULT_TOTAL_LIMITS = {
    "Android": (1000, 100),
    "ustc-tfc-2016": (1000, 100),
    "app-2023": (1000, 100),
    "iscx-vpn-2016": (300, 30),
    "cs-2025": (1600, 200),
    "cic-2023": (1000, 100),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Create the MINT base-model/Router split manifest.")
    parser.add_argument("--dataset", default="app-2023")
    parser.add_argument(
        "--pcap-root", type=Path, default=None,
        help="default: system/data/flow_pcaps/<dataset>",
    )
    parser.add_argument("--router-dev-ratio", type=float, default=0.30)
    parser.add_argument(
        "--router-development-source", choices=("train", "val"), default="train",
        help=("train: legacy source-separated Router split; val: split original val into "
              "base_val/router_train/router_val for source-aligned Router development"),
    )
    parser.add_argument(
        "--val-base-ratio", type=float, default=0.40,
        help="with --router-development-source val, fraction of capped original val reserved for base_val",
    )
    parser.add_argument(
        "--router-val-ratio", type=float, default=0.25,
        help=("with --router-development-source val, fraction of the val Router pool reserved for router_val; "
              "the remainder is router_train"),
    )
    parser.add_argument("--train-per-class", type=int, default=None,
                        help="combined base_train + router_train cap per class (dataset default when omitted)")
    parser.add_argument("--val-per-class", type=int, default=None,
                        help="combined base_val + router_val cap per class (dataset default when omitted)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def allocate_files(files, total_limit, router_ratio, rng):


    files = list(files)
    rng.shuffle(files)
    selected = files[:min(total_limit, len(files))]
    if len(selected) < 2:
        return selected, []
    router_count = int(round(len(selected) * router_ratio))
    router_count = max(1, min(len(selected) - 1, router_count))
    return selected[router_count:], selected[:router_count]


def allocate_source_aligned_val(files, total_limit, base_ratio, router_val_ratio, rng):


    files = list(files)
    rng.shuffle(files)
    selected = files[:min(total_limit, len(files))]
    if len(selected) < 3:
        raise ValueError("Source-aligned Router splitting needs at least 3 validation flows per class")
    base_count = int(round(len(selected) * base_ratio))
    base_count = max(1, min(len(selected) - 2, base_count))
    router_pool = len(selected) - base_count
    router_val_count = int(round(router_pool * router_val_ratio))
    router_val_count = max(1, min(router_pool - 1, router_val_count))
    router_train_count = router_pool - router_val_count
    base_val = selected[:base_count]
    router_train = selected[base_count:base_count + router_train_count]
    router_val = selected[base_count + router_train_count:]
    return base_val, router_train, router_val


def main():
    args = parse_args()
    if not 0.0 < args.router_dev_ratio < 1.0:
        raise ValueError("--router-dev-ratio must be between 0 and 1")
    if not 0.0 < args.val_base_ratio < 1.0:
        raise ValueError("--val-base-ratio must be between 0 and 1")
    if not 0.0 < args.router_val_ratio < 1.0:
        raise ValueError("--router-val-ratio must be between 0 and 1")
    default_train, default_val = DEFAULT_TOTAL_LIMITS.get(args.dataset, (300, 30))
    train_limit = args.train_per_class if args.train_per_class is not None else default_train
    val_limit = args.val_per_class if args.val_per_class is not None else default_val
    if min(train_limit, val_limit) < 1:
        raise ValueError("Per-class limits must be non-negative")
    pcap_root = args.pcap_root or (ROOT / "data" / "flow_pcaps") / args.dataset
    output = args.output or ROOT / "data" / "splits" / args.dataset / "router_development_manifest.csv"
    rng = random.Random(args.seed)
    rows = []

    for source_split in ("train", "val", "test"):
        split_root = pcap_root / source_split
        if not split_root.is_dir():
            raise FileNotFoundError("Missing split directory: {}".format(split_root))
        for label_dir in sorted(path for path in split_root.iterdir() if path.is_dir()):
            flows = sorted(path for path in label_dir.iterdir() if path.suffix == ".pcap")
            if source_split == "test":
                allocated = [(flow, "final_test") for flow in flows]
            elif args.router_development_source == "train":
                limit = train_limit if source_split == "train" else val_limit
                base_flows, router_flows = allocate_files(flows, limit, args.router_dev_ratio, rng)
                base_partition = "base_train" if source_split == "train" else "base_val"
                router_partition = "router_train" if source_split == "train" else "router_val"
                allocated = ([(flow, base_partition) for flow in base_flows] +
                             [(flow, router_partition) for flow in router_flows])
            elif source_split == "train":
                selected = list(flows)
                rng.shuffle(selected)
                allocated = [(flow, "base_train") for flow in selected[:min(train_limit, len(selected))]]
            else:
                base_flows, router_train_flows, router_val_flows = allocate_source_aligned_val(
                    flows, val_limit, args.val_base_ratio, args.router_val_ratio, rng)
                allocated = ([(flow, "base_val") for flow in base_flows] +
                             [(flow, "router_train") for flow in router_train_flows] +
                             [(flow, "router_val") for flow in router_val_flows])
            for flow, partition in allocated:
                rows.append({
                    "flow_id": flow.stem,
                    "label": label_dir.name,
                    "source_split": source_split,
                    "partition": partition,
                    "pcap_path": str(flow),
                })

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["flow_id", "label", "source_split", "partition", "pcap_path"])
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(row["partition"] for row in rows)
    print("Saved: {}".format(output))
    for name in ("base_train", "base_val", "router_train", "router_val", "final_test"):
        print("{:<14} {}".format(name + ":", counts[name]))
    summary = []
    for (source_split, label), group in sorted(
        ((key, [item for item in rows if (item["source_split"], item["label"]) == key])
         for key in {(item["source_split"], item["label"]) for item in rows}),
        key=lambda item: item[0],
    ):
        by_partition = Counter(item["partition"] for item in group)
        summary.append({"source_split": source_split, "label": label,
                        "base_flows": by_partition["base_train"] + by_partition["base_val"],
                        "router_flows": by_partition["router_train"] + by_partition["router_val"],
                        "final_test_flows": by_partition["final_test"]})
    summary_path = output.with_name("router_development_sampling_summary.csv")
    import pandas as pd
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    if args.router_development_source == "train":
        print("Protocol=train-source; per-class caps: train={}, val={}; Router ratio={:.0%}".format(
            train_limit, val_limit, args.router_dev_ratio))
    else:
        print("Protocol=val-source-aligned; per-class caps: train={}, val={}; val base={:.0%}; "
              "router-val share of Router pool={:.0%}".format(
                  train_limit, val_limit, args.val_base_ratio, args.router_val_ratio))
    print("Saved: {}".format(summary_path))


if __name__ == "__main__":
    main()
