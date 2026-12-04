from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from adapter.flow_validation import validate_flow


def parse_args():
    p = argparse.ArgumentParser(description="Filter a split manifest to flows usable by every MINT expert.")
    p.add_argument("--dataset", default="app-2023")
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--report", type=Path, default=None)
    p.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4) - 2)))
    p.add_argument("--chunksize", type=int, default=16)
    return p.parse_args()


def worker(row):
    valid, reason = validate_flow(row["pcap_path"])
    return row["flow_id"], valid, reason


def main():
    args = parse_args()
    manifest = args.manifest or ROOT / "data" / "splits" / args.dataset / "router_development_manifest.csv"
    output = args.output or manifest.with_name("router_development_manifest_valid.csv")
    report_path = args.report or manifest.with_name("flow_eligibility_report.csv")
    frame = pd.read_csv(manifest, dtype={"flow_id": str})
    required = {"flow_id", "label", "partition", "pcap_path"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Manifest misses {}".format(sorted(missing)))
    if frame["flow_id"].duplicated().any():
        raise ValueError("Manifest has duplicate flow_id values; make them globally unique before validation")
    records = frame[["flow_id", "pcap_path"]].to_dict("records")
    if args.workers <= 1:
        results = [worker(item) for item in tqdm(records, desc="validating flows")]
    else:
        with Pool(args.workers) as pool:
            results = list(tqdm(pool.imap(worker, records, chunksize=max(1, args.chunksize)),
                                total=len(records), desc="validating flows"))
    check = pd.DataFrame(results, columns=["flow_id", "eligible", "reason"])
    report = frame.merge(check, on="flow_id", how="left", validate="one_to_one")
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(report_path, index=False)
    valid = report.loc[report["eligible"], frame.columns].copy()
    valid.to_csv(output, index=False)
    print("Saved valid manifest: {} ({} / {} flows)".format(output, len(valid), len(frame)))
    print("Saved eligibility report: {}".format(report_path))
    print(report.loc[~report["eligible"], "reason"].value_counts().to_string())


if __name__ == "__main__":
    main()
