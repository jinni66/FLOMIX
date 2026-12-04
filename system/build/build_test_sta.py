import os
from pathlib import Path
import time
import pandas as pd

from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from adapter.statistical_adapter import extract_statistical_features


DATASETS = [
    "Android",
    "app-2023",
    "iscx-vpn-2016",
    "ustc-tfc-2016",
    "cs-2025",
    "cic-2023",
]

ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = str(ROOT / "data" / "flow_pcaps")
OUTPUT_ROOT = str(ROOT / "data")

BATCH_SIZE = 500
NUM_WORKERS = max(1, cpu_count() - 1)


def build_samples(input_dir):
    samples = []
    for label in os.listdir(input_dir):
        label_dir = os.path.join(input_dir, label)
        if not os.path.isdir(label_dir):
            continue
        for file in os.listdir(label_dir):
            if not file.endswith(".pcap"):
                continue
            samples.append({
                "flow_id": file.replace(".pcap", ""),
                "label": label,
                "flow_path": os.path.join(label_dir, file)
            })

    return samples


def process_one(row):
    try:
        feature = extract_statistical_features(row["flow_path"])
        if feature is None:
            return None
        feature["flow_id"] = row["flow_id"]
        feature["label"] = row["label"]
        return feature

    except Exception as e:
        print(f"[ERROR] {row['flow_path']} {e}")
        return None


def process_dataset(dataset, flow_ids=None, workers=None):

    print("\n" + "=" * 70)
    print(f"Processing Dataset: {dataset}")
    print("=" * 70)

    input_dir = os.path.join(INPUT_ROOT, dataset, "test")
    output_dir = os.path.join(OUTPUT_ROOT, dataset)
    output_csv = os.path.join(output_dir, "statistical_features.csv")
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(input_dir):
        print("[Missing input]:", input_dir)
        return

    if os.path.exists(output_csv):
        os.remove(output_csv)


    samples = build_samples(input_dir)
    if flow_ids is not None:
        allowed = {str(flow_id) for flow_id in flow_ids}
        samples = [sample for sample in samples if str(sample["flow_id"]) in allowed]
        print(f"Evaluation split flows requested: {len(allowed)}; PCAPs found: {len(samples)}")
    total_flows = len(samples)

    if total_flows == 0:
        print("[WARNING] No flows found.")
        return


    buffer = []
    first_write = True
    success = 0
    start = time.time()
    worker_count = NUM_WORKERS if workers is None else max(1, int(workers))
    with Pool(worker_count) as pool:
        for result in tqdm(pool.imap(process_one, samples), total=total_flows, desc=f"{dataset}"):
            if result is None:
                continue
            buffer.append(result)
            success += 1
            if len(buffer) >= BATCH_SIZE:
                pd.DataFrame(buffer).to_csv(output_csv, mode="w" if first_write else "a", header=first_write, index=False)
                first_write = False
                buffer = []


    if buffer:
        pd.DataFrame(buffer).to_csv(output_csv, mode="w" if first_write else "a", header=first_write, index=False)


    end = time.time()
    total_time = end - start
    latency_ms = (total_time / success * 1000 if success > 0 else 0)
    throughput = (success / total_time if total_time > 0 else 0)


    time_file = output_csv.replace(".csv", "_time.txt")
    with open(time_file,"w") as f:
        f.write(f"Dataset: {dataset}\n")
        f.write(f"Total flows: {total_flows}\n")
        f.write(f"Successful flows: {success}\n")
        f.write(f"Total Time(s): {total_time:.6f}\n")
        f.write(f"Latency(ms/flow): {latency_ms:.6f}\n")
        f.write(f"Throughput(flow/s): {throughput:.4f}\n")

    print("\nSaved:",output_csv)


def main():
    overall_start = time.time()
    for dataset in DATASETS:
        process_dataset(dataset)
    overall_time = (time.time() - overall_start)

    print("\n" + "=" * 70)
    print("All Dataset Feature Extraction Finished")
    print("=" * 70)
    print(f"Overall Time(s): {overall_time:.6f}")

if __name__ == "__main__":
    main()
