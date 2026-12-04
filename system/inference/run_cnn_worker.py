from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "inference"))
from cnn_model import build_cnn


def parse_args():
    parser = argparse.ArgumentParser(description="Run one partition of CNN inference on one GPU.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size < 1: raise ValueError("--batch-size must be positive")
    import torch
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    X = np.load(args.input); ids = np.load(args.ids, allow_pickle=True).astype(str)
    checkpoint = torch.load(args.model_dir / "cnn_best.pt", map_location=device)
    architecture = checkpoint.get("architecture", "small" if args.dataset == "ustc-tfc-2016" else "full")
    network = build_cnn(architecture, checkpoint["num_classes"], checkpoint.get("dropout", .5))
    network.load_state_dict(checkpoint["model_state_dict"]); network.to(device).eval()
    classes = np.asarray(checkpoint["classes"]); predicted, probabilities = [], []
    with torch.no_grad():
        for start in range(0, len(X), args.batch_size):
            value = torch.as_tensor(X[start:start + args.batch_size], dtype=torch.float32, device=device)
            probability = torch.softmax(network(value), dim=1)
            probabilities.append(probability.cpu().numpy()); predicted.extend(probability.argmax(dim=1).cpu().numpy())
    if torch.cuda.is_available(): torch.cuda.synchronize()
    probability = np.concatenate(probabilities, axis=0); ordered = np.sort(probability, axis=1)
    confidence = ordered[:, -1]; margin = ordered[:, -1] - ordered[:, -2] if probability.shape[1] > 1 else confidence
    entropy = -(probability * np.log(np.clip(probability, 1e-12, 1.0))).sum(axis=1)
    entropy /= np.log(probability.shape[1]) if probability.shape[1] > 1 else 1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"flow_id": ids, "pred": classes[np.asarray(predicted)].astype(str),
                  "confidence": confidence, "margin": margin, "entropy": entropy}).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
