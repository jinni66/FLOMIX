import sys
import os
import csv
import json
import time
import torch
import argparse
import pandas as pd

from sklearn.metrics import accuracy_score


uer_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(uer_dir)

from uer.utils.constants import *
from uer.utils import *
from uer.utils.config import load_hyperparam
from uer.model_loader import load_model
from uer.opts import infer_opts

from run_classifier import Classifier


def batch_loader(batch_size, src, seg):
    for i in range(0, src.size(0), batch_size):
        yield (src[i:i+batch_size], seg[i:i+batch_size])


def read_dataset(args, path, label_map):
    dataset = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f,delimiter="\t")
        for row in reader:
            flow_id = row["flow_id"]
            label_name = row["label"]

            if label_name not in label_map:
                raise ValueError(f"Unknown label {label_name}")
            label = label_map[label_name]
            text_a = row["text_a"]
            tokens = ([CLS_TOKEN] + args.tokenizer.tokenize(text_a))
            src = args.tokenizer.convert_tokens_to_ids(tokens)
            seg = [1] * len(src)

            if len(src) > args.seq_length:
                src = src[:args.seq_length]
                seg = seg[:args.seq_length]

            while len(src) < args.seq_length:
                src.append(0)
                seg.append(0)

            dataset.append((src, seg, label, flow_id, label_name))
    return dataset


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    infer_opts(parser)
    parser.add_argument("--labels_num", type=int, required=True)
    parser.add_argument("--label_map_path", type=str, required=True)
    parser.add_argument("--tokenizer",choices=["bert","char","space"],default="bert")
    parser.add_argument("--pooling",choices=["mean","max","first","last"],default="first")

    args = parser.parse_args()
    args = load_hyperparam(args)
    args.tokenizer = (str2tokenizer[args.tokenizer](args))

    with open(args.label_map_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)

    print("Loaded labels:",len(label_map))

    id2label = {v:k for k,v in label_map.items()}
    args.soft_targets = False
    args.soft_alpha = False
    model = Classifier(args)
    model = load_model(model, args.load_model_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:",device)

    model = model.to(device)
    model.eval()

    dataset = read_dataset(
        args,
        args.test_path,
        label_map
    )


    src = torch.LongTensor(
        [
            x[0]
            for x in dataset
        ]
    )


    seg = torch.LongTensor([x[1] for x in dataset])
    labels = [x[2] for x in dataset]
    flow_ids = [x[3] for x in dataset]
    label_names = [x[4] for x in dataset]
    num_flows = len(dataset)
    print("Number of flows:", num_flows)


    print("Warm up...")


    with torch.no_grad():


        for src_batch, seg_batch in batch_loader(
            1,
            src[:100],
            seg[:100]
        ):


            src_batch = src_batch.to(device)

            seg_batch = seg_batch.to(device)


            _ = model(
                src_batch,
                None,
                seg_batch
            )


    if device.type == "cuda":

        torch.cuda.synchronize()


    results = []

    preds_all = []


    start_time = time.time()


    with torch.no_grad():


        index = 0


        for src_batch, seg_batch in batch_loader(
            args.batch_size,
            src,
            seg
        ):


            src_batch = src_batch.to(device)

            seg_batch = seg_batch.to(device)


            _, logits = model(
                src_batch,
                None,
                seg_batch
            )


            pred = torch.argmax(
                logits,
                dim=1
            )


            pred_ids = pred.cpu().numpy().tolist()


            preds_all.extend(pred_ids)


            for offset, pred_id in enumerate(pred_ids):
                results.append(
                [
                    flow_ids[index + offset],

                    id2label[pred_id],

                    label_names[index + offset],

                    pred_id,

                    labels[index + offset]
                ]
            )


            index += len(pred_ids)


    if device.type == "cuda":

        torch.cuda.synchronize()


    end_time = time.time()


    total_time = (
        end_time -
        start_time
    )


    latency_ms = (
        total_time /
        num_flows *
        1000
    )


    throughput = (
        num_flows /
        (total_time*1000)
    )


    acc = accuracy_score(
        labels,
        preds_all
    )


    print("===================")

    print("ET-BERT Benchmark")

    print("===================")


    print(
        f"Total time: {total_time:.4f}s"
    )


    print(
        f"Accuracy: {acc:.4f}"
    )


    print(
        f"Latency: {latency_ms:.6f} ms/flow"
    )


    print(
        f"Throughput: {throughput:.4f} flow/ms"
    )


    output_dir = os.path.dirname(
        args.prediction_path
    )


    os.makedirs(
        output_dir,
        exist_ok=True
    )


    pred_file = args.prediction_path


    with open(
        pred_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:


        writer = csv.writer(
            f,
            delimiter="\t"
        )


        writer.writerow(
            [
                "flow_id",
                "pred",
                "true",
                "pred_id",
                "true_id"
            ]
        )


        writer.writerows(
            results
        )


    cost = pd.DataFrame(
        {

            "Model":[
                "ET-BERT"
            ],
            "total_time":[total_time],
            "Accuracy":[
                acc
            ],

            "Latency_ms":[
                latency_ms
            ],

            "Throughput_flow_ms":[
                throughput
            ],

            "Flows":[
                num_flows
            ]

        }
    )


    cost.to_csv(
        os.path.join(
            output_dir,
            "etbert_cost.csv"
        ),
        index=False
    )


    print(
        "Saved results to",
        output_dir)

if __name__ == "__main__":
    main()
