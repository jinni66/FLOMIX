# FLOMIX
FLOMIX combines an offline-trained correctness MLP, probability calibration,
cost-aware classifier selection, a long-flow fast path, and runtime instance
scheduling. The five candidate classifiers are DT, RF, XGB, CNN and ET-BERT.

This folder contains implementation and training code.

## Structure

```text
FLOMIX/
├── run_flomix.py
├── README.md
├── requirements.txt
├── system/
│   ├── adapter/
│   ├── build/
│   ├── train/
│   ├── mlp_main/
│   ├── flomix_runtime/
│   ├── inference/
│   ├── router/
│   ├── models/
│   ├── routers/
│   ├── data/splits/
│   └── outputs/
├── ET-BERT/
└── models/
```

## Environment
Install a suitable CUDA PyTorch build first, then:

```bash
python -m pip install -r requirements.txt
```

## Offline preparation and training

### 1. Data preparation

For new training from scratch, explicitly create a new split. The PCAP root
contains the dataset's original `train`, `val` and `test` directories:

```bash
python run_flomix.py prepare-data --dataset Android \
  --create-split --pcap-root /path/to/Android
```

### 2. Train classifiers

```bash
python run_flomix.py train-classifier --dataset Android --model all --gpu 0
```
Use `--model DT`, `RF`, `XGB`, `CNN` or `ETBERT` to train one classifier.

### 3. Train the router

```bash
python run_flomix.py train-router --dataset Android \
  --manifest system/data/splits/Android/router_development_manifest_valid.csv \
  --work-dir system/outputs/router_training/android_01 --gpu 0
```

For each dataset, provide:

```text
system/models/<dataset>/dt.pkl
system/models/<dataset>/rf_best.pkl
system/models/<dataset>/xgb_best.pkl
system/models/<dataset>/cnn_best.pt
system/models/<dataset>/finetuned_model.bin
system/models/<dataset>/etbert_deployment.json
system/routers/<dataset>/mlp_router.pkl
system/outputs/training_datasets/<dataset>/etbert/label_mapping.json
system/data/splits/<dataset>/router_development_manifest_valid.csv
models/encryptd_vocab.txt
ET-BERT/models/encryptd_vocab.txt
ET-BERT/models/models/pre-trained_model.bin
```

## Inference

```bash
python run_flomix.py infer --dataset Android \
  --manifest system/data/splits/Android/router_development_manifest_valid.csv \
  --name android_01 --long-flow-packets 200 --long-flow-model ETBERT
```