# FLOMIX

FLOMIX is a traffic classification system that combines cost-aware per-flow routing with load-aware resource scheduling across heterogeneous classifiers.

## Framework

- **Data and Feature Processors:** prepare flow data and extract routing and classifier inputs.
- **Cost-Aware Flow Router:** estimate each classifier's correctness probability using an MLP, calibrate the probabilities, and select a classifier using a reliability threshold and profiled costs. A long-flow fast path bounds routing-feature extraction work.
- **Classifier Pool:** execute DT, RF, XGB, CNN, and ET-BERT.
- **Load-Aware Resource Scheduler:** sample queue depths every 25 ms and use measured service times to adjust active instances within a shared budget.
- **Classifier Extender:** register additional classifiers, such as YaTC, and rebuild the correctness MLP and calibration for the expanded pool.

`run_flomix.py` is the single entry point; implementation modules are in `system/`. Classifier weights are stored in `system/models/<dataset>/`, routers in `system/routers/<dataset>/`, and generated data splits in `system/data/splits/<dataset>/`. Weights and datasets are not included.

Upstream models: [ET-BERT](https://github.com/linwhitehat/ET-BERT) and [YaTC](https://github.com/NSSL-SJTU/YaTC).

## Commands

Run from the project root on Linux with a compatible CUDA-enabled PyTorch installation. Examples use Android; replace the dataset name as needed.

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Prepare data

The PCAP directory contains `train/`, `val/`, and `test/`. Create a split once and reuse it for training and evaluation.

```bash
python run_flomix.py prepare-data --dataset Android --create-split --pcap-root /path/to/Android
```

### Train classifiers

Obtain the ET-BERT vocabulary and pretrained model from its upstream repository. Place the vocabulary at both `models/encryptd_vocab.txt` and `ET-BERT/models/encryptd_vocab.txt`, and the pretrained model at `ET-BERT/models/models/pre-trained_model.bin`.

```bash
python run_flomix.py train-classifier --dataset Android --model all --gpu 0
```

Use `--model DT`, `RF`, `XGB`, `CNN`, or `ETBERT` to train one classifier.

### Train the router

```bash
python run_flomix.py train-router --dataset Android \
  --manifest system/data/splits/Android/router_development_manifest_valid.csv \
  --work-dir system/outputs/router_training/android_01 --gpu 0
```

### Run FLOMIX

```bash
python run_flomix.py infer --dataset Android \
  --manifest system/data/splits/Android/router_development_manifest_valid.csv \
  --name android_01 --long-flow-packets 200 --long-flow-model ETBERT
```

Use the long-flow threshold selected for your deployment. Results are saved under `system/outputs/inference/`.

### Extend the classifier pool (optional)

For YaTC, install its additional dependencies and place the author's pretrained checkpoint at `models/yatc/pretrained-model.pth`.

```bash
python -m pip install -r requirements-yatc.txt
python run_flomix.py train-classifier --dataset Android --model YATC --gpu 0
python run_flomix.py extend-classifier --dataset Android --name YATC \
  --manifest system/data/splits/Android/router_development_manifest_valid.csv \
  --work-dir system/outputs/router_training/android_yatc_01 --gpu 0
```

This trains YaTC and rebuilds the router for six classifiers. YaTC extension inference currently uses a CPU worker; training supports CUDA. Full GPU training and inference have not been verified in this release environment.

Use a new `--work-dir` or inference `--name` for each run. See `python run_flomix.py COMMAND --help` for other options.

## Dataset

The datasets for traffic and their labels can be downloaded at:

ISCXVPN2016: https://www.unb.ca/cic/datasets/vpn.html

USTC-TFC2016: https://github.com/davidyslu/USTC-TFC2016

CICIoT2023: https://www.unb.ca/cic/datasets/iotdataset-2023.html

CrossPlatform (Android): https://recon.meddle.mobi/cross-market.html

APP2023：https://drive.google.com/file/d/1mmxWX0Di3wxYSomLh-x5f1n89gxeieSV/view

CipherSpectrum-2025：https://cgi.cse.unsw.edu.au/~cspectrum/
