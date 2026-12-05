from __future__ import annotations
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
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'inference'))
from adapter.cnn_adapter import extract_cnn_features
from adapter.etbert_adapter import extract_etbert_features
from etbert_config import sequence_length as etbert_sequence_length
ALL_MODELS = ('DT', 'RF', 'XGB', 'CNN', 'ETBERT')

def etbert_label_count(label_map: Path) -> int:
    if not label_map.exists():
        raise FileNotFoundError('Missing ET-BERT label mapping: {}'.format(label_map))
    mapping = json.loads(label_map.read_text(encoding='utf-8'))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError('ET-BERT label mapping must be a non-empty JSON object: {}'.format(label_map))
    return len(mapping)

def extract_cnn_task(item):
    flow_id, pcap_path = item
    return (flow_id, extract_cnn_features(pcap_path))

def extract_etbert_task(item):
    flow_id, pcap_path = item
    return (flow_id, extract_etbert_features(pcap_path))

def longflow_statistics_task(item):
    flow_id, label, pcap_path, threshold = item
    from adapter.statistical_adapter import extract_statistical_features
    feature = extract_statistical_features(pcap_path, stop_at_valid_packets=threshold)
    if feature is None:
        return {'kind': 'long', 'flow_id': flow_id, 'label': label, 'observed_ip_packets': 0, 'reason': 'invalid_flow'}
    if feature.pop('_long_flow', False):
        return {'kind': 'long', 'flow_id': flow_id, 'label': label, 'observed_ip_packets': feature['_observed_ip_packets']}
    feature.update({'flow_id': flow_id, 'label': label, 'observed_ip_packets': feature['pkt_num']})
    return {'kind': 'short', 'feature': feature}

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
    return (confidence, margin, entropy)

def tree_stage(name, frame, model_dir, batch_size=None):
    filename = {'DT': 'dt.pkl', 'RF': 'rf_best.pkl', 'XGB': 'xgb_best.pkl'}[name]
    check = joblib.load(model_dir / filename)
    X = frame[check['features']].astype('float32')
    if batch_size is None or batch_size >= len(X):
        probability = check['model'].predict_proba(X)
        raw = check['model'].predict(X)
    else:
        probabilities, predictions = ([], [])
        for start in range(0, len(X), batch_size):
            batch = X.iloc[start:start + batch_size]
            probabilities.append(check['model'].predict_proba(batch))
            predictions.append(check['model'].predict(batch))
        probability = np.concatenate(probabilities, axis=0)
        raw = np.concatenate(predictions, axis=0)
    encoder = check.get('label_encoder')
    pred = encoder.inverse_transform(raw.astype(int)) if encoder is not None else raw
    confidence, margin, entropy = uncertainty_features(probability)
    return (np.asarray(pred).astype(str), confidence, margin, entropy)

def tree_predict_stage(name, frame, model_dir, batch_size=None):
    filename = {'DT': 'dt.pkl', 'RF': 'rf_best.pkl', 'XGB': 'xgb_best.pkl'}[name]
    check = joblib.load(model_dir / filename)
    values = frame[check['features']].astype('float32')
    if batch_size is None or batch_size >= len(values):
        raw = check['model'].predict(values)
    else:
        raw = np.concatenate([check['model'].predict(values.iloc[start:start + batch_size]) for start in range(0, len(values), batch_size)])
    encoder = check.get('label_encoder')
    return encoder.inverse_transform(np.asarray(raw).astype(int)) if encoder is not None else np.asarray(raw).astype(str)

def pcap_index(dataset):
    result = {}
    root = ROOT.parent / 'data' / 'splitted_flow_pcaps' / dataset / 'test'
    for label_dir in root.iterdir():
        if label_dir.is_dir():
            for pcap in label_dir.glob('*.pcap'):
                result[pcap.stem] = pcap
    return result

def cnn_stage(dataset, frame, index, model_dir, gpu, batch_size, feature_workers, instances, output_dir, return_timings=False):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(model_dir).resolve()
    feature_started = time.perf_counter()
    features, ids = ([], [])
    jobs = [(flow_id, str(index[flow_id])) for flow_id in frame['flow_id'].astype(str)]
    for flow_id, feature in parallel_extract(jobs, extract_cnn_task, feature_workers):
        if feature is not None:
            features.append(feature)
            ids.append(flow_id)
    feature_elapsed = time.perf_counter() - feature_started
    if not features:
        empty = pd.DataFrame(columns=['flow_id', 'pred', 'confidence', 'margin', 'entropy'])
        return (empty, {'feature_extraction_s': feature_elapsed, 'model_inference_s': 0.0}) if return_timings else empty
    if instances < 1:
        raise ValueError('--cnn-instances must be at least one')
    inference_started = time.perf_counter()
    worker_count = min(instances, len(features))
    processes, outputs = ([], [])
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    worker = ROOT / 'inference' / 'run_cnn_worker.py'
    for worker_id in range(worker_count):
        selected = np.arange(worker_id, len(features), worker_count)
        input_file = output_dir / 'cnn_features_worker_{}.npy'.format(worker_id)
        ids_file = output_dir / 'cnn_ids_worker_{}.npy'.format(worker_id)
        result_file = output_dir / 'cnn_predictions_worker_{}.csv'.format(worker_id)
        np.save(input_file, np.asarray([features[item] for item in selected], dtype=np.float32))
        np.save(ids_file, np.asarray([ids[item] for item in selected], dtype=object))
        processes.append(subprocess.Popen([sys.executable, str(worker), '--dataset', dataset, '--model-dir', str(model_dir), '--input', str(input_file), '--ids', str(ids_file), '--output', str(result_file), '--batch-size', str(batch_size)], env=env))
        outputs.append(result_file)
    for process in processes:
        if process.wait() != 0:
            raise RuntimeError('A CNN worker failed; reduce --cnn-instances or inspect its terminal output')
    result = pd.concat([pd.read_csv(path, dtype={'flow_id': str}) for path in outputs], ignore_index=True)
    if result['flow_id'].duplicated().any() or len(result) != len(ids):
        raise RuntimeError('CNN replica workers did not produce one prediction per input flow')
    inference_elapsed = time.perf_counter() - inference_started
    if return_timings:
        return (result, {'feature_extraction_s': feature_elapsed, 'model_inference_s': inference_elapsed})
    return result

def etbert_stage(args, frame, index, output_dir, return_timings=False):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    etbert_root = Path(args.etbert_root or ROOT.parent / 'ET-BERT').resolve()
    model = ROOT / 'models' / args.dataset / 'finetuned_model.bin'
    seq_length = args.etbert_seq_length or etbert_sequence_length(model)
    label_map = ROOT / 'outputs' / 'training_datasets' / args.dataset / 'etbert' / 'label_mapping.json'
    vocab = ROOT.parent / 'models' / 'encryptd_vocab.txt'
    labels = dict(zip(frame['flow_id'].astype(str), frame['label'].astype(str)))
    jobs = [(flow_id, str(index[flow_id])) for flow_id in frame['flow_id'].astype(str)]
    feature_started = time.perf_counter()
    extracted = parallel_extract(jobs, extract_etbert_task, args.feature_workers)
    extracted = [(flow_id, tokens) for flow_id, tokens in extracted if tokens is not None]
    feature_elapsed = time.perf_counter() - feature_started
    if not extracted:
        empty = pd.DataFrame(columns=['flow_id', 'pred'])
        return (empty, {'feature_extraction_s': feature_elapsed, 'model_inference_s': 0.0}) if return_timings else empty
    if args.etbert_instances < 1:
        raise ValueError('--etbert-instances must be at least one')
    inference_started = time.perf_counter()
    worker_count = min(args.etbert_instances, len(extracted))
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = str(args.etbert_gpu)
    env['PYTHONPATH'] = env.get('PYTHONPATH', '') + os.pathsep + str(etbert_root)
    processes = []
    prediction_files = []
    for worker_id in range(worker_count):
        part = extracted[worker_id::worker_count]
        input_file = output_dir / 'etbert_remaining_worker_{}.tsv'.format(worker_id)
        prediction_file = output_dir / 'etbert_predictions_worker_{}.csv'.format(worker_id)
        with input_file.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle, delimiter='\t')
            writer.writerow(['flow_id', 'label', 'text_a'])
            for flow_id, tokens in part:
                writer.writerow([flow_id, labels[flow_id], tokens])
        command = [sys.executable, str(etbert_root / 'inference' / 'infer_etbert.py'), '--test_path', str(input_file), '--prediction_path', str(prediction_file), '--label_map_path', str(label_map), '--labels_num', str(etbert_label_count(label_map)), '--load_model_path', str(model), '--vocab_path', str(vocab), '--seq_length', str(seq_length), '--batch_size', str(args.etbert_batch_size)]
        if getattr(args, 'etbert_io_mode', 'original') == 'bulk':
            command = [sys.executable, str(ROOT / 'inference/run_etbert_bulk_io.py'), '--source-file', str(etbert_root / 'inference/infer_etbert.py'), '--', *command[2:]]
        elif getattr(args, 'etbert_io_mode', 'original') in ['profile', 'exact', 'compiled']:
            command = [sys.executable, str(ROOT / 'mlp_main/encoding/native_worker.py'), '--source-file', str(etbert_root / 'inference/infer_etbert.py'), '--mode', {'profile': 'reference', 'exact': 'optimized', 'compiled': 'compiled'}[args.etbert_io_mode], '--', *command[2:]]
        processes.append(subprocess.Popen(command, cwd=str(etbert_root), env=env))
        prediction_files.append(prediction_file)
    for process in processes:
        if process.wait() != 0:
            raise RuntimeError('An ETBERT worker failed; reduce --etbert-instances or inspect its terminal output')
    frames = []
    for prediction_file in prediction_files:
        result = pd.read_csv(prediction_file, sep='\t', dtype={'flow_id': str})
        if not {'flow_id', 'true', 'pred'}.issubset(result.columns):
            result = pd.read_csv(prediction_file, dtype={'flow_id': str})
        frames.append(result[['flow_id', 'pred']])
    result = pd.concat(frames, ignore_index=True)
    inference_elapsed = time.perf_counter() - inference_started
    if return_timings:
        return (result, {'feature_extraction_s': feature_elapsed, 'model_inference_s': inference_elapsed})
    return result
