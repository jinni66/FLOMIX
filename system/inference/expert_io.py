from __future__ import annotations
import json
import sys
from pathlib import Path
import joblib
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TREE_MODELS = ('DT', 'RF', 'XGB')
HEADER_ROUTER_POLICIES = {'contrastive_correct_flow_cluster_router', 'reliability_gated_contrastive_router', 'simple_router_baseline'}

def prediction_frame(model, source, labels):
    if source.empty:
        return pd.DataFrame(columns=['flow_id', 'label', 'pred', 'model'])
    result = source[['flow_id', 'pred']].copy()
    result['flow_id'] = result['flow_id'].astype(str)
    result['label'] = result['flow_id'].map(labels)
    if result['label'].isna().any() or result['flow_id'].duplicated().any():
        raise RuntimeError('{} branch produced invalid flow IDs'.format(model))
    result['model'] = model
    return result[['flow_id', 'label', 'pred', 'model']]

def final_test_index(manifest: Path):
    if not manifest.exists():
        raise FileNotFoundError('Missing validated manifest: {}. Run build/validate_flow_manifest.py first.'.format(manifest))
    frame = pd.read_csv(manifest, dtype={'flow_id': str})
    required = {'flow_id', 'label', 'partition', 'pcap_path'}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError('Manifest misses {}'.format(sorted(missing)))
    frame = frame.loc[frame['partition'].eq('final_test')].copy()
    if frame.empty or frame['flow_id'].duplicated().any():
        raise ValueError('Validated manifest has no final_test flows or duplicate flow IDs')
    absent = [path for path in frame['pcap_path'] if not Path(path).is_file()]
    if absent:
        raise FileNotFoundError('Manifest references missing PCAP: {}'.format(absent[0]))
    return (dict(zip(frame['flow_id'].astype(str), frame['pcap_path'].map(Path))), dict(zip(frame['flow_id'].astype(str), frame['label'].astype(str))))

def validate_expert_label_vocabularies(model_dir: Path, expected_labels):
    expected = set(map(str, expected_labels))
    for name, filename in {'DT': 'dt.pkl', 'RF': 'rf_best.pkl', 'XGB': 'xgb_best.pkl'}.items():
        path = model_dir / filename
        if not path.exists():
            raise FileNotFoundError('Missing {} checkpoint: {}'.format(name, path))
        checkpoint = joblib.load(path)
        encoder = checkpoint.get('label_encoder')
        if encoder is None:
            continue
        actual = set(map(str, encoder.classes_))
        if actual != expected:
            raise RuntimeError('{} checkpoint label set does not match final-test labels. Checkpoint-only labels: {}; test-only labels: {}. Rebuild and retrain models/{}/{} for this dataset.'.format(name, sorted(actual - expected)[:8], sorted(expected - actual)[:8], model_dir.name, name))
    cnn_path = model_dir / 'cnn_best.pt'
    if not cnn_path.exists():
        raise FileNotFoundError('Missing CNN checkpoint: {}'.format(cnn_path))
    import torch
    cnn_checkpoint = torch.load(cnn_path, map_location='cpu')
    actual = set(map(str, cnn_checkpoint.get('classes', [])))
    if actual and actual != expected:
        raise RuntimeError('CNN checkpoint label set does not match final-test labels. Checkpoint-only labels: {}; test-only labels: {}. Rebuild and retrain models/{}/cnn_best.pt for this dataset.'.format(sorted(actual - expected)[:8], sorted(expected - actual)[:8], model_dir.name))
    label_map_path = ROOT / 'outputs' / 'training_datasets' / model_dir.name / 'etbert' / 'label_mapping.json'
    if not label_map_path.exists():
        raise FileNotFoundError('Missing ET-BERT label mapping: {}'.format(label_map_path))
    actual = set(map(str, json.loads(label_map_path.read_text(encoding='utf-8')).keys()))
    if actual != expected:
        raise RuntimeError('ET-BERT label mapping does not match final-test labels. Mapping-only labels: {}; test-only labels: {}. Rebuild the app-specific ET-BERT dataset and checkpoint.'.format(sorted(actual - expected)[:8], sorted(expected - actual)[:8]))
