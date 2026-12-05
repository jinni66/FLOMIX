import csv
import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILTINS = ('DT', 'RF', 'XGB', 'CNN', 'ETBERT')


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def registry_path(dataset):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', dataset):
        raise ValueError('Invalid dataset identifier')
    return ROOT / 'models' / dataset / 'classifier_registry.json'


def load_registry(dataset):
    path = registry_path(dataset)
    if not path.exists():
        return dict(dataset=dataset, models=[])
    value = json.loads(path.read_text(encoding='utf-8'))
    if value.get('dataset') != dataset:
        raise ValueError('Classifier registry dataset mismatch')
    names = list(BUILTINS)
    for spec in value['models']:
        if not re.fullmatch(r'[A-Z][A-Z0-9_]{0,31}', spec['name']) or spec['name'] in names:
            raise ValueError('Duplicate or invalid classifier name')
        if spec['kind'] not in ('sklearn', 'python'):
            raise ValueError('Unsupported extension kind')
        for field in ('checkpoint', 'adapter', 'training_ids'):
            if spec.get(field):
                file = resolve(spec[field])
                if not file.is_file() or sha256(file) != spec[field + '_sha256']:
                    raise ValueError('Classifier artifact changed: ' + str(file))
        names.append(spec['name'])
    return value


def model_order(dataset):
    return [*BUILTINS, *(spec['name'] for spec in load_registry(dataset)['models'])]


def register(dataset, name, kind, checkpoint, training_ids, adapter=None):
    name = name.upper()
    if not re.fullmatch(r'[A-Z][A-Z0-9_]{0,31}', name):
        raise ValueError('Classifier names require an uppercase letter followed by letters, digits or underscores')
    registry = load_registry(dataset)
    if name in model_order(dataset):
        raise ValueError('Classifier is already registered: ' + name)
    if kind not in ('sklearn', 'python') or (kind == 'python' and adapter is None):
        raise ValueError('Python classifiers require an adapter file')
    inputs = {'checkpoint': Path(checkpoint), 'training_ids': Path(training_ids)}
    if adapter is not None:
        inputs['adapter'] = Path(adapter)
    for file in inputs.values():
        if not file.is_file():
            raise FileNotFoundError(file)
    with inputs['training_ids'].open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if 'flow_id' not in (reader.fieldnames or []):
            raise ValueError('Training IDs require a flow_id column')
        ids = [row['flow_id'] for row in reader]
    if not ids or any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError('Training IDs must be nonempty and unique')
    directory = ROOT / 'models' / dataset / 'extensions' / name
    if directory.exists():
        raise ValueError('Extension directory already exists; preserve it before retrying')
    directory.mkdir(parents=True)
    spec = dict(name=name, kind=kind, device='cpu', instances=1)
    try:
        for field, file in inputs.items():
            destination = directory / (field + file.suffix)
            shutil.copy2(file, destination)
            spec[field] = destination.relative_to(ROOT).as_posix()
            spec[field + '_sha256'] = sha256(destination)
        registry['models'].append(spec)
        target = registry_path(dataset)
        temporary = target.with_suffix('.pending.json')
        temporary.write_text(json.dumps(registry, indent=2) + '\n', encoding='utf-8')
        temporary.replace(target)
    except BaseException:
        for file in directory.iterdir():
            file.unlink()
        directory.rmdir()
        raise
    return spec


def validate_training_ids(spec, held_out):
    with resolve(spec['training_ids']).open(encoding='utf-8-sig', newline='') as stream:
        ids = {row['flow_id'] for row in csv.DictReader(stream)}
    overlap = ids.intersection(held_out)
    if overlap:
        raise ValueError('Classifier training IDs overlap router-development/test flows: ' + spec['name'])


class ClassifierAdapter:
    def __init__(self, spec, dataset):
        self.spec = spec
        self.dataset = dataset
        for field in ('checkpoint', 'adapter'):
            if spec.get(field) and sha256(resolve(spec[field])) != spec[field + '_sha256']:
                raise ValueError('Classifier artifact changed before loading: ' + spec['name'])
        if spec['kind'] == 'sklearn':
            import joblib
            self.state = joblib.load(resolve(spec['checkpoint']))
            if not isinstance(self.state, dict) or not {'model', 'features'} <= self.state.keys():
                raise ValueError('Sklearn checkpoint requires model and features fields')
            from router.router_config import FEATURES
            if not self.state['features'] or not set(self.state['features']) <= set(FEATURES):
                raise ValueError('Sklearn extensions must use the shared IPv4 statistical feature schema')
        else:
            path = resolve(spec['adapter'])
            module_spec = importlib.util.spec_from_file_location('flomix_plugin_' + spec['name'], path)
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
            self.state = module.load(str(resolve(spec['checkpoint'])), dataset=dataset, device='cpu')
            if not callable(getattr(self.state, 'predict_flow', None)):
                raise ValueError('Adapter load() must return an object with predict_flow(pcap_path, statistics)')

    def predict_flow(self, pcap_path, statistics):
        if self.spec['kind'] == 'sklearn':
            import numpy as np
            import pandas as pd
            frame = pd.DataFrame([statistics])[self.state['features']].astype('float32')
            raw = self.state['model'].predict(frame)
            encoder = self.state.get('label_encoder')
            value = encoder.inverse_transform(np.asarray(raw).astype(int))[0] if encoder is not None else raw[0]
        else:
            value = self.state.predict_flow(str(pcap_path), dict(statistics))
        if value is None or isinstance(value, (list, dict, tuple)) or not str(value):
            raise ValueError('Classifier must return one nonempty class label')
        return str(value)
