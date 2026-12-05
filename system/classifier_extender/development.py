import csv
import json
import time
from pathlib import Path

from .registry import ClassifierAdapter, load_registry, validate_training_ids


def augment_source(output, manifest, statistics, dataset):
    import pandas as pd
    registry = load_registry(dataset)
    held_out = set(manifest.loc[manifest.partition.isin(['router_train', 'router_val', 'final_test']), 'flow_id'])
    development = manifest.loc[manifest.partition.isin(['router_train', 'router_val'])]
    profile_path = Path(output) / 'latency_profile/expert_latency_profile.csv'
    profile = pd.read_csv(profile_path)
    table = statistics.set_index('flow_id')
    class_labels = set(manifest.loc[manifest.partition.ne('final_test'), 'label'].astype(str))
    for spec in registry['models']:
        validate_training_ids(spec, held_out)
        started = time.perf_counter()
        adapter = ClassifierAdapter(spec, dataset)
        initialization = time.perf_counter() - started
        predictions = []
        timings = []
        for row in development.itertuples(index=False):
            from router.router_config import FEATURES
            values = table.loc[row.flow_id, FEATURES].to_dict()
            started = time.perf_counter()
            predicted = adapter.predict_flow(row.pcap_path, values)
            elapsed = time.perf_counter() - started
            if predicted not in class_labels:
                raise ValueError('Extension returned an unknown class label: ' + predicted)
            predictions.append(dict(flow_id=row.flow_id, true=row.label, pred=predicted, partition=row.partition))
            if row.partition == 'router_val':
                timings.append(elapsed)
        if not timings:
            raise ValueError('Extension cost profiling requires nonempty router_val')
        pd.DataFrame(predictions).to_csv(Path(output) / 'router_development' / (spec['name'].lower() + '_predictions.csv'), index=False)
        measured = dict(Model=spec['name'], Fixed_Overhead_s=initialization,
                        Per_Flow_s=sum(timings) / len(timings), Fit_MAE_s=None, Profiled_Max_Flows=len(timings))
        profile = profile.loc[profile.Model.ne(spec['name'])]
        profile = pd.concat([profile, pd.DataFrame([measured])], ignore_index=True)
    profile.to_csv(profile_path, index=False)
    return registry['models']
