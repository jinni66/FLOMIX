import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

ORDER = ('DT', 'RF', 'XGB', 'CNN', 'ETBERT')


def fields(predictions, makespan):
    t = predictions['TTD_s'].to_numpy(float)
    if not len(t) or not np.isfinite(t).all() or (t < 0).any() or t.max() > makespan:
        raise ValueError('Invalid measured flow delivery times')
    return dict(Makespan_s=makespan, Mean_TTD_s=float(t.mean()),
        P50_TTD_s=float(np.quantile(t, .5)), P95_TTD_s=float(np.quantile(t, .95)),
        Throughput_flows_per_s=len(t)/makespan,
        Amortized_Time_Per_Flow_s=makespan/len(t), E2E_Wall_Time_s=makespan,
        Timing_Protocol='offline_common_arrival_v2',
        TTD_Origin='all PCAP jobs submitted at common request start',
        TTD_Resolution='resident CNN/ETBERT: synchronized decoded label ready; other experts: branch return',
        Packet_Arrival_Replayed=False, Online_First_Packet_TTD_Measured=False,
        Precision='FP32', CNN_Batch_Size=1, ETBERT_Batch_Size=1,
        CNN_Instances=1, ETBERT_Instances=1, CUDAGraphs_Requested=False,
        ETBERT_Encoding_Effective='reference')


def parallel_labels(branches, labels, started):


    def deliver(name, function):
        begin = time.perf_counter()
        result = function().copy()
        result['flow_id'] = result.flow_id.astype(str)
        result['label'] = result.flow_id.map(labels)
        result['model'] = name
        if result[['flow_id', 'label', 'pred']].isna().any().any() or result.flow_id.duplicated().any():
            raise ValueError('Incomplete native labels: '+name)


        ready = result['Label_Ready_Clock_s'].to_numpy(float) - started if 'Label_Ready_Clock_s' in result else None
        result = result[['flow_id', 'label', 'pred', 'model']].copy()

        delivered = time.perf_counter()-started
        result['Arrival_Offset_s'] = 0.
        if ready is not None and (not np.isfinite(ready).all() or (ready < 0).any() or (ready > delivered).any()):
            raise ValueError('Invalid expert label-ready clock: '+name)
        result['Completion_Offset_s'] = delivered if ready is None else ready
        result['TTD_s'] = delivered if ready is None else ready
        return result, time.perf_counter()-begin
    completed = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(deliver, n, f): n for n, f in branches.items()}
        for future in as_completed(futures):
            completed[futures[future]] = future.result()
    return completed


def native_branches(args, index, assignments, model_dir, workdir, statistics=None, cached=None):
    from pathlib import Path
    model_dir, workdir = Path(model_dir).resolve(), Path(workdir).resolve()
    from inference.run_confidence_cascade_mint import cnn_stage, etbert_stage, parallel_extract, tree_predict_stage
    branches = {}
    cached = cached or {}
    def tree(name, part):
        if statistics is None:
            jobs = [(fid, '', str(index[fid])) for fid in part.flow_id]
            frame = pd.DataFrame(parallel_extract(jobs, statistics_task, args.longflow_workers))
        else:
            frame = statistics.set_index('flow_id', drop=False).loc[part.flow_id].reset_index(drop=True)
        return pd.DataFrame(dict(flow_id=frame.flow_id, pred=tree_predict_stage(name, frame, model_dir, None)))
    for name in ORDER:
        part = assignments.loc[assignments.selected_model.eq(name), ['flow_id', 'label']].copy()
        if part.empty:
            continue
        if name in cached:
            branches[name] = lambda n=name, p=part: pd.DataFrame(dict(flow_id=p.flow_id.to_numpy(),
                pred=cached[n].loc[p.flow_id].to_numpy()))
        elif name in ORDER[:3]:
            branches[name] = lambda n=name, p=part: tree(n, p)
        elif name == 'CNN':
            branches[name] = lambda p=part: cnn_stage(args.dataset, p, index, model_dir, args.cnn_gpu,
                1, args.feature_workers, 1, workdir)
        else:
            branches[name] = lambda p=part: etbert_stage(args, p, index, workdir)
    return branches


def statistics_task(item):
    from adapter.statistical_adapter import extract_statistical_features
    fid, label, path = item
    feature = extract_statistical_features(path)
    if feature is None:
        raise ValueError('Invalid PCAP: '+str(path))
    return dict(feature, flow_id=fid, label=label)


def execute(args, index, labels, route, model_dir, workdir, extractor=None, prepare=None, branch_factory=None):

    started = time.perf_counter()
    feature_begin = started
    statistics = None
    if extractor is not None:
        from inference.run_confidence_cascade_mint import parallel_extract
        worker, jobs = extractor(index, labels)
        extracted = parallel_extract(jobs, worker, args.longflow_workers)
        short = pd.DataFrame([x['feature'] for x in extracted if x['kind']=='short'])
        long = [x for x in extracted if x['kind']=='long']
        if short.empty:
            short = pd.DataFrame(columns=['flow_id','label'])
        statistics = short
    else:
        short, long = None, []
    feature_seconds = time.perf_counter()-feature_begin if extractor is not None else 0.
    probe_begin = time.perf_counter()
    cached, probe_diagnostics = {}, {}
    if prepare is not None:
        if statistics is None: raise ValueError('Expert context requires statistical features')
        statistics, cached, probe_diagnostics = prepare(statistics)
        short = statistics
    probe_seconds = time.perf_counter()-probe_begin if prepare is not None else 0.
    decision_begin = time.perf_counter()
    assignments = route(short, long)
    decision_seconds = time.perf_counter()-decision_begin
    if assignments.flow_id.duplicated().any() or set(assignments.flow_id)!=set(index):
        raise ValueError('Routing population mismatch')
    if not assignments.selected_model.isin(ORDER).all():
        raise ValueError('Unknown expert route')
    dispatch_begin = time.perf_counter()
    branches = (branch_factory or native_branches)(args, index, assignments, model_dir, workdir, statistics, cached)
    dispatch_seconds = time.perf_counter()-dispatch_begin
    branch_begin = time.perf_counter()
    completed = parallel_labels(branches, labels, started)
    branch_seconds = time.perf_counter()-branch_begin
    merge_begin = time.perf_counter()
    predictions = pd.concat([v[0] for v in completed.values()], ignore_index=True)
    if predictions.flow_id.duplicated().any() or set(predictions.flow_id)!=set(index):
        raise ValueError('Inference population mismatch')
    predictions = predictions.set_index('flow_id').loc[list(index)].reset_index()
    makespan = time.perf_counter()-started
    summary = fields(predictions, makespan)
    summary.update(Shared_Feature_Time_s=feature_seconds, Router_Decision_Time_s=decision_seconds,
        Probe_Expert_Time_s=probe_seconds, **probe_diagnostics,
        Shared_Statistics_Router_Feature_Time_s=feature_seconds,
        Dispatch_Preparation_s=dispatch_seconds, Parallel_Expert_Span_s=branch_seconds,
        Label_Merge_And_Check_s=makespan-(merge_begin-started),
        **{n+'_Branch_Time_s':completed[n][1] if n in completed else 0. for n in ORDER},
        **{n+'_Assigned_Flows':int(assignments.selected_model.eq(n).sum()) for n in ORDER})
    return summary, assignments, predictions
