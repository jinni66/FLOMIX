import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from inference.offline_timing import execute, ORDER


def run(args, kind, route_short, executor=None, *, routing_policy='saved'):
    from inference.run_parallel_routed_mint import final_test_index, validate_expert_label_vocabularies
    from inference.run_confidence_cascade_mint import longflow_statistics_task
    root = Path(__file__).resolve().parents[1]
    args.output_dir = args.output_dir.resolve()
    io_mode=getattr(args,'etbert_io_mode','original')
    reference_path=getattr(args,'reference_predictions',None)
    direct = routing_policy == 'direct_max_correctness'
    no_long_guard = routing_policy == 'saved_no_long_guard'
    guard_packets = getattr(args, 'guard_packets', None)
    guard_model = getattr(args, 'guard_model', 'ETBERT')
    partition = getattr(args, 'guard_partition', 'final_test')
    if guard_packets is not None and (kind != 'mlp' or routing_policy != 'saved'
                                      or executor is None or guard_packets < 1):
        raise ValueError('Guard sweep requires a positive cutoff and the resident saved MLP')
    cutoff = None if no_long_guard else (200 if guard_packets is None else guard_packets)
    strict_reference = routing_policy == 'saved' and cutoff == 200 and guard_model == 'ETBERT' and partition == 'final_test'
    if direct and (kind!='mlp' or executor is None or reference_path is not None):
        raise ValueError('Direct max-correctness requires the resident MLP without a reference')
    if routing_policy not in ('saved','direct_max_correctness') and (
            routing_policy not in ('max_correctness','saved_no_long_guard') or kind != 'mlp'
            or executor is None or reference_path is None or not reference_path.is_file()):
        raise ValueError('Routing ablations require the resident MLP and a frozen reference')
    if not direct and partition != 'router_val' and io_mode in ['bulk','profile','exact','compiled'] and (reference_path is None or not reference_path.is_file()):
        raise ValueError('Profile/optimized I/O requires existing frozen reference predictions for exact parity checking')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('Use a new empty output directory')
    for key in ['cnn_batch_size','etbert_batch_size','cnn_instances','etbert_instances']:
        if getattr(args,key,1)!=1:
            raise ValueError('This protocol requires batch=1 and instances=1')
        setattr(args,key,1)
    args.etbert_seq_length = None
    args.tree_batch_size = None
    filename = {'mlp':'mlp_router.pkl','gmm':'shared_statistics_gmm_router.pkl',
                'dt':'dt_cascade_router.pkl'}[kind]
    path = args.router_dir/filename
    if kind=='mlp' and getattr(args,'router_checkpoint',None) is not None:
        path=Path(args.router_checkpoint)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    package = joblib.load(path)
    if kind=='mlp':
        import torch
        torch.set_num_threads(int(package.get('threads',4)))
    if package.get('dataset',args.dataset)!=args.dataset:
        raise ValueError('Router dataset mismatch')
    if kind=='mlp':
        if (package.get('feature_extractor')=='ipv4_prefix_tree_context_v1' or
            any(package.get(k) is not None for k in ['budget_policy','quality_guard']) or
            package.get('router_type')=='relative_outcome_mlp'):
            raise ValueError('Only original statistics MLP packages are supported; no context/budget/gain policies')
    worker = longflow_statistics_task
    prefix = kind=='mlp' and len(package['features'])!=22
    if prefix:
        from mlp_main.router.statistics import prefix_statistics_task, feature_names
        if package['features']!=feature_names(int(package['prefix_packets'])):
            raise ValueError('Unsupported original statistical/prefix feature schema')
        worker = prefix_statistics_task
    def extractor(index, labels):
        jobs = [(fid,labels[fid],str(p),cutoff) for fid,p in index.items()]
        if prefix:
            jobs = [(*j,int(package['prefix_packets'])) for j in jobs]
        return worker,jobs
    def route(short,long):
        if no_long_guard and any(row['observed_ip_packets'] >= 200 for row in long):
            raise ValueError('Long-flow extraction unexpectedly stopped at the guard threshold')
        if short.empty:
            selected = np.asarray([],dtype=object)
        else:
            selected = route_short(short,package)[0]
        frame = short[['flow_id','label']].copy()
        frame['selected_model'] = selected
        frame['longflow_guard'] = False
        if no_long_guard:
            frame['meets_200_packet_threshold'] = (
                short['observed_ip_packets'].ge(200) if not short.empty else False)
        if long:
            frame = pd.concat([frame,pd.DataFrame([dict(flow_id=str(x['flow_id']),label=str(x['label']),
                selected_model=guard_model,longflow_guard=not no_long_guard) for x in long])],ignore_index=True)
            if no_long_guard:
                frame['meets_200_packet_threshold'] = frame['meets_200_packet_threshold'].eq(True)
        return frame
    if partition == 'router_val':
        from mlp_main.router.inference_io import final_test_index as manifest_index
        index, labels = manifest_index(args.manifest, partition=partition)
    else:
        index,labels = final_test_index(args.manifest)
    model_dir = root/'models'/args.dataset
    validate_expert_label_vocabularies(model_dir, labels.values())
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if executor is not None and reference_path is not None:
        from mlp_main.encoding.parity import load_reference
        load_reference(reference_path,index,labels)
    summary,assignments,predictions = (executor or execute)(args,index,labels,route,model_dir,args.output_dir,extractor)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Frozen router changed during inference')
    summary.update(Dataset=args.dataset,Validated_Manifest=str(args.manifest.resolve()),
        Method=kind+'_router_parallel_experts',Flows=len(index),Coverage=1.,
        Accuracy=float(accuracy_score(predictions.label,predictions.pred)),
        Macro_F1=float(f1_score(predictions.label,predictions.pred,average='macro',zero_division=0)),
        Router_Type=package.get('router_type',kind),Router_Package_SHA256=digest,
        Router_Feature_Count=len(package['features']),
        Long_Flow_Packet_Threshold=cutoff,
        Long_Flow_Forced_Model=None if no_long_guard else guard_model,
        Long_Flow_Flows=int(assignments.longflow_guard.sum()),
        Statistical_Features_Reused=True,Tree_Context_Enabled=False,
        Saved_Guard_Overridden=(no_long_guard or package.get('long_flow_packet_threshold')!=cutoff or package.get('longflow_model')!=guard_model))
    if guard_packets is not None:
        summary['Guard_Sweep_Partition'] = partition
    if no_long_guard:
        long_routes = assignments.loc[assignments.meets_200_packet_threshold,'selected_model']
        summary.update(Flows_At_Least_200_Packets=len(long_routes),
                       Long_Flows_Routed_Outside_ETBERT=int(long_routes.ne('ETBERT').sum()))
    mismatch_count=0
    if reference_path is not None:
        reference=pd.read_csv(reference_path,dtype={'flow_id':str,'pred':str,'model':str})
        if (not {'flow_id','pred','model'}<=set(reference) or reference.flow_id.duplicated().any()
            or set(reference.flow_id)!=set(predictions.flow_id)):
            raise ValueError('Frozen reference population/schema mismatch')
        expected=reference.set_index('flow_id').loc[predictions.flow_id]
        mismatch=(predictions.pred.to_numpy(str)!=expected.pred.to_numpy(str)) | (predictions.model.to_numpy(str)!=expected.model.to_numpy(str))
        differences=predictions.loc[mismatch,['flow_id','pred','model']].copy()
        differences['reference_pred']=expected.pred.to_numpy(str)[mismatch]
        differences['reference_model']=expected.model.to_numpy(str)[mismatch]
        differences.to_csv(args.output_dir/'reference_mismatches.csv',index=False)
        mismatch_count=int(mismatch.sum())
    summary.update(ETBERT_IO_Mode=io_mode,Reference_Compared=reference_path is not None,
        Prediction_Reference_Mismatches=mismatch_count,
        Exact_Reference_Preserved=reference_path is not None and mismatch_count==0,
        Routing_Reference_Mismatches=int((predictions.model.to_numpy(str)!=expected.model.to_numpy(str)).sum()) if reference_path is not None else 0,
        Run_Status='REFERENCE_MISMATCH' if mismatch_count and strict_reference else 'COMPLETED')
    if kind=='mlp':
        summary.update(Routing_Policy=routing_policy,
                       Saved_Cost_Penalty=package.get('cost_penalty'),
                       Saved_Reliability_Threshold=package.get('reliability_threshold'),
                       Saved_Quality_Rule=package.get('quality_preserving_rule'))
    predictions.to_csv(args.output_dir/'parallel_routed_predictions.csv',index=False)
    predictions[['flow_id','model','Arrival_Offset_s','Completion_Offset_s','TTD_s']].to_csv(args.output_dir/'flow_timing.csv',index=False)
    assignments.to_csv(args.output_dir/'router_assignments.csv',index=False)
    pd.DataFrame([summary]).to_csv(args.output_dir/'parallel_routed_summary.csv',index=False)
    print(pd.DataFrame([summary]).to_string(index=False))
    if mismatch_count and strict_reference:
        raise RuntimeError('Optimized execution changed routing or labels; preserved actual outputs, optimization NOT accepted')
    return summary
