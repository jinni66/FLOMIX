import argparse
from contextlib import nullcontext
import csv
import hashlib
import inspect
import json
import multiprocessing as mp
import queue
import time
from pathlib import Path
from flomix_runtime.engine import replay
from flomix_runtime.adaptive import AdaptiveController,AdaptiveReadyQueue
from flomix_runtime.resource_scheduler import ExpertQueue,ResourceController,active_worker_seconds
from flomix_runtime.trace import prepare
from flomix_runtime.workers import ETBERT_BATCH_SIZES,route_worker,expert_worker,etbert_prep_worker
from flomix_runtime.stages import stage_metrics

ROOT=Path(__file__).resolve().parents[1]
DATASETS=['Android','ustc-tfc-2016','app-2023','iscx-vpn-2016','cs-2025','cic-2023']
PUBLIC_COLUMNS=['Dataset','Method','Flows','Coverage','Accuracy','Macro_F1','Makespan_s','Mean_TTD_s',
    'P50_TTD_s','P95_TTD_s','CNN_Batch_Size','ETBERT_Batch_Size','Shared_Feature_Time_s',
    'Router_Decision_Time_s','DT_Branch_Time_s','RF_Branch_Time_s','XGB_Branch_Time_s','CNN_Branch_Time_s',
    'ETBERT_Branch_Time_s','DT_Assigned_Flows','RF_Assigned_Flows','XGB_Assigned_Flows',
    'CNN_Assigned_Flows','ETBERT_Assigned_Flows']

def write_csv(path,rows,public=False):
    keys=list(PUBLIC_COLUMNS) if public else list(dict.fromkeys(k for r in rows for k in r))
    if public and any(r.get('Method')=='MLP_async_pcap' for r in rows):
        keys=keys+['Completed_Flows','Throughput_flows_per_s','Mean_TTD_ms','P50_TTD_ms','P95_TTD_ms','Run_Status']
    if public and any(r.get('Method')=='MLP_packet_paced_replay' for r in rows):
        keys=keys+['Partition','Completed_Flows','Offered_Flows_Per_s','Throughput_flows_per_s',
                   'Mean_TTD_ms','P50_TTD_ms','P95_TTD_ms','Within_16ms_Rate',
                   'Scheduled_Collection_Within_16ms_Rate','Run_Status']
    if public:
        for row in rows:
            for key in row:
                if key.endswith(('_Branch_Time_s', '_Assigned_Flows')) and key not in keys:
                    keys.append(key)
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader()
        if public:w.writerows(dict(r,Method=r.get('Method','MLP')) for r in rows)
        else:w.writerows(rows)

def summary(rows,labels):
    import numpy as np
    arrived=[r for r in rows if r['Status']!='NOT_ARRIVED']
    completed=[r for r in arrived if r['Status']=='COMPLETED']
    t=np.asarray([r['TTD_s'] for r in completed],dtype=float)
    result=dict(Planned_Flows=len(rows),Flows=len(arrived),Completed_Flows=len(completed),
        Coverage=len(completed)/len(arrived) if arrived else None,
        Miss_Rate=1-len(completed)/len(arrived) if arrived else None,
        Accuracy=None,Macro_F1=None,Mean_TTD_s=None,P50_TTD_s=None,P95_TTD_s=None,
        Mean_TTD_ms=None,P50_TTD_ms=None,P95_TTD_ms=None,Makespan_s=None,
        Within_16ms_Rate=float((t<=.016).sum())/len(arrived) if arrived else None)
    if len(t):
        if not np.isfinite(t).all() or (t<0).any():raise ValueError('Invalid measured per-flow latency')
        truth=[str(labels[r['flow_id']]) for r in completed];pred=[str(r['pred']) for r in completed]
        classes=set(truth)|set(pred)
        f1=[]
        for c in classes:
            tp=sum(a==c and b==c for a,b in zip(truth,pred))
            f1.append(2*tp/(sum(a==c for a in truth)+sum(b==c for b in pred)))
        result.update(Accuracy=sum(a==b for a,b in zip(truth,pred))/len(truth),Macro_F1=sum(f1)/len(f1),
            Mean_TTD_s=float(t.mean()),P50_TTD_s=float(np.quantile(t,.5)),P95_TTD_s=float(np.quantile(t,.95)))
        for name in ['Mean','P50','P95']:result[name+'_TTD_ms']=result[name+'_TTD_s']*1000
        result['Latency_Population']='completed flows only; missing flows separately reported'
    return result

def replay_index(manifest, partition):
    if partition == 'final_test':
        from mlp_main.router.inference_io import final_test_index
        return final_test_index(manifest)

    index, labels = {}, {}
    with Path(manifest).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'flow_id', 'partition', 'pcap_path', 'label'}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError('Manifest misses columns: ' + ', '.join(sorted(missing)))
        for row in reader:
            if row['partition'] != partition:
                continue
            flow_id, pcap, label = row['flow_id'], row['pcap_path'], row['label']
            if not flow_id or not pcap or not label or flow_id in index:
                raise ValueError(f'Manifest requires unique, complete {partition} flows')
            path = Path(pcap)
            if not path.is_file():
                raise FileNotFoundError('Manifest references missing PCAP: ' + str(path))
            index[flow_id] = path
            labels[flow_id] = label
    if not index:
        raise ValueError(f'Manifest contains no {partition} flows')
    return index, labels


def run_one(a,dataset):
    file_mode=getattr(a,'input_mode','packets')=='pcap'
    from mlp_main.artifacts import paths
    output=a.output_root.resolve()/a.run_tag/dataset
    manifest=(a.manifest.resolve() if a.manifest else ROOT/'data/splits'/dataset/'router_development_manifest_valid.csv')
    router,reference,_=paths(a.source_batch.resolve()/dataset)
    import joblib
    from classifier_extender.registry import load_registry, BUILTINS
    from classifier_extender.worker import serve as extension_worker
    package = joblib.load(router)
    order = package['model_order']
    registered = {item['name']:item for item in load_registry(dataset)['models']}
    extensions = package.get('extension_models', [])
    if order != [*BUILTINS, *(item['name'] for item in extensions)]:
        raise ValueError('Unsupported or inconsistent deployed classifier order')
    if any(registered.get(item['name']) != item for item in extensions):
        raise ValueError('Deployed router and classifier registry differ; rebuild the router')
    guard_packets = getattr(a, 'guard_packets', 200)
    guard_model = getattr(a, 'guard_model', 'ETBERT')
    if a.partition!='final_test':
        reference=a.reference_flow_timing.resolve() if a.reference_flow_timing else None
    elif (guard_packets, guard_model) != (200, 'ETBERT'):
        reference = None
    if a.reference_flow_timing and not reference.is_file():
        raise FileNotFoundError('Missing calibration reference: '+str(reference))
    instances=(2 if dataset in ['app-2023','cs-2025'] else 1) if a.etbert_instances=='auto' else int(a.etbert_instances)
    gpu_budget=a.gpu_active_slots if a.gpu_active_slots is not None else min(3,a.cnn_instances+instances)
    min_workers=a.min_feature_workers if a.min_feature_workers is not None else min(4,a.feature_workers)
    if a.resource_scheduler and not 2<=gpu_budget<=a.cnn_instances+instances:
        raise ValueError('GPU active slots must fit the prewarmed CNN and ETBERT pools')
    if (a.etbert_adaptive or a.resource_scheduler) and a.etbert_min_instances>instances:
        raise ValueError('Minimum active instances exceeds the prewarmed instance count')
    if a.resource_scheduler and gpu_budget<1+a.etbert_min_instances:
        raise ValueError('GPU active slots must cover one CNN worker and the minimum ETBERT workers')
    fixed_allocation = None
    if a.resource_fixed_allocation is not None:
        cnn_active, etbert_active = a.resource_fixed_allocation
        if (not 1 <= cnn_active <= a.cnn_instances or not a.etbert_min_instances <= etbert_active <= instances
                or cnn_active + etbert_active != gpu_budget):
            raise ValueError('Fixed allocation must fit both pools and use the configured GPU slot budget')
        fixed_allocation = {'CNN': cnn_active, 'ETBERT': etbert_active}
    etbert_gpus=[(a.etbert_gpu,a.replica_gpu)[i%2] for i in range(instances)]
    config=dict(dataset=dataset,manifest=str(manifest),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        router=str(router),router_sha256=hashlib.sha256(router.read_bytes()).hexdigest(),
        flows_per_second=a.flows_per_second,replay_seconds=a.replay_seconds,drain_timeout_s=a.drain_timeout_s,
        max_flows=a.max_flows,cnn_gpu=a.cnn_gpu,etbert_gpu=a.etbert_gpu,replica_gpu=a.replica_gpu,
        etbert_instances=instances,feature_workers=a.feature_workers,etbert_root=str(a.etbert_root.resolve()),
        model_order=order, extension_models=extensions, protocol='async_pcap_submission_v1' if file_mode else 'packet_paced_known_boundary_v1',
        precision='FP32',expert_batch_size=a.etbert_max_batch,
        timestamp_policy=a.timestamp_policy,stage_timing='active_interval_union_v1',
        require_full_test=a.require_full_test,router_batch_size=a.router_batch_size,
        router_batch_wait_ms=a.router_batch_wait_ms)
    if a.serialize_gpu_warmup:
        config['serialize_gpu_warmup']=True
    if a.partition!='final_test':
        config['partition']=a.partition
        config['reference_flow_timing_sha256']=hashlib.sha256(reference.read_bytes()).hexdigest() if reference else None
    if (guard_packets, guard_model) != (200, 'ETBERT'):
        config.update(guard_packets=guard_packets, guard_model=guard_model)
    if a.pcap_burst_size!=1:
        config['pcap_burst_size']=a.pcap_burst_size
    if a.packet_prefix_limit is not None or a.packet_collection_ms is not None:
        config.update(packet_prefix_limit=a.packet_prefix_limit,packet_collection_ms=a.packet_collection_ms)
    if a.etbert_max_batch>1 or a.etbert_dispatch!='round-robin':
        config.update(etbert_dispatch=a.etbert_dispatch,etbert_batch_wait_ms=a.etbert_batch_wait_ms)
    if instances>2:
        config['etbert_gpu_map']=etbert_gpus
    if a.cnn_instances!=1:
        config['cnn_instances']=a.cnn_instances
    if a.cnn_max_batch>1:
        config.update(cnn_max_batch=a.cnn_max_batch,cnn_batch_wait_ms=a.cnn_batch_wait_ms)
    if a.resource_scheduler:
        scheduler='latency_first_v1' if a.resource_latency_first else 'queue_and_service_v1'
        config.update(resource_scheduler=scheduler,gpu_active_slots=gpu_budget,
                      min_feature_workers=min_workers)
        if a.resource_poll_interval_ms is not None:
            config['resource_poll_interval_ms']=a.resource_poll_interval_ms
        if a.etbert_min_instances!=1:
            config['etbert_min_instances']=a.etbert_min_instances
        if a.resource_fixed_batch:
            config['resource_fixed_batch']=True
        if fixed_allocation is not None:
            config['resource_fixed_allocation']=fixed_allocation
    if a.etbert_prep_workers:
        config['etbert_prep_workers']=a.etbert_prep_workers
    if a.etbert_inline_prep:
        config['etbert_inline_prep']=True
    if a.etbert_adaptive:
        config.update(etbert_adaptive='queue_depth_v1',etbert_min_instances=a.etbert_min_instances)
    if a.isolate_results:
        config['isolate_results']=True
    if a.etbert_prefix_parse:
        from inference.etbert_config import sequence_length

        checkpoint=ROOT/'models'/dataset/'finetuned_model.bin'
        token_limit=max(1,sequence_length(checkpoint)-1)
        config['etbert_prefix_token_limit']=token_limit
    else:
        token_limit=None
    if output.exists() and any(output.iterdir()):
        if not a.resume:raise ValueError('Use a new RUN_TAG or --resume')
        saved=output/'run_config.json'
        if not saved.is_file() or json.loads(saved.read_text(encoding='utf-8'))!=config:
            raise ValueError('Resume configuration differs')
        if (output/'summary.json').is_file():
            old=json.loads((output/'summary.json').read_text(encoding='utf-8'))
            if old.get('Run_Status')=='COMPLETED':print('Reuse completed:',dataset,flush=True);return old
        preserved=output.with_name(dataset+'.incomplete_'+str(time.time_ns()))
        if output.resolve().parent!=preserved.resolve().parent:raise ValueError('Invalid preservation target')
        output.rename(preserved)
    output.mkdir(parents=True);(output/'logs').mkdir()
    (output/'run_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    index,labels=replay_index(manifest,a.partition)
    test_population=len(index)
    if a.max_flows:index=dict(list(index.items())[:a.max_flows])
    labels={fid:str(labels[fid]) for fid in index}
    trace={}
    if not file_mode:
        print(dataset,'prepare packet events; no inference/features cached',flush=True)
        trace=prepare(index,output/'events.sqlite',a.flows_per_second,a.timestamp_policy,
                      prefix_packets=a.packet_prefix_limit,collection_ms=a.packet_collection_ms)
        print(dataset,'scheduled last packet release:',trace['Scheduled_Last_Release_s'],'s',flush=True)
    (output/'trace_metadata.json').write_text(json.dumps(trace,indent=2),encoding='utf-8')
    context=mp.get_context('spawn')
    incoming=AdaptiveReadyQueue(context,a.feature_workers,min_workers) if a.resource_scheduler else context.Queue()
    results=context.Queue();ready=context.Queue()
    experts={name:[context.Queue()] for name in ('DT','RF','XGB')}
    for spec in extensions:
        experts[spec['name']] = [context.Queue()]
    cnn_queue=ExpertQueue(context,a.cnn_instances) if a.resource_scheduler else context.Queue()
    experts['CNN']=[cnn_queue]*a.cnn_instances
    gpu_slots=context.BoundedSemaphore(gpu_budget) if a.resource_scheduler else None
    prep_queue=None
    controller=None
    if a.etbert_dispatch=='shared-ready':
        if a.etbert_prep_workers:
            prep_queue=context.Queue()
        if a.resource_scheduler:
            shared_queue=ExpertQueue(context,instances,a.etbert_min_instances)
            controller=ResourceController(incoming,{'CNN':cnn_queue,'ETBERT':shared_queue},
                                          gpu_budget,a.etbert_max_batch,
                                          interval=(a.resource_poll_interval_ms / 1000
                                                    if a.resource_poll_interval_ms is not None
                                                    else 0.05 if a.resource_latency_first else 0.25),
                                          cnn_max_batch=a.cnn_max_batch,
                                          fixed_batch=a.resource_fixed_batch,
                                          latency_first=a.resource_latency_first,
                                          fixed_allocation=fixed_allocation,
                                          measure_poll_cpu=a.resource_poll_interval_ms is not None)
        elif a.etbert_adaptive:
            shared_queue=AdaptiveReadyQueue(context,instances,a.etbert_min_instances)
            controller=AdaptiveController(shared_queue,a.etbert_max_batch)
        else:
            shared_queue=context.Queue()
        experts['ETBERT']=[shared_queue]*instances
    else:
        experts['ETBERT']=[context.Queue() for _ in range(instances)]
    etbert_load=context.Array('i',instances) if a.etbert_dispatch=='least-pending' else None
    processes=[];all_queues=[incoming,results,ready]+list(dict.fromkeys(q for qs in experts.values() for q in qs))
    route_events=context.Queue() if a.isolate_results else None
    if route_events is not None:
        all_queues.append(route_events)
    if prep_queue is not None:
        all_queues.append(prep_queue)
    initialization_started=time.perf_counter()
    initialization_locks={gpu:context.Lock() for gpu in {a.cnn_gpu,*etbert_gpus}} if a.serialize_gpu_warmup else {}
    try:
        for name,queues in experts.items():
            for i,q in enumerate(queues):
                if name not in BUILTINS:
                    spec = next(item for item in extensions if item['name'] == name)
                    process = context.Process(target=extension_worker, args=(spec,dataset,q,results,ready), name=name+'_0')
                    process.start();processes.append(process)
                    continue
                gpu=etbert_gpus[i] if name=='ETBERT' else a.cnn_gpu
                process=context.Process(target=expert_worker,args=(name,i,dataset,gpu,str(a.etbert_root.resolve()),
                    q,results,ready,str(output/'logs'/(name+'_'+str(i)+'.log')),
                    a.etbert_max_batch if name=='ETBERT' else a.cnn_max_batch if name=='CNN' else 1,
                    a.cnn_batch_wait_ms if name=='CNN' else a.etbert_batch_wait_ms,
                    etbert_load if name=='ETBERT' else None,
                    a.etbert_prefix_parse,a.etbert_adaptive and name=='ETBERT',
                    a.resource_scheduler and name in ('CNN','ETBERT'),
                    gpu_slots if name in ('CNN','ETBERT') else None),
                    kwargs={'initialization_lock':initialization_locks[gpu]}
                    if name in ('CNN','ETBERT') and gpu in initialization_locks else {},
                    name=name+'_'+str(i))
                process.start();processes.append(process)
        for i in range(a.etbert_prep_workers):
            name='etbert_prep_'+str(i)
            process=context.Process(target=etbert_prep_worker,
                args=(prep_queue,shared_queue,results,ready,name,token_limit),name=name)
            process.start();processes.append(process)
        for i in range(a.feature_workers):
            process=context.Process(target=route_worker,args=(str(router),incoming,experts,results,ready,
                str(output/'logs'/('router_'+str(i)+'.log')),a.router_batch_size,a.router_batch_wait_ms,
                etbert_load,prep_queue,route_events,a.etbert_inline_prep,token_limit,
                i if a.resource_scheduler else None),
                kwargs=dict(guard_packets=guard_packets,guard_model=guard_model),name='router_'+str(i))
            process.start();processes.append(process)
        services=[];deadline=time.perf_counter()+a.initialization_timeout_s
        while len(services)<len(processes):
            if time.perf_counter()>deadline:raise TimeoutError('Service initialization timed out; inspect logs/')
            try:message=ready.get(timeout=.5)
            except queue.Empty:
                dead=[p.name for p in processes if p.exitcode is not None]
                if dead:raise RuntimeError('Service exited during initialization: '+str(dead))
                continue
            if message['type']!='ready':raise RuntimeError(str(message))
            services.append(message)
        initialization=time.perf_counter()-initialization_started
        (output/'initialization.json').write_text(json.dumps(dict(services=services,Initialization_s=initialization),indent=2),encoding='utf-8')
        if file_mode and a.pcap_burst_size==0:
            print(dataset,'submit all PCAPs without pacing; ETBERT instances=',instances,flush=True)
        else:
            print(dataset,'submit PCAPs at' if file_mode else 'replay packets at',
                  a.flows_per_second,'new flows/s; ETBERT instances=',instances,flush=True)
        def health():
            dead=[p.name for p in processes if p.exitcode is not None]
            if dead:raise RuntimeError('Worker exited: '+str(dead))
        with controller if controller is not None else nullcontext():
            rows,timing=replay(output/'events.sqlite',output,incoming,results,a.replay_seconds,
                               a.drain_timeout_s,health,pcaps=index if file_mode else None,
                               rate=a.flows_per_second,route_events=route_events,
                               pcap_burst_size=a.pcap_burst_size)
        if a.resource_scheduler:
            timing['Controller_Start_Clock_s'] = controller.started
        for row in rows:
            row['label']=labels[row['flow_id']]
            row.pop('statistics',None);row.pop('type',None)
            if file_mode and 'TTD_s' in row:
                row['TTD_ms']=row['TTD_s']*1000
        measured=summary(rows,labels);arrived=[r for r in rows if r['Status']!='NOT_ARRIVED']
        complete=[r for r in rows if r['Status']=='COMPLETED']
        start=min((r['first_arrival_s'] for r in arrived),default=timing['Request_Start_Clock_s'])
        span=max(r['label_returned_s'] for r in complete)-start if complete and len(complete)==len(rows) else None
        last_ready=max((r['collection_ready_s']-start for r in arrived if 'collection_ready_s' in r),default=None)
        measured.update(Makespan_s=span,Throughput_flows_per_s=len(complete)/span if span else None,
                        Last_Input_Ready_Offset_s=last_ready,
                        Post_Last_Input_Ready_s=span-last_ready if span is not None and last_ready is not None else None)
        for row in rows:
            for stage in ['first_arrival','collection_ready','router_started','features_ready','router_finished',
                          'expert_started','model_input_ready','model_label_ready','label_returned']:
                if stage+'_s' in row:row[stage+'_offset_s']=row[stage+'_s']-start
            for name,left,right in [
                ('Collection_Wait_s','first_arrival_s','collection_ready_s'),
                ('Router_Queue_Wait_s','collection_ready_s','router_started_s'),
                ('Feature_Compute_s','router_started_s','features_ready_s'),
                ('Router_Decision_s','features_ready_s','router_finished_s'),
                ('Expert_Queue_Wait_s','router_finished_s','expert_started_s'),
                ('Expert_Input_Preparation_s','expert_started_s','model_input_ready_s'),
                ('ETBERT_Preparation_Queue_s','router_finished_s','expert_prep_started_s'),
                ('ETBERT_Prep_Submit_To_Start_s','expert_prep_submitted_s','expert_prep_started_s'),
                ('ETBERT_PCAP_Parse_s','expert_prep_started_s','expert_enqueued_s'),
                ('Result_Delivery_s','model_label_ready_s','label_returned_s'),
                ('Result_Assemble_s','model_label_ready_s','result_published_s'),
                ('Result_Transport_s','result_published_s','label_returned_s')]:
                if left in row and right in row:row[name]=row[right]-row[left]
            if 'expert_prep_started_s' in row:
                row['ETBERT_Ready_Queue_s']=row['expert_started_s']-row['expert_enqueued_s']
                row['Expert_Queue_Wait_s']=row['ETBERT_Preparation_Queue_s']+row['ETBERT_Ready_Queue_s']
                row['Expert_Input_Preparation_s']+=row['ETBERT_PCAP_Parse_s']
        write_csv(output/'flow_timing.csv',rows)
        mismatches=[]
        reference_available=reference is not None and reference.is_file()
        if reference_available:
            with reference.open(encoding='utf-8-sig',newline='') as f:
                ref={r['flow_id']:r for r in csv.DictReader(f) if r.get('Status','COMPLETED')=='COMPLETED'}
            for row in complete:
                old=ref.get(row['flow_id'])
                if old is None or str(old['pred'])!=row['pred'] or old.get('model',old.get('selected_model'))!=row['selected_model']:
                    mismatches.append(dict(flow_id=row['flow_id'],pred=row['pred'],model=row['selected_model'],reference=old))
        report=dict(Dataset=dataset,Method='MLP_async_pcap' if file_mode else 'MLP_packet_paced_replay',**measured,**timing,
            Partition=a.partition,Offered_Flows_Per_s=a.flows_per_second if a.pcap_burst_size else None,
            Long_Flow_Packet_Threshold=guard_packets,Long_Flow_Forced_Model=guard_model,
            Long_Flow_Flows=sum(row.get('longflow_guard') is True for row in complete),
            Router_Package_SHA256=config['router_sha256'],
            PCAP_Submission_Burst_Size=a.pcap_burst_size if file_mode else None,
            Scheduled_First_Arrival_Span_s=max((r['scheduled_first_offset_s'] for r in rows),default=0.),
            Scheduled_Last_Release_s=trace.get('Scheduled_Last_Release_s'),
            Scheduled_Collection_Within_16ms_Rate=trace.get('Scheduled_Collection_Within_16ms_Rate'),
            Prefix_Valid_IPv4_Packets=a.packet_prefix_limit,Collection_Deadline_ms=a.packet_collection_ms,
            Timestamp_Policy=None if file_mode else a.timestamp_policy,
            Timestamp_Regression_Packets=trace.get('Timestamp_Regression_Packets'),
            Schedule_Adjusted_Packets=trace.get('Schedule_Adjusted_Packets'),
            Max_Schedule_Adjustment_s=trace.get('Max_Schedule_Adjustment_s'),
            CNN_Instances=a.cnn_instances,ETBERT_Instances=instances,CNN_Batch_Size=a.cnn_max_batch,ETBERT_Batch_Size=a.etbert_max_batch,
            CNN_Batch_Wait_ms=a.cnn_batch_wait_ms,
            Resource_Scheduler=a.resource_scheduler,GPU_Active_Slots=gpu_budget if a.resource_scheduler else None,
            Resource_Fixed_Batch=a.resource_fixed_batch,
            Resource_Latency_First=a.resource_latency_first,
            Resource_Poll_Interval_ms=controller.interval * 1000 if a.resource_scheduler else None,
            ETBERT_Min_Active_Instances=a.etbert_min_instances if a.resource_scheduler or a.etbert_adaptive else instances,
            Min_Feature_Workers=min_workers if a.resource_scheduler else None,
            ETBERT_GPU_Map=etbert_gpus,
            ETBERT_Dispatch=a.etbert_dispatch,ETBERT_Batch_Wait_ms=a.etbert_batch_wait_ms,
            ETBERT_Preparation_Workers=a.etbert_prep_workers,
            ETBERT_Inline_Preparation=a.etbert_inline_prep,
            ETBERT_Adaptive=a.etbert_adaptive,
            ETBERT_Prefix_Token_Limit=token_limit,
            Result_Queue_Isolated=a.isolate_results,
            Initialization_s=initialization,Feature_Workers=a.feature_workers,Precision='FP32',
            Serialized_GPU_Warmup=a.serialize_gpu_warmup,
            Router_Batch_Size=a.router_batch_size,Router_Batch_Wait_ms=a.router_batch_wait_ms,
            Run_Status='REFERENCE_MISMATCH' if mismatches else 'COMPLETED',
            Reference_Compared=reference_available,Reference_Mismatches_On_Completed=len(mismatches),
            Reference_Parity_On_Completed=(not mismatches) if reference_available else None,
            Replay_Lag_Threshold_Exceeded=timing['Max_Replay_Lag_s']*1000>a.max_replay_lag_ms,
            Replay_First_Packet_TTD_Measured=not file_mode,
            Online_First_Packet_TTD_Measured=False,
            Timing_Note=('PCAP submission to prediction receipt; includes queues, file reads, routing and expert inference.'
                         if file_mode else 'Per-flow arrival/returned-label clocks in a packet-paced file-backed replay. Known PCAP boundaries; not NIC reception. Initialization excluded; scheduling, capture writes, queues, features, routing, inference and IPC included.'))
        report.update(stage_metrics(rows))
        if span is not None and not a.etbert_adaptive:
            initial = {'Router':min_workers,'CNN':1,'ETBERT':a.etbert_min_instances} if a.resource_scheduler else {
                'Router':a.feature_workers,'CNN':a.cnn_instances,'ETBERT':instances}
            if fixed_allocation is not None:
                initial.update(fixed_allocation)
            for name, count in initial.items():
                if a.resource_scheduler:
                    offset=start-controller.started
                    seconds=active_worker_seconds(controller.samples,name,offset,offset+span,count)
                else:
                    seconds=count*span
                report[name+'_Allocated_Worker_Seconds']=seconds
        report.update(Test_Manifest_Flows=test_population,Require_Full_Test=a.require_full_test,
            Full_Test_Completed=(len(complete)==test_population and len(rows)==test_population),
            Stage_Timing_Convention='active_interval_union_v1; no idle arrival gaps, parallel overlap counted once within each stage; do not sum stages into Makespan',
            Stage_Time_Population='only intervals with both measured start and finish; partial unfinished work not imputed')
        if a.require_full_test and not report['Full_Test_Completed'] and report['Run_Status']=='COMPLETED':
            report['Run_Status']='INCOMPLETE_TEST'
        if file_mode and len(complete)!=len(rows) and report['Run_Status']=='COMPLETED':
            report['Run_Status']='INCOMPLETE_TEST'
        report['Feature_Service_Sum_s']=sum(r.get('features_ready_s',0)-r.get('router_started_s',0)
            for r in rows if 'features_ready_s' in r and 'router_started_s' in r)
        report['Router_Service_Sum_s']=sum(r['router_finished_s']-r['features_ready_s']
            for r in rows if 'router_finished_s' in r and 'features_ready_s' in r)
        if hashlib.sha256(router.read_bytes()).hexdigest()!=config['router_sha256']:
            report['Run_Status']='ROUTER_CHANGED'
        if mismatches:(output/'reference_mismatches.json').write_text(json.dumps(mismatches,indent=2),encoding='utf-8')
        (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        write_csv(output/'summary.csv',[report],public=True)
        return report
    finally:
        if controller is not None:
            shared_queue.active.value=instances
        if a.resource_scheduler:
            incoming.active.value=a.feature_workers
            cnn_queue.active.value=a.cnn_instances
        for _ in range(a.feature_workers):incoming.put(None)
        if prep_queue is not None:
            for _ in range(a.etbert_prep_workers):prep_queue.put(None)
        for queues in experts.values():
            for q in queues:q.put(None)
        for process in processes:
            process.join(timeout=2)
            if process.is_alive():process.terminate();process.join(timeout=5)
        for q in all_queues:
            q.cancel_join_thread();q.close()
        if controller is not None and controller.samples:
            timeline='resource_scheduler_timeline.csv' if a.resource_scheduler else 'etbert_adaptive_timeline.csv'
            write_csv(output/timeline,controller.samples)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-mode',choices=['packets','pcap'],default='packets')
    p.add_argument('--dataset',choices=DATASETS+['all'],default='Android')
    p.add_argument('--source-batch',type=Path,default=ROOT/'mlp_main/frozen/main_six_01')
    p.add_argument('--manifest',type=Path)
    p.add_argument('--partition',choices=['final_test','router_val','capacity_probe'],default='final_test')
    p.add_argument('--guard-packets',type=int,default=200)
    p.add_argument('--guard-model',choices=['ETBERT','CNN'],default='ETBERT')
    p.add_argument('--reference-flow-timing',type=Path,help='Calibration reference from a completed router_val run')
    p.add_argument('--output-root',type=Path,default=ROOT/'flomix_runtime/runs')
    p.add_argument('--run-tag',default='replay_six_01')
    p.add_argument('--flows-per-second',type=float,default=100.)
    p.add_argument('--pcap-burst-size',type=int,default=1,
                   help='PCAPs due together per paced group; 0 submits all PCAPs without pacing')
    p.add_argument('--replay-seconds',type=float,default=60.,help='Packet observation window; 0 replays entire trace and may take hours')
    p.add_argument('--packet-prefix-limit',type=int,help='Experimental release after this many valid IPv4 packets')
    p.add_argument('--packet-collection-ms',type=float,help='Experimental per-flow collection deadline from the scheduled first packet')
    p.add_argument('--drain-timeout-s',type=float,default=120.)
    p.add_argument('--initialization-timeout-s',type=float,default=600.)
    p.add_argument('--serialize-gpu-warmup',action='store_true',
                   help='Initialize one CNN or ET-BERT worker at a time on each GPU')
    p.add_argument('--max-flows',type=int,default=0,help='0 means all test flows; otherwise explicit manifest-order subset')
    p.add_argument('--feature-workers',type=int,default=1)
    p.add_argument('--router-batch-size',type=int,default=1)
    p.add_argument('--router-batch-wait-ms',type=float,default=0.)
    p.add_argument('--etbert-instances',choices=['auto','1','2','3','4'],default='auto')
    p.add_argument('--cnn-instances',type=int,choices=[1,2],default=1)
    p.add_argument('--cnn-max-batch',type=int,choices=ETBERT_BATCH_SIZES,default=1)
    p.add_argument('--cnn-batch-wait-ms',type=float,default=0.)
    p.add_argument('--resource-scheduler',action='store_true',
                   help='Allocate router workers, CNN/ETBERT GPU slots and ETBERT batch limits by load')
    p.add_argument('--resource-fixed-batch',action='store_true',
                   help='Keep configured batch caps while scheduling active workers')
    p.add_argument('--resource-fixed-allocation', nargs=2, type=int, metavar=('CNN', 'ETBERT'),
                   help='Fix active instance counts while using the instrumented resource execution path')
    p.add_argument('--resource-latency-first',action='store_true',
                   help='Scale GPU workers on short queues and batch only already queued flows')
    p.add_argument('--resource-poll-interval-ms',type=float,
                   help='Override the latency-first poll interval and measure scheduler thread CPU time')
    p.add_argument('--min-feature-workers',type=int)
    p.add_argument('--gpu-active-slots',type=int)
    p.add_argument('--etbert-max-batch',type=int,choices=ETBERT_BATCH_SIZES,default=1)
    p.add_argument('--etbert-batch-wait-ms',type=float,default=0.)
    p.add_argument('--etbert-dispatch',choices=['round-robin','least-pending','shared-ready'],default='round-robin')
    p.add_argument('--etbert-prep-workers',type=int,default=0)
    p.add_argument('--etbert-inline-prep',action='store_true',
                   help='Parse ETBERT PCAPs in router processes before shared GPU dispatch')
    p.add_argument('--etbert-adaptive',action='store_true',
                   help='Adjust batch cap and active prewarmed workers from shared queue depth')
    p.add_argument('--etbert-min-instances',type=int,default=1)
    p.add_argument('--etbert-prefix-parse',action='store_true',
                   help='Stop parsing when the audited ETBERT input prefix is complete')
    p.add_argument('--cnn-gpu',type=int,default=0)
    p.add_argument('--etbert-gpu',type=int,default=1)
    p.add_argument('--replica-gpu',type=int,default=0)
    p.add_argument('--etbert-root',type=Path,default=ROOT.parent/'ET-BERT')
    p.add_argument('--max-replay-lag-ms',type=float,default=10.)
    p.add_argument('--timestamp-policy',choices=['envelope','reject'],default='envelope')
    p.add_argument('--require-full-test',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--isolate-results',action='store_true',
                   help='Receive routing notifications separately from expert predictions')
    a=p.parse_args()
    try:
        inspect.signature(route_worker).bind_partial(guard_packets=a.guard_packets, guard_model=a.guard_model)
    except TypeError:
        p.error('Incompatible flomix_runtime/workers.py. Sync workers.py with this version of run.py.')
    if a.serialize_gpu_warmup and 'initialization_lock' not in inspect.signature(expert_worker).parameters:
        p.error('--serialize-gpu-warmup requires the matching flomix_runtime/workers.py')
    if a.resource_poll_interval_ms is not None and (
            not a.resource_latency_first or not 0 < a.resource_poll_interval_ms < float('inf')):
        p.error('--resource-poll-interval-ms requires --resource-latency-first and a finite positive interval')
    if a.resource_latency_first:
        if not a.resource_scheduler or a.cnn_batch_wait_ms or a.etbert_batch_wait_ms:
            p.error('--resource-latency-first requires --resource-scheduler and zero expert batch waits')
        a.resource_fixed_batch=True
    if a.resource_fixed_batch and not a.resource_scheduler:
        p.error('--resource-fixed-batch requires --resource-scheduler')
    if a.resource_fixed_allocation is not None and (
            not a.resource_scheduler or not a.resource_fixed_batch or a.resource_latency_first):
        p.error('--resource-fixed-allocation requires --resource-scheduler --resource-fixed-batch')
    if not 0<=a.cnn_batch_wait_ms<float('inf') or (a.cnn_max_batch==1 and a.cnn_batch_wait_ms):
        p.error('CNN batch waiting requires a finite nonnegative delay and batch > 1 for a positive delay')
    if a.packet_prefix_limit is not None and not 1<=a.packet_prefix_limit<=200:
        p.error('--packet-prefix-limit must be between 1 and 200')
    if a.packet_collection_ms is not None and not 0<a.packet_collection_ms<float('inf'):
        p.error('--packet-collection-ms must be finite and positive')
    if a.input_mode!='packets' and (a.packet_prefix_limit is not None or a.packet_collection_ms is not None):
        p.error('Early packet release requires --input-mode packets')
    if a.pcap_burst_size<0 or (a.input_mode!='pcap' and a.pcap_burst_size!=1):
        p.error('--pcap-burst-size requires PCAP mode and a nonnegative size')
    if a.guard_packets < 1 or (a.input_mode != 'pcap' and (a.guard_packets, a.guard_model) != (200, 'ETBERT')):
        p.error('A custom long-flow guard requires PCAP input and a positive cutoff')
    if a.resource_scheduler and (a.etbert_dispatch!='shared-ready' or a.etbert_adaptive):
        p.error('--resource-scheduler requires shared-ready and cannot be combined with --etbert-adaptive')
    if a.min_feature_workers is not None and not 1<=a.min_feature_workers<=a.feature_workers:
        p.error('--min-feature-workers must be between 1 and --feature-workers')
    if a.reference_flow_timing and (a.partition!='router_val' or a.dataset=='all'):
        p.error('--reference-flow-timing requires one dataset and --partition router_val')
    if a.etbert_min_instances<1:
        p.error('--etbert-min-instances must be positive')
    if a.etbert_adaptive and a.etbert_dispatch!='shared-ready':
        p.error('--etbert-adaptive requires --etbert-dispatch shared-ready')
    if a.etbert_prefix_parse and a.etbert_dispatch!='shared-ready':
        p.error('--etbert-prefix-parse requires --etbert-dispatch shared-ready')
    if a.etbert_prep_workers<0 or (a.etbert_inline_prep and a.etbert_prep_workers):
        p.error('Choose inline preparation or a positive number of preparation workers')
    has_preparation=a.etbert_inline_prep or a.etbert_prep_workers>0
    if has_preparation!=(a.etbert_dispatch=='shared-ready'):
        p.error('shared-ready requires inline preparation or dedicated preparation workers')
    if not 0<=a.etbert_batch_wait_ms<float('inf'):p.error('Invalid ETBERT batch wait')
    if a.etbert_max_batch==1 and a.etbert_batch_wait_ms:p.error('Batch waiting requires --etbert-max-batch > 1')
    if a.input_mode=='pcap':a.replay_seconds=0
    if a.router_batch_size<1 or a.router_batch_wait_ms<0:p.error('Invalid router batch settings')
    if min(a.flows_per_second,a.feature_workers,a.drain_timeout_s,a.initialization_timeout_s)<=0 or a.max_flows<0 or a.replay_seconds<0:
        p.error('Invalid count/rate/window')
    if a.dataset=='all' and a.manifest:p.error('--manifest requires one dataset')
    if a.require_full_test and (a.max_flows!=0 or a.replay_seconds!=0):
        p.error('Full-test evaluation requires --max-flows 0 and --replay-seconds 0')
    if not a.run_tag or Path(a.run_tag).name!=a.run_tag or a.run_tag in ['.','..']:p.error('run-tag must be a simple directory name')
    datasets=DATASETS if a.dataset=='all' else [a.dataset]
    output=a.output_root.resolve()/a.run_tag
    if not a.resume:
        for dataset in datasets:
            destination=output/dataset
            if destination.is_dir() and any(destination.iterdir()):
                p.error('Use a new RUN_TAG or --resume: '+str(destination))
    output.mkdir(parents=True,exist_ok=True);rows=[]
    for d in datasets:
        try:row=run_one(a,d)
        except Exception as exc:
            row=dict(Dataset=d,Run_Status='FAILED',Error=str(exc));print(d,'FAILED:',exc,flush=True)
        rows.append(row);write_csv(output/'six_dataset_ttd_results.csv',rows,public=True)
        (output/'six_dataset_ttd_details.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        ttd_key='Mean_TTD_s' if a.input_mode=='pcap' else 'Mean_TTD_ms'
        metrics=['Coverage','Accuracy','Macro_F1','Makespan_s','Throughput_flows_per_s',ttd_key]
        fields=[]
        for key in metrics:
            value=row.get(key)
            fields.append(f'{key}={value:.6f}' if value is not None else f'{key}=N/A')
        print(d,row.get('Run_Status'),*fields,flush=True)
    print('Saved:',output/'six_dataset_ttd_results.csv',flush=True)
    if any(r['Run_Status']!='COMPLETED' for r in rows):raise SystemExit(1)

if __name__=='__main__':main()
