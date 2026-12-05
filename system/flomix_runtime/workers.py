import contextlib
import json
import os
import queue
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
ETBERT_BATCH_SIZES=(1,2,4,8,16,32,64,128)

def take_batch(incoming,size,wait_ms,queued_at=None,first_timeout=None):
    first=incoming.get() if first_timeout is None else incoming.get(timeout=first_timeout)
    if first is None:return [],True
    batch=[first];deadline=(first[queued_at] if queued_at else time.perf_counter())+wait_ms/1000
    while len(batch)<size:
        try:
            if wait_ms<=0 or (queued_at and deadline<=time.perf_counter()):item=incoming.get_nowait()
            else:
                remaining=deadline-time.perf_counter()
                if remaining<=0:break
                item=incoming.get(timeout=remaining)
        except queue.Empty:break
        if item is None:return batch,True
        batch.append(item)
    return batch,False

def route_worker(package_path,incoming,experts,results,ready,log,batch_size=1,batch_wait_ms=0.,
                 etbert_load=None,etbert_prep_queue=None,route_events=None,
                 inline_prep=False,token_limit=None,resource_index=None,
                 guard_packets=200,guard_model='ETBERT'):
    events=results if route_events is None else route_events
    os.environ['CUDA_VISIBLE_DEVICES']=''
    with Path(log).open('w',encoding='utf-8') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
        try:
            import joblib
            import numpy as np
            import pandas as pd
            import torch
            from mlp_main.router.core import CorrectnessMLP,transform
            from mlp_main.router.reliability import calibrate_logits,cheapest_reliable
            from mlp_main.router.statistics import extract_prefix_statistics,feature_names
            if inline_prep:
                from adapter.etbert_adapter import extract_etbert_features
            package=joblib.load(package_path)
            if (package.get('router_type')!='shared_correctness_mlp' or
                    package.get('budget_policy') is not None or package.get('quality_guard') is not None):
                raise ValueError('Requires shared correctness MLP with no budget/context policy')
            packets=int(package['prefix_packets'])
            if package['features']!=feature_names(packets):raise ValueError('Unsupported router feature schema')
            torch.set_num_threads(1)
            model=CorrectnessMLP(len(package['features']),package['hidden'],len(package['model_order']),package['dropout'])
            model.load_state_dict(package['correctness_state_dict']);model.eval()
            with torch.no_grad():model(torch.zeros((batch_size,len(package['features'])),dtype=torch.float32))
            order=package['model_order'];count=0
            if set(order) != set(experts) or guard_model not in experts:
                raise ValueError('Router output heads and deployed expert queues differ')
            ready.put(dict(type='ready',worker='router',pid=os.getpid()))
        except BaseException:
            ready.put(dict(type='fatal',worker='router',error=traceback.format_exc()));return
        while True:
            if resource_index is not None and resource_index>=incoming.active.value:
                time.sleep(.02)
                continue
            try:
                batch,stopping=take_batch(incoming,batch_size,batch_wait_ms,
                                          first_timeout=.02 if resource_index is not None else None)
            except queue.Empty:
                continue
            if not batch:return
            pending=[]
            def dispatch(task,feature,selected,guarded):
                nonlocal count
                task.update(selected_model=selected,longflow_guard=guarded,router_finished_s=time.perf_counter())
                if selected=='ETBERT' and inline_prep:
                    task['expert_prep_mode']='inline'
                    task['expert_prep_submitted_s']=time.perf_counter()
                    prepare_etbert_task(task,extract_etbert_features,token_limit)
                    experts['ETBERT'][0].put(task)
                    return
                if selected=='ETBERT' and etbert_prep_queue is not None:
                    task['expert_prep_submitted_s']=time.perf_counter()
                    etbert_prep_queue.put(task)
                    events.put(dict(task,type='routed'))
                    return
                task['statistics']=feature
                queues=experts[selected]
                destination=count%len(queues) if selected=='ETBERT' else 0
                if selected=='ETBERT':count+=1
                if selected=='ETBERT' and etbert_load is not None:
                    with etbert_load.get_lock():
                        destination=min(range(len(queues)),key=lambda i:etbert_load[i])
                        etbert_load[destination]+=1
                task['expert_instance']=destination
                task['expert_enqueued_s']=time.perf_counter()
                events.put(dict(task,type='routed',statistics=None))
                queues[destination].put(task)
            for task in batch:
                try:
                    task=dict(task,router_started_s=time.perf_counter())
                    feature=extract_prefix_statistics(task['pcap_path'],stop_at_valid_packets=guard_packets,prefix_packets=packets)
                    if feature is None:raise ValueError('No observed IPv4 features')
                    task['features_ready_s']=time.perf_counter()
                    guarded=bool(feature.pop('_long_flow',False))
                    if task['release_reason']!='PCAP_SUBMITTED' and guarded!=(task['release_reason']=='guard_200'):
                        raise ValueError('Capture/guard disagreement')
                    if guarded:dispatch(task,None,guard_model,True)
                    else:pending.append((task,feature))
                except BaseException:results.put(dict(type='error',flow_id=task['flow_id'],error=traceback.format_exc()))
            if pending:
                try:
                    score_start=time.perf_counter()
                    values=transform(pd.DataFrame([feature for _,feature in pending]),package)
                    with torch.no_grad():logits=model(torch.from_numpy(values)).numpy()
                    probability=calibrate_logits(logits,package['correctness_calibrators'])
                    selected=cheapest_reliable(probability,order,package['routing_costs'],package['reliability_threshold'])[0]
                    score_end=time.perf_counter()
                    for (task,feature),name in zip(pending,selected):
                        task.update(router_score_started_s=score_start,router_score_finished_s=score_end,
                            Router_Batch_Assembly_Wait_s=score_start-task['features_ready_s'],
                            Router_Batch_Actual_Size=len(pending))
                        try:
                            dispatch(task,feature,str(name),False)
                        except Exception:
                            results.put(dict(type='error',flow_id=task['flow_id'],error=traceback.format_exc()))
                except BaseException:
                    error=traceback.format_exc()
                    for task,_ in pending:results.put(dict(type='error',flow_id=task['flow_id'],error=error))
            if stopping:return

def etbert_input(text,state):
    args=state['args']
    ids=args.tokenizer.convert_tokens_to_ids([state['namespace']['CLS_TOKEN']]+args.tokenizer.tokenize(text))
    ids=ids[:args.seq_length];segments=[1]*len(ids)
    return ids+[0]*(args.seq_length-len(ids)),segments+[0]*(args.seq_length-len(segments))


def prepare_etbert_task(task, extract_features, token_limit):
    task['expert_prep_started_s']=time.perf_counter()
    task['expert_prep_pid']=os.getpid()
    text=extract_features(task['pcap_path'], token_limit=token_limit)
    if text is None:
        raise ValueError('ETBERT capture is empty')
    task['etbert_text']=text
    task['expert_enqueued_s']=time.perf_counter()


def etbert_prep_worker(incoming, gpu_queue, results, ready, worker, token_limit=None):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    try:
        from adapter.etbert_adapter import extract_etbert_features
    except Exception:
        ready.put(dict(type='fatal',worker=worker,error=traceback.format_exc()))
        return
    ready.put(dict(type='ready',worker=worker,pid=os.getpid()))
    while True:
        task=incoming.get()
        if task is None:
            return
        try:
            prepare_etbert_task(task,extract_etbert_features,token_limit)
            gpu_queue.put(task)
        except Exception:
            results.put(dict(type='error',flow_id=task['flow_id'],error=traceback.format_exc()))

def warm_etbert_batches(state,max_batch):
    torch=state['torch']
    for size in ETBERT_BATCH_SIZES[1:]:
        if size>max_batch:break
        src=torch.zeros((size,state['args'].seq_length),dtype=torch.long,device=state['device'])
        with torch.no_grad():
            state['model'].compiled(src,None,torch.zeros_like(src))
    torch.cuda.synchronize(state['device'])


def gpu_batch_loop(name,state,inverse,instance,incoming,results,max_batch,wait_ms,load,adaptive=False,gpu_slots=None):
    if name=='ETBERT':
        from adapter.etbert_adapter import extract_etbert_features
    else:
        import numpy as np
        from adapter.cnn_adapter import extract_cnn_features
    torch=state['torch']
    while True:
        if adaptive and instance>=incoming.active.value:
            time.sleep(.02)
            continue
        batch_limit=incoming.batch_limit.value if adaptive else max_batch
        try:
            tasks,stopping=take_batch(incoming,batch_limit,wait_ms,'expert_enqueued_s',
                                      first_timeout=.02 if adaptive else None)
        except queue.Empty:
            continue
        if tasks and gpu_slots is not None:
            gpu_slots.acquire()
        batch_started=time.perf_counter()
        valid=[];inputs=[];segments=[]
        succeeded=False
        try:
            for task in tasks:
                try:
                    if name=='ETBERT':
                        text=task.pop('etbert_text') if 'etbert_text' in task else extract_etbert_features(task['pcap_path'])
                        if text is None:raise ValueError('ETBERT capture is empty')
                        feature,seg=etbert_input(text,state)
                        segments.append(seg)
                    else:
                        feature=extract_cnn_features(task['pcap_path'])
                        if feature is None:raise ValueError('CNN capture is empty')
                except Exception:
                    results.put(dict(type='error',flow_id=task['flow_id'],error=traceback.format_exc()))
                    continue
                valid.append(task);inputs.append(feature)
            if valid:
                size=len(valid)
                if name=='ETBERT':
                    size=1 << (len(valid)-1).bit_length()
                    src=torch.tensor(inputs+[inputs[-1]]*(size-len(valid)),device=state['device'])
                    seg=torch.tensor(segments+[segments[-1]]*(size-len(valid)),device=state['device'])
                else:
                    src=torch.as_tensor(np.asarray(inputs),dtype=torch.float32).to(state['device'])
                torch.cuda.synchronize(state['device'])
                begin=time.perf_counter()
                with torch.no_grad():
                    if name=='ETBERT':
                        model=state['model'] if size==1 else state['model'].compiled
                        _,logits=model(src,None,seg)
                    else:
                        logits=torch.softmax(state['model'](src),dim=1)
                    labels=[str(inverse[i]) for i in logits.argmax(dim=1)[:len(valid)].cpu().tolist()]
                ended=time.perf_counter()
                predictions=[]
                for task,label in zip(valid,labels):
                    task.pop('statistics',None)
                    predictions.append(dict(task,type='prediction',pred=label,expert_started_s=batch_started,
                        model_input_ready_s=begin,model_label_ready_s=ended,expert_instance=instance,
                        **{f'{name}_Actual_Batch_Size':len(valid),f'{name}_Forward_Batch_Size':size,
                           f'{name}_Dispatch_Batch_Limit':batch_limit,
                           f'{name}_Enqueue_To_Batch_Start_s':batch_started-task['expert_enqueued_s']},
                        Model_Inference_Latency_ms=(ended-begin)*1000))
                results.put(dict(type='prediction_batch',predictions=predictions,
                                 result_published_s=time.perf_counter()))
                succeeded=len(valid)==len(tasks)
        except Exception:
            error=traceback.format_exc()
            for task in valid:results.put(dict(type='error',flow_id=task['flow_id'],error=error))
        finally:
            if tasks and gpu_slots is not None:
                incoming.finish(len(tasks),time.perf_counter()-batch_started,succeeded)
                gpu_slots.release()
            if load is not None:
                with load.get_lock():load[instance]-=len(tasks)
        if stopping:return


def expert_worker(name,instance,dataset,gpu,etroot,incoming,results,ready,log,
                  max_batch=1,batch_wait_ms=0.,etbert_load=None,prefix_parse=False,adaptive=False,
                  resource_managed=False,gpu_slots=None,initialization_lock=None):
    if name in ['CNN','ETBERT']:os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
    else:os.environ['CUDA_VISIBLE_DEVICES']=''
    worker=name+'_'+str(instance)
    with Path(log).open('w',encoding='utf-8') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
        try:
            import numpy as np
            import pandas as pd
            models=ROOT/'models'/dataset
            with initialization_lock if initialization_lock is not None else contextlib.nullcontext():
                if name in ['DT','RF','XGB']:
                    import joblib
                    tree=joblib.load(models/{'DT':'dt.pkl','RF':'rf_best.pkl','XGB':'xgb_best.pkl'}[name])
                elif name=='CNN':
                    from mlp_main.resident.cnn_worker import initialize
                    state=initialize(SimpleNamespace(model_dir=models,dataset=dataset,warmup=20))
                    if max_batch>1:
                        import torch
                        with torch.no_grad():
                            state['model'](torch.zeros((max_batch,20,128),dtype=torch.float32,device=state['device']))
                        torch.cuda.synchronize(state['device'])
                else:
                    from inference.etbert_config import sequence_length
                    from mlp_main.resident.worker import initialize
                    labels=ROOT/'outputs/training_datasets'/dataset/'etbert/label_mapping.json'
                    mapping=json.loads(labels.read_text(encoding='utf-8'));inverse={v:k for k,v in mapping.items()}
                    os.environ['MLP_ETBERT_INFERENCE_MODE']='0'
                    os.chdir(etroot)
                    state=initialize(SimpleNamespace(etbert_root=Path(etroot),label_map=labels,
                        checkpoint=models/'finetuned_model.bin',vocab=ROOT.parent/'models/encryptd_vocab.txt',
                        seq_length=sequence_length(models/'finetuned_model.bin'),labels_num=len(mapping),
                        backend='compiled',warmup=100,autotune=False))
                    if prefix_parse:
                        table=state['args'].tokenizer.table
                        if not table or not all(table.values()):
                            raise ValueError('Prefix parsing requires the audited tokenizer and at least one piece per hex token')
                    if max_batch>1:warm_etbert_batches(state,max_batch)
                if initialization_lock is not None:
                    torch=state['torch']
                    torch.cuda.synchronize(state['device'])
                    torch.cuda.empty_cache()
            ready.put(dict(type='ready',worker=worker,pid=os.getpid(),gpu=gpu if name in ['CNN','ETBERT'] else None))
        except BaseException:
            ready.put(dict(type='fatal',worker=worker,error=traceback.format_exc()));return
        if name in ('CNN','ETBERT') and (max_batch>1 or adaptive or (resource_managed and name=='ETBERT')):
            classes=inverse if name=='ETBERT' else state['classes']
            gpu_batch_loop(name,state,classes,instance,incoming,results,max_batch,batch_wait_ms,
                           etbert_load,adaptive or resource_managed,gpu_slots)
            return
        while True:
            if resource_managed and instance>=incoming.active.value:
                time.sleep(.02)
                continue
            try:
                task=incoming.get(timeout=.02) if resource_managed else incoming.get()
            except queue.Empty:
                continue
            if task is None:return
            if gpu_slots is not None:
                gpu_slots.acquire()
            started=time.perf_counter()
            succeeded=False
            try:
                task=dict(task,expert_started_s=started)
                if name in ['DT','RF','XGB']:
                    values=pd.DataFrame([task['statistics']])[tree['features']].astype('float32')
                    task['model_input_ready_s']=time.perf_counter()
                    begin=time.perf_counter();raw=tree['model'].predict(values)
                    encoder=tree.get('label_encoder')
                    label=str(encoder.inverse_transform(np.asarray(raw).astype(int))[0] if encoder is not None else raw[0])
                elif name=='CNN':
                    import torch
                    from adapter.cnn_adapter import extract_cnn_features
                    feature=extract_cnn_features(task['pcap_path'])
                    if feature is None:raise ValueError('CNN observed capture is empty')
                    values=torch.as_tensor(np.asarray([feature]),dtype=torch.float32).to(state['device'])
                    torch.cuda.synchronize(state['device']);task['model_input_ready_s']=time.perf_counter()
                    begin=time.perf_counter()
                    with torch.no_grad():
                        probabilities=torch.softmax(state['model'](values),dim=1)
                        label=str(state['classes'][int(probabilities.argmax(dim=1).cpu().item())])
                else:
                    import torch
                    from adapter.etbert_adapter import extract_etbert_features
                    text=task.pop('etbert_text') if 'etbert_text' in task else extract_etbert_features(task['pcap_path'])
                    if text is None:raise ValueError('ETBERT observed capture is empty')
                    ids,segments=etbert_input(text,state)
                    src=torch.LongTensor([ids]).to(state['device']);seg=torch.LongTensor([segments]).to(state['device'])
                    torch.cuda.synchronize(state['device']);task['model_input_ready_s']=time.perf_counter()
                    begin=time.perf_counter()
                    with torch.no_grad():
                        _,logits=state['model'](src,None,seg)
                        label=str(inverse[int(torch.argmax(logits,dim=1).cpu().item())])
                ended=time.perf_counter()
                task.pop('statistics',None)
                results.put(dict(task,type='prediction',pred=label,model_label_ready_s=ended,
                    result_published_s=time.perf_counter(),
                    Model_Inference_Latency_ms=(ended-begin)*1000,expert_instance=instance))
                succeeded=True
            except BaseException:results.put(dict(type='error',flow_id=task['flow_id'],error=traceback.format_exc()))
            finally:
                if resource_managed:
                    incoming.finish(1,time.perf_counter()-started,succeeded)
                if gpu_slots is not None:
                    gpu_slots.release()
                if name=='ETBERT' and etbert_load is not None:
                    with etbert_load.get_lock():etbert_load[instance]-=1
