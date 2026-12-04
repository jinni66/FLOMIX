import argparse
import ast
import contextlib
import csv
import json
import os
import sys
import time
import traceback
import uuid
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from inference.run_etbert_bulk_io import rewrite
from mlp_main.encoding.encoding import ExactHexTokenizer
from mlp_main.encoding.native_worker import Profile


def execution_context(torch, enabled=False):
    if enabled:
        mode=getattr(torch,'inference_mode',None)
        if not callable(mode):raise RuntimeError('Requested torch.inference_mode is unavailable')
        return mode()
    return torch.no_grad()


def initializer_source(source):
    rewrite(source)
    tree=ast.parse(source)
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    points=[i for i,n in enumerate(main.body) if isinstance(n,ast.Assign) and
            any(isinstance(t,ast.Name) and t.id=='dataset' for t in n.targets)]
    if len(points)!=1:raise ValueError('Unsupported native dataset initialization')
    main.body=main.body[:points[0]]+ast.parse('return args,model,device').body
    return ast.fix_missing_locations(tree)


def initialize(options):
    import torch
    mode=os.environ.get('MLP_ETBERT_INFERENCE_MODE','0')
    if mode not in ['0','1']:raise ValueError('MLP_ETBERT_INFERENCE_MODE must be 0 or 1')
    inference_mode=mode=='1'
    source=options.etbert_root.resolve()/'inference/infer_etbert.py'
    sys.path.insert(0,str(source.parent));sys.path.insert(1,str(options.etbert_root.resolve()))
    args_native=['--test_path','resident-unused.tsv','--prediction_path','resident-unused.csv',
        '--label_map_path',str(options.label_map.resolve()),'--labels_num',str(options.labels_num),
        '--load_model_path',str(options.checkpoint.resolve()),'--vocab_path',str(options.vocab.resolve()),
        '--seq_length',str(options.seq_length),'--batch_size','1']
    namespace=dict(__name__='resident_native',__file__=str(source),__package__=None)
    exec(compile(initializer_source(source.read_text(encoding='utf-8')),str(source),'exec'),namespace)
    previous=sys.argv
    try:
        sys.argv=[str(source),*args_native]
        args,model,device=namespace['main']()
    finally:sys.argv=previous
    if device.type!='cuda':raise RuntimeError('Resident ETBERT requires CUDA')
    if any(p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('Requires original FP32')
    profile=Profile();profile.torch=torch;profile.device=device;profile.compile_scope='initialization'
    profile.compile_autotune=bool(getattr(options,'autotune',False))
    args.tokenizer=ExactHexTokenizer(args.tokenizer)
    if options.backend=='compiled':
        from mlp_main.compiler.backend import compile_model
        model=compile_model(model,torch,device,profile)

    ids=args.tokenizer.convert_tokens_to_ids([namespace['CLS_TOKEN']]+args.tokenizer.tokenize('00 01 02 03'))[:args.seq_length]
    segments=[1]*len(ids)
    ids=ids+[0]*(args.seq_length-len(ids));segments+= [0]*(args.seq_length-len(segments))
    src=torch.LongTensor([ids]).to(device);seg=torch.LongTensor([segments]).to(device)
    with profile.stage('synthetic_warmup_s'),execution_context(torch,inference_mode):
        for _ in range(options.warmup):model(src,None,seg)
    return dict(args=args,model=model,device=device,torch=torch,namespace=namespace,
                profile=profile,model_instance=str(uuid.uuid4()),pid=os.getpid(),backend=options.backend,
                inference_mode=inference_mode)


def predict(state, request):
    torch=state['torch'];device=state['device'];args=state['args'];tokenizer=args.tokenizer
    profile=Profile();profile.torch=torch;profile.device=device
    before=(tokenizer.fast_rows,tokenizer.fallback_rows)
    with profile.stage('cpu_preprocessing_s'):
        mapping=json.loads(Path(args.label_map_path).read_text(encoding='utf-8'))
        data=state['namespace']['read_dataset'](args,request['input'],mapping)
    if not data:raise ValueError('Empty resident expert request')
    with profile.stage('cpu_tensor_construction_s'):
        src=torch.LongTensor([x[0] for x in data]);seg=torch.LongTensor([x[1] for x in data])
    with profile.stage('input_transfer_s'):
        src=src.to(device);seg=seg.to(device)
    inverse={v:k for k,v in mapping.items()}
    ready=[]
    with profile.stage('forward_and_result_transfer_s'),execution_context(torch,state.get('inference_mode',False)):
        ids=[]
        for i in range(len(data)):
            _,logits=state['model'](src[i:i+1],None,seg[i:i+1])
            pred=int(torch.argmax(logits,dim=1).cpu().item())
            label=inverse[pred]
            ready.append(time.perf_counter())
            ids.append(pred)
        predicted=ids
    inverse={v:k for k,v in mapping.items()}
    output=Path(request['output']);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream,delimiter='\t');writer.writerow(['flow_id','pred','true','pred_id','true_id','Label_Ready_Clock_s'])
        writer.writerows([[row[3],inverse[pred],row[4],pred,row[2],stamp] for row,pred,stamp in zip(data,predicted,ready)])
    report=dict(profile.times);report.update(tokenizer.metadata())
    report.update(flows=len(data),backend=state['backend'],inference_mode=state.get('inference_mode',False),
        model_instance=state['model_instance'],pid=state['pid'],
        request_id=request['request_id'],compilation_requested_during_request=False,
        fast_rows=tokenizer.fast_rows-before[0],fallback_rows=tokenizer.fallback_rows-before[1])
    Path(str(output)+'.profile.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--etbert-root',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--label-map',type=Path,required=True)
    parser.add_argument('--vocab',type=Path,required=True)
    parser.add_argument('--seq-length',type=int,required=True)
    parser.add_argument('--labels-num',type=int,required=True)
    parser.add_argument('--backend',choices=['compiled','eager'],default='compiled')
    parser.add_argument('--warmup',type=int,default=100)
    parser.add_argument('--autotune',action='store_true')
    options=parser.parse_args()
    if options.warmup<1:parser.error('warmup must be >=1')
    if options.autotune and options.backend!='compiled':parser.error('autotune requires compiled backend')
    protocol=sys.stdout
    def send(value):protocol.write(json.dumps(value)+'\n');protocol.flush()
    try:
        with contextlib.redirect_stdout(sys.stderr):state=initialize(options)
        send(dict(status='READY',pid=state['pid'],model_instance=state['model_instance'],backend=options.backend,
            initialization_profile=state['profile'].times,compile_metadata=state['profile'].compile_metadata,
            synthetic_warmup=True,test_pcaps_read_during_initialization=False))
        for line in sys.stdin:
            request=json.loads(line)
            if request.get('command')=='shutdown':return
            if request.get('command')!='predict':raise ValueError('Unsupported resident command')
            with contextlib.redirect_stdout(sys.stderr):report=predict(state,request)
            send(dict(report,status='DONE'))
    except BaseException as exc:
        traceback.print_exc(file=sys.stderr)
        send(dict(status='ERROR',error=str(exc)))
        raise


if __name__=='__main__':main()
