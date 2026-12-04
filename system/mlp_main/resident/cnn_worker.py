import argparse
import contextlib
import json
import os
import sys
import time
import traceback
import uuid
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def initialize(options):
    import numpy as np
    import torch
    from inference.cnn_model import build_cnn
    from mlp_main.encoding.native_worker import Profile
    if not torch.cuda.is_available():raise RuntimeError('Resident CNN requires CUDA')
    device=torch.device('cuda:0')

    checkpoint=torch.load(options.model_dir/'cnn_best.pt',map_location='cpu')
    architecture=checkpoint.get('architecture','small' if options.dataset=='ustc-tfc-2016' else 'full')
    model=build_cnn(architecture,checkpoint['num_classes'],checkpoint.get('dropout',.5))
    model.load_state_dict(checkpoint['model_state_dict']);model.to(device).eval()
    if any(p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('CNN must remain FP32')
    profile=Profile();profile.torch=torch;profile.device=device
    with profile.stage('synthetic_warmup_s'),torch.no_grad():
        value=torch.zeros((1,20,128),dtype=torch.float32,device=device)
        for _ in range(options.warmup):model(value)
    return dict(model=model,torch=torch,device=device,classes=np.asarray(checkpoint['classes']),
        model_instance=str(uuid.uuid4()),pid=os.getpid(),profile=profile)


def predict(state,request):
    import numpy as np
    import pandas as pd
    from mlp_main.encoding.native_worker import Profile
    torch=state['torch'];device=state['device']
    profile=Profile();profile.torch=torch;profile.device=device
    with profile.stage('cpu_preprocessing_s'):
        files=json.loads(Path(request['input']).read_text(encoding='utf-8'))
        features=np.load(files['features'],allow_pickle=False)
        flow_ids=np.load(files['ids'],allow_pickle=False).astype(str)
        if features.shape!=(len(flow_ids),20,128) or not len(flow_ids):raise ValueError('Invalid CNN request shape')
        values=torch.as_tensor(features,dtype=torch.float32)
    with profile.stage('input_transfer_s'):values=values.to(device)
    with profile.stage('forward_and_result_transfer_s'),torch.no_grad():
        ids=[];ready=[];decoded=[]
        for i in range(len(flow_ids)):

            probability=torch.softmax(state['model'](values[i:i+1]),dim=1)
            pred=int(probability.argmax(dim=1).cpu().item())
            decoded.append(str(state['classes'][pred]))
            ready.append(time.perf_counter())
            ids.append(pred)
        predicted=np.asarray(ids)
    pd.DataFrame(dict(flow_id=flow_ids,pred=decoded,Label_Ready_Clock_s=ready)).to_csv(request['output'],index=False)
    report=dict(profile.times,model_instance=state['model_instance'],pid=state['pid'],
        request_id=request['request_id'],flows=len(flow_ids),precision='FP32',forward_batch_size=1,
        compiled=False,cuda_graphs=False,feature_cache_reused=False)
    Path(str(request['output'])+'.profile.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--warmup',type=int,default=20)
    options=parser.parse_args()
    if options.warmup<1:parser.error('warmup must be positive')
    protocol=sys.stdout
    def send(row):protocol.write(json.dumps(row)+'\n');protocol.flush()
    try:
        with contextlib.redirect_stdout(sys.stderr):state=initialize(options)
        send(dict(status='READY',model_instance=state['model_instance'],pid=state['pid'],
            initialization_profile=state['profile'].times,synthetic_warmup=True,test_pcaps_read_during_initialization=False))
        for line in sys.stdin:
            request=json.loads(line)
            if request.get('command')=='shutdown':return
            if request.get('command')!='predict':raise ValueError('Unsupported CNN command')
            with contextlib.redirect_stdout(sys.stderr):report=predict(state,request)
            send(dict(report,status='DONE'))
    except BaseException as exc:
        traceback.print_exc(file=sys.stderr);send(dict(status='ERROR',error=str(exc)));raise


if __name__=='__main__':main()
