import math
import queue
import sqlite3
import struct
import threading
import time
from pathlib import Path
from flomix_runtime.trace import capture_name

def append_packet(path,raw,ts,linktype):

    first=not path.exists()
    sec=math.floor(ts);usec=int(round((ts-sec)*1e9))
    if usec==1000000000:sec+=1;usec=0
    if sec<0 or sec>4294967295:raise ValueError('PCAP timestamp outside classic PCAP range')
    with path.open('ab') as f:
        if first:f.write(struct.pack('<IHHIIII',0xa1b23c4d,2,4,0,0,262144,linktype))
        f.write(struct.pack('<IIII',sec,usec,len(raw),len(raw)));f.write(raw)

def replay(db,output,feature_queue,result_queue,duration,drain,health=None,*,pcaps=None,rate=None,
           route_events=None,pcap_burst_size=1):
    file_mode=pcaps is not None
    if file_mode:
        conn=None
        rows={fid:dict(flow_id=fid,source_pcap=str(Path(path).resolve()),
                       scheduled_first_offset_s=(i//pcap_burst_size)*pcap_burst_size/rate if pcap_burst_size else 0.,
                       Status='NOT_ARRIVED')
              for i,(fid,path) in enumerate(pcaps.items())}
        events=((row['scheduled_first_offset_s'],i,fid,None,None,None,None,'PCAP_SUBMITTED')
                for i,(fid,row) in enumerate(rows.items()))
    else:
        captures=Path(output)/'captured';captures.mkdir(parents=True)
        conn=sqlite3.connect(str(db))
        rows={r[0]:dict(flow_id=r[0],source_pcap=r[1],scheduled_first_offset_s=r[2],
                        Status='NOT_ARRIVED') for r in conn.execute('SELECT * FROM flows ORDER BY first_due')}
        events=conn.execute('SELECT * FROM events ORDER BY due,seq')
    lock=threading.Lock();stop=threading.Event();fatal=[];closed=set();lags=[]
    started=time.perf_counter()
    packets_received=0
    def receive(incoming):
        while not stop.is_set():
            try:msg=incoming.get(timeout=.05)
            except queue.Empty:continue
            returned=time.perf_counter()
            if msg['type']=='prediction_batch':
                messages=msg['predictions']
                for prediction in messages:
                    prediction['result_published_s']=msg['result_published_s']
            else:
                messages=[msg]
            with lock:
                for message in messages:
                    fid=message.get('flow_id')
                    if fid not in rows:
                        fatal.append('Unknown result flow: '+str(fid));continue
                    row=rows[fid]
                    if message['type']=='prediction':
                        if row['Status']=='COMPLETED':fatal.append('Duplicate prediction: '+fid);continue
                        row.update(message);row.update(Status='COMPLETED',label_returned_s=returned,
                            TTD_s=returned-row['first_arrival_s'])
                    elif message['type']=='error':row.update(Status='ERROR',Error=message.get('error','worker error'))
                    elif message['type']=='routed':
                        if row['Status'] not in ['COMPLETED','ERROR']:
                            row.update(message)
                            row['Status']='QUEUED_EXPERT'
                    else:fatal.append('Unknown worker message')
    channels=[result_queue] if route_events is None else [result_queue,route_events]
    listeners=[threading.Thread(target=receive,args=(channel,),daemon=True) for channel in channels]
    for listener in listeners:
        listener.start()
    try:
        clipped=False
        for due,seq,fid,ts,raw,linktype,ip,terminal in events:
            if duration>0 and due>duration:clipped=True;break
            deadline=started+due
            while True:
                delay=deadline-time.perf_counter()
                if delay<=0:break
                if health:health()
                if fatal:raise RuntimeError(fatal[0])
                time.sleep(min(delay,.02))
            arrived=time.perf_counter();lags.append(max(0.,arrived-deadline))
            with lock:
                row=rows[fid]
                if row['Status']=='NOT_ARRIVED':row.update(Status='COLLECTING',first_arrival_s=arrived)
            if file_mode:
                path=Path(rows[fid]['source_pcap'])
            else:
                path=captures/capture_name(fid)
                if raw is not None:
                    append_packet(path,raw,ts,linktype)
                    packets_received+=1
            if terminal:
                closed.add(fid)
                task=dict(flow_id=fid,pcap_path=str(path.resolve()),
                    first_arrival_s=rows[fid]['first_arrival_s'],
                    collection_ready_s=arrived if file_mode else time.perf_counter(),
                    release_reason=terminal)
                feature_queue.put(task)
                with lock:
                    rows[fid].update(collection_ready_s=task['collection_ready_s'],release_reason=terminal)
                    if rows[fid]['Status']=='COLLECTING':rows[fid]['Status']='QUEUED_ROUTER'
        if clipped:
            while time.perf_counter()<started+duration:
                if health:health()
                time.sleep(min(.02,max(0.,started+duration-time.perf_counter())))
        replay_finished=time.perf_counter();drain_deadline=replay_finished+drain
        while time.perf_counter()<drain_deadline:
            with lock:
                unfinished=[fid for fid in closed if rows[fid]['Status'] not in ['COMPLETED','ERROR']]
            if not unfinished:break
            if health:health()
            if fatal:raise RuntimeError(fatal[0])
            time.sleep(.01)
        if fatal:raise RuntimeError(fatal[0])
    finally:
        stop.set()
        for listener in listeners:
            listener.join(timeout=2)
        if conn is not None:conn.close()
    for row in rows.values():
        if row['Status']=='COLLECTING':row['Status']='MISSED_COLLECTION_WINDOW'
        elif row['Status'] in ['QUEUED_ROUTER','QUEUED_EXPERT']:row['Status']='MISSED_DRAIN_DEADLINE'
    return list(rows.values()),dict(Request_Start_Clock_s=started,
        Replay_Observed_Time_s=replay_finished-started,Observation_Time_s=time.perf_counter()-started,
        Packet_Events_Received=None if file_mode else packets_received,
        PCAP_Submissions=len(lags) if file_mode else None,Max_Replay_Lag_s=max(lags,default=0.),
        Mean_Replay_Lag_s=sum(lags)/len(lags) if lags else 0.,
        Arrival_Clock=('actual PCAP submission before router enqueue' if file_mode else
                       'actual packet injection callback on this host, before capture writing'),
        Completion_Clock='parent result receiver after worker label message arrives',
        Protocol='async_pcap_submission_v1' if file_mode else 'packet_paced_known_boundary_v1',
        Live_NIC_Capture=False,Known_Flow_Boundary=True)
