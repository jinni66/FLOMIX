import hashlib
import json
import math
import sqlite3
from pathlib import Path

SCHEMA='''CREATE TABLE events(due REAL, seq INTEGER PRIMARY KEY, fid TEXT, ts REAL,
 raw BLOB, linktype INTEGER, ipv4 INTEGER, terminal TEXT);
 CREATE TABLE flows(fid TEXT PRIMARY KEY, pcap TEXT, first_due REAL, captured_packets INTEGER);
 CREATE INDEX due_index ON events(due,seq);'''

def schedule_offset(ts,first,previous,policy='envelope'):
    if policy not in ['envelope','reject']:raise ValueError('Unsupported timestamp policy')
    if not math.isfinite(ts):raise ValueError('Nonfinite PCAP timestamp')
    raw=ts-first
    if policy=='reject' and raw<previous:raise ValueError('Nonmonotonic packet timestamps')
    return max(0.,previous,raw)

def prepare(index,path,rate,timestamp_policy='envelope',*,prefix_packets=None,collection_ms=None):
    from scapy.all import PcapReader
    from scapy.layers.inet import IP
    if rate<=0:raise ValueError('Flow arrival rate must be positive')
    if Path(path).exists():raise ValueError('Trace output already exists')
    conn=sqlite3.connect(str(path));conn.executescript(SCHEMA)
    seq=0;regressions=0;adjusted=0;max_rollback=0.;max_adjustment=0.;affected=[]
    last_release=0.;within_16ms=0
    try:
        for i,(fid,source) in enumerate(index.items()):
            if i%200==0:print('Preparing packet trace:',i,'/',len(index),flush=True)
            reader=PcapReader(str(source));pending=None;first=None;previous=None;valid=0;count=0
            previous_due=0.;flow_adjusted=False;deadline_release=False
            try:
                linktype=getattr(reader,'linktype',None)
                if linktype is None:raise ValueError('This replay currently requires classic PCAP with one link type: '+str(source))
                for pkt in reader:
                    ts=float(pkt.time)
                    if not math.isfinite(ts):raise ValueError('Nonfinite packet timestamp: '+str(source))
                    if previous is not None and ts<previous:
                        regressions+=1;max_rollback=max(max_rollback,previous-ts)
                    previous=ts
                    if first is None:first=ts
                    try:offset=schedule_offset(ts,first,previous_due,timestamp_policy)
                    except ValueError as exc:raise ValueError(str(exc)+': '+str(source))
                    if collection_ms is not None and offset>collection_ms/1000:
                        deadline_release=True
                        break
                    correction=offset-(ts-first)
                    if correction>0:
                        adjusted+=1;flow_adjusted=True;max_adjustment=max(max_adjustment,correction)
                    previous_due=offset
                    is_ip=int(IP in pkt);valid+=is_ip;count+=1
                    raw=getattr(pkt,'original',None) or bytes(pkt)
                    if pending is not None:
                        conn.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?,?)',pending)
                    terminal='guard_200' if valid>=200 else ''
                    if not terminal and prefix_packets is not None and valid>=prefix_packets:
                        terminal='packet_prefix_ready'
                    pending=(i/rate+offset,seq,str(fid),ts,bytes(raw),int(linktype),is_ip,terminal);seq+=1
                    if terminal:break
                if pending is None or (not valid and not deadline_release):raise ValueError('PCAP has no valid IPv4 packets: '+str(source))
                if deadline_release:
                    conn.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?,?)',pending)
                    previous_due=collection_ms/1000
                    pending=(i/rate+previous_due,seq,str(fid),None,None,int(linktype),0,'collection_deadline')
                    seq+=1
                if not pending[-1]:pending=(*pending[:-1],'known_pcap_end')
                last_release=max(last_release,pending[0])
                within_16ms+=int(previous_due<=.016)
                conn.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?,?)',pending)
                conn.execute('INSERT INTO flows VALUES(?,?,?,?)',(str(fid),str(source),i/rate,count))
                if flow_adjusted:affected.append(str(fid))
                conn.commit()
            finally:reader.close()
    finally:conn.close()
    return dict(protocol='packet_paced_known_boundary_v1',flows=len(index),events=seq,
        flows_per_second=rate,packet_intervals='original offsets with nondecreasing scheduling envelope; raw capture timestamps unchanged',
        timestamp_policy=timestamp_policy,Timestamp_Regression_Packets=regressions,
        Schedule_Adjusted_Packets=adjusted,Max_Timestamp_Rollback_s=max_rollback,
        Max_Schedule_Adjustment_s=max_adjustment,Schedule_Adjusted_Flows=affected,
        ordering='manifest order; uniform new-flow start spacing',
        short_flow_trigger='known original PCAP end; not live timeout/FIN detection',
        long_flow_trigger='200th valid IPv4 packet',
        Prefix_Valid_IPv4_Packets=prefix_packets,Collection_Deadline_ms=collection_ms,
        Scheduled_Last_Release_s=last_release,
        Scheduled_Collection_Within_16ms_Flows=within_16ms,
        Scheduled_Collection_Within_16ms_Rate=within_16ms/len(index) if index else None,
        preprocessing='raw packet trace preparation before service timing; no traffic features or predictions cached')

def capture_name(fid):return hashlib.sha256(str(fid).encode()).hexdigest()+'.pcap'
