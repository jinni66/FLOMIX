import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

def read_manifest(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {'flow_id', 'label', 'partition', 'pcap_path'}
    if not required.issubset(frame):
        raise ValueError('Manifest requires ' + str(sorted(required)))
    if frame.empty or frame.flow_id.duplicated().any() or frame.pcap_path.duplicated().any():
        raise ValueError('Manifest must contain unique, nonempty flow IDs and PCAP paths')
    if (frame[list(required)] == '').any().any():
        raise ValueError('Empty manifest fields')
    allowed = {'base_train', 'base_val', 'router_train', 'router_val', 'final_test'}
    if not set(frame.partition) <= allowed:
        raise ValueError('Unknown manifest partition')
    return frame

def fingerprint(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def mfr(path, mode='official'):
    from scapy.all import PcapReader, IP, TCP, UDP, Raw
    rows, addresses = ([], {})
    with PcapReader(str(path)) as reader:
        for packet in reader:
            if IP not in packet:
                continue
            ip = packet[IP].copy()
            if mode == 'paper-anonymized':
                if not addresses:
                    seed = hashlib.sha256(bytes(ip)).digest()
                    addresses = {ip.src: '10.' + '.'.join((str(v) for v in seed[:3])), ip.dst: '10.' + '.'.join((str(v) for v in seed[3:6]))}
                ip.src, ip.dst = (addresses[ip.src], addresses[ip.dst])
                del ip.chksum
                for protocol in (TCP, UDP):
                    if protocol in ip:
                        ip[protocol].sport = ip[protocol].dport = 0
                        del ip[protocol].chksum
                ip = IP(bytes(ip))
            elif mode != 'official':
                raise ValueError('Unknown MFR mode')
            payload = bytes(ip[Raw]) if Raw in ip else b''
            header = bytes(ip).hex().replace(payload.hex(), '') if payload else bytes(ip).hex()
            row = bytes.fromhex(header)[:80].ljust(80, b'\x00') + payload[:240].ljust(240, b'\x00')
            rows.append(row)
            if len(rows) == 5:
                break
    if not rows:
        raise ValueError('No IPv4 packets in ' + str(path))
    return np.frombuffer(b''.join(rows).ljust(1600, b'\x00'), dtype=np.uint8).reshape(40, 40).copy()
