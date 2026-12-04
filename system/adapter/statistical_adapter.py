from scapy.all import PcapReader
from scapy.layers.inet import IP, TCP, UDP

import numpy as np

def extract_statistical_features(pcap_path, stop_at_valid_packets=None):


    pkt_sizes = []
    timestamps = []
    tcp_count = 0
    udp_count = 0
    syn_count = 0
    ack_count = 0
    fin_count = 0
    rst_count = 0
    total_bytes = 0
    first_src = None
    fwd_pkt_num = 0
    bwd_pkt_num = 0
    fwd_bytes = 0
    bwd_bytes = 0
    try:
        reader = PcapReader(pcap_path)
    except Exception:
        return None
    valid_pkt_num = 0
    for pkt in reader:
        if IP not in pkt:
            continue
        valid_pkt_num += 1
        if stop_at_valid_packets is not None and valid_pkt_num >= stop_at_valid_packets:
            reader.close()
            return {"_long_flow": True, "_observed_ip_packets": valid_pkt_num}
        pkt_len = len(pkt)
        pkt_sizes.append(pkt_len)
        total_bytes += pkt_len
        timestamps.append(float(pkt.time))
        src_ip = pkt[IP].src


        if first_src is None:
            first_src = src_ip

        if src_ip == first_src:
            fwd_pkt_num += 1
            fwd_bytes += pkt_len

        else:
            bwd_pkt_num += 1
            bwd_bytes += pkt_len


        if TCP in pkt:
            tcp_count += 1
            flags = pkt[TCP].flags

            if flags & 0x02:
                syn_count += 1

            if flags & 0x10:
                ack_count += 1

            if flags & 0x01:
                fin_count += 1

            if flags & 0x04:
                rst_count += 1


        elif UDP in pkt:
            udp_count += 1

    reader.close()

    if valid_pkt_num == 0:
        return None


    pkt_num = len(pkt_sizes)
    mean_pkt_size = np.mean(pkt_sizes)
    std_pkt_size = np.std(pkt_sizes)
    min_pkt_size = np.min(pkt_sizes)
    max_pkt_size = np.max(pkt_sizes)
    median_pkt_size = np.median(pkt_sizes)


    if len(timestamps) >= 2:
        flow_duration = timestamps[-1] - timestamps[0]
        iats = np.diff(timestamps)
        mean_iat = np.mean(iats)
        std_iat = np.std(iats)
        min_iat = np.min(iats)
        max_iat = np.max(iats)

    else:

        flow_duration = 0
        mean_iat = 0
        std_iat = 0
        min_iat = 0
        max_iat = 0

    features = {
        "pkt_num": pkt_num,
        "total_bytes": total_bytes,
        "mean_pkt_size": mean_pkt_size,
        "std_pkt_size": std_pkt_size,
        "min_pkt_size": min_pkt_size,
        "max_pkt_size": max_pkt_size,
        "median_pkt_size": median_pkt_size,
        "flow_duration": flow_duration,
        "mean_iat": mean_iat,
        "std_iat": std_iat,
        "min_iat": min_iat,
        "max_iat": max_iat,
        "tcp_count": tcp_count,
        "udp_count": udp_count,
        "fwd_pkt_num": fwd_pkt_num,
        "bwd_pkt_num": bwd_pkt_num,
        "fwd_bytes": fwd_bytes,
        "bwd_bytes": bwd_bytes,
        "syn_count": syn_count,
        "ack_count": ack_count,
        "fin_count": fin_count,
        "rst_count": rst_count
    }
    return features
