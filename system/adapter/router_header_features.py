from __future__ import annotations

import numpy as np
from scapy.all import PcapReader
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.inet6 import IPv6

from adapter.statistical_adapter import extract_statistical_features

MAX_PACKETS = 256
SIZE_CLIP = 1514.0
BURST_GAP_SECONDS = 0.010


def append_multiscale_and_burst_features(features, length, iat, direction, signed_length):

    for window in (8, 16, 32, 64, 128, 256):
        actual = min(window, len(length))
        if actual == 0:
            continue
        prefix_len = length[:actual]
        prefix_iat = iat[:actual]
        prefix_dir = direction[:actual]
        prefix_signed = signed_length[:actual]
        key = "router_w{:02d}_".format(window)
        features[key + "mean_len"] = float(prefix_len.mean())
        features[key + "std_len"] = float(prefix_len.std())
        features[key + "mean_log_iat"] = float(np.log1p(prefix_iat * 1_000_000.0).mean())
        features[key + "forward_ratio"] = float((prefix_dir > 0).mean())
        features[key + "direction_switch_rate"] = float((prefix_dir[1:] != prefix_dir[:-1]).mean()) if actual > 1 else 0.0
        features[key + "signed_len_delta"] = float(np.abs(np.diff(prefix_signed)).mean()) if actual > 1 else 0.0


    burst_start = np.r_[True, iat[1:] > BURST_GAP_SECONDS]
    burst_ids = np.cumsum(burst_start) - 1
    burst_sizes = np.bincount(burst_ids)
    burst_bytes = np.bincount(burst_ids, weights=length)
    features["router_burst_count"] = float(len(burst_sizes))
    features["router_burst_mean_packets"] = float(burst_sizes.mean())
    features["router_burst_max_packets"] = float(burst_sizes.max())
    features["router_burst_mean_bytes"] = float(burst_bytes.mean())
    features["router_burst_max_bytes"] = float(burst_bytes.max())
    features["router_interburst_gap_mean_us"] = float(iat[burst_start].mean() * 1_000_000.0) if len(burst_sizes) > 1 else 0.0


    run_start = np.r_[True, direction[1:] != direction[:-1]]
    run_ids = np.cumsum(run_start) - 1
    run_sizes = np.bincount(run_ids)
    features["router_direction_run_count"] = float(len(run_sizes))
    features["router_direction_run_mean"] = float(run_sizes.mean())
    features["router_direction_run_max"] = float(run_sizes.max())


def append_behavioral_joint_features(features, length, iat, direction, signed_length):

    log_iat_us = np.log1p(iat * 1_000_000.0)
    size_edges = np.linspace(0.0, SIZE_CLIP, 5)
    iat_edges = np.linspace(0.0, 16.0, 5)


    for name, mask in (("forward", direction > 0), ("backward", direction < 0)):
        values = length[mask]
        hist = np.histogram(values, bins=size_edges)[0].astype(float) if len(values) else np.zeros(4)
        hist /= max(1, len(values))
        for index, value in enumerate(hist):
            features["router_behavior_{}_len_hist_{:02d}".format(name, index)] = float(value)


    joint, _, _ = np.histogram2d(length, log_iat_us, bins=(size_edges, iat_edges))
    joint /= max(1, len(length))
    for size_bin in range(4):
        for iat_bin in range(4):
            features["router_behavior_len_iat_{:02d}_{:02d}".format(size_bin, iat_bin)] = float(joint[size_bin, iat_bin])


    states = np.clip(np.digitize(length, size_edges[1:-1], right=False), 0, 3)
    transitions = np.zeros((4, 4), dtype=float)
    if len(states) > 1:
        np.add.at(transitions, (states[:-1], states[1:]), 1.0)
        transitions /= len(states) - 1
    for source in range(4):
        for target in range(4):
            features["router_behavior_len_transition_{}{}".format(source, target)] = float(transitions[source, target])


    direction_states = (direction > 0).astype(int)
    direction_transitions = np.zeros((2, 2), dtype=float)
    if len(direction_states) > 1:
        np.add.at(direction_transitions, (direction_states[:-1], direction_states[1:]), 1.0)
        direction_transitions /= len(direction_states) - 1
    for source in range(2):
        for target in range(2):
            features["router_behavior_direction_transition_{}{}".format(source, target)] = float(direction_transitions[source, target])


    for index, positions in enumerate(np.array_split(np.arange(len(length)), 4)):
        key = "router_behavior_q{:02d}_".format(index + 1)
        features[key + "mean_len"] = float(length[positions].mean())
        features[key + "mean_log_iat"] = float(log_iat_us[positions].mean())
        features[key + "forward_ratio"] = float((direction[positions] > 0).mean())
        features[key + "mean_signed_len"] = float(signed_length[positions].mean())

    size_hist = np.histogram(length, bins=size_edges)[0].astype(float) / max(1, len(length))
    iat_hist = np.histogram(log_iat_us, bins=iat_edges)[0].astype(float) / max(1, len(length))
    features["router_behavior_len_entropy"] = float(-(size_hist[size_hist > 0] * np.log2(size_hist[size_hist > 0])).sum())
    features["router_behavior_iat_entropy"] = float(-(iat_hist[iat_hist > 0] * np.log2(iat_hist[iat_hist > 0])).sum())
    flat = joint.ravel()
    features["router_behavior_len_iat_entropy"] = float(-(flat[flat > 0] * np.log2(flat[flat > 0])).sum())


def extract_router_header_features(pcap_path: str, validate: bool = True):


    if validate and extract_statistical_features(pcap_path) is None:
        return None
    sizes, iats, directions, tcp_windows = [], [], [], []
    tcp_count = udp_count = syn_count = ack_count = fin_count = rst_count = 0
    first_src, previous_time = None, None
    try:
        reader = PcapReader(pcap_path)
        for packet in reader:
            if IP not in packet and IPv6 not in packet:
                continue
            ip = packet[IP] if IP in packet else packet[IPv6]
            current_time = float(packet.time)
            source = ip.src
            if first_src is None:
                first_src = source
            direction = 1.0 if source == first_src else -1.0
            sizes.append(min(float(len(packet)), SIZE_CLIP))
            directions.append(direction)
            iats.append(0.0 if previous_time is None else max(0.0, current_time - previous_time))
            if TCP in packet:
                tcp_count += 1
                flags = str(packet[TCP].flags)
                syn_count += int("S" in flags)
                ack_count += int("A" in flags)
                fin_count += int("F" in flags)
                rst_count += int("R" in flags)
                tcp_windows.append(float(packet[TCP].window))
            elif UDP in packet:
                udp_count += 1
            previous_time = current_time
            if len(sizes) >= MAX_PACKETS:
                break
        reader.close()
    except Exception:
        return None
    if not sizes:
        return None
    length = np.asarray(sizes, dtype=float)
    iat = np.asarray(iats, dtype=float)
    direction = np.asarray(directions, dtype=float)
    signed_length = direction * (length / SIZE_CLIP)
    log_iat = np.log1p(iat * 1_000_000.0) / 16.0
    features = {}
    for index in range(MAX_PACKETS):
        features["router_signed_len_{:03d}".format(index)] = float(signed_length[index]) if index < len(signed_length) else 0.0
        features["router_log_iat_{:03d}".format(index)] = float(log_iat[index]) if index < len(log_iat) else 0.0
    features.update({
        "router_packet_coverage": float(len(length)) / MAX_PACKETS,
        "router_forward_ratio_64": float((direction > 0).mean()),
        "router_direction_switch_rate": float((direction[1:] != direction[:-1]).mean()) if len(direction) > 1 else 0.0,
        "router_mean_signed_len": float(signed_length.mean()),
        "router_std_signed_len": float(signed_length.std()),
        "router_len_q25": float(np.quantile(length, .25)),
        "router_len_q75": float(np.quantile(length, .75)),
        "router_iat_q50_us": float(np.quantile(iat, .50) * 1_000_000.0),
        "router_iat_q90_us": float(np.quantile(iat, .90) * 1_000_000.0),
        "router_first{}_flow_duration_us".format(MAX_PACKETS): float(iat.sum() * 1_000_000.0),
        "router_tcp_ratio": float(tcp_count) / len(length),
        "router_udp_ratio": float(udp_count) / len(length),
        "router_syn_ratio": float(syn_count) / len(length),
        "router_ack_ratio": float(ack_count) / len(length),
        "router_fin_ratio": float(fin_count) / len(length),
        "router_rst_ratio": float(rst_count) / len(length),
        "router_tcp_window_mean": float(np.mean(tcp_windows)) if tcp_windows else 0.0,
        "router_tcp_window_std": float(np.std(tcp_windows)) if tcp_windows else 0.0,
    })
    length_hist, _ = np.histogram(length, bins=8, range=(0, SIZE_CLIP), density=False)
    iat_hist, _ = np.histogram(np.log1p(iat * 1_000_000.0), bins=8, range=(0, 16), density=False)
    for index, value in enumerate(length_hist / len(length)):
        features["router_len_hist_{:02d}".format(index)] = float(value)
    for index, value in enumerate(iat_hist / len(iat)):
        features["router_iat_hist_{:02d}".format(index)] = float(value)
    append_multiscale_and_burst_features(features, length, iat, direction, signed_length)
    append_behavioral_joint_features(features, length, iat, direction, signed_length)
    return features
