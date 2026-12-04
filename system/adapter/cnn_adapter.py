import numpy as np
from scapy.all import PcapReader
from scapy.layers.inet import IP

MAX_PACKETS = 20
BYTES_PER_PACKET = 128


def packet_to_bytes(pkt):

    try:
        raw = bytes(pkt)
    except Exception:
        return None

    arr = np.frombuffer(raw, dtype=np.uint8)[:BYTES_PER_PACKET]

    if len(arr) < BYTES_PER_PACKET:
        arr = np.pad(arr, (0, BYTES_PER_PACKET - len(arr)))

    return arr


def extract_cnn_features(pcap_path):

    packets = []

    try:
        reader = PcapReader(pcap_path)
    except Exception:
        return None

    for pkt in reader:

        if IP not in pkt:
            continue

        feat = packet_to_bytes(pkt)
        if feat is None:
            continue

        packets.append(feat)

        if len(packets) >= MAX_PACKETS:
            break

    reader.close()

    if len(packets) == 0:
        return None


    while len(packets) < MAX_PACKETS:
        packets.append(np.zeros(BYTES_PER_PACKET))

    return np.array(packets, dtype=np.float32)


