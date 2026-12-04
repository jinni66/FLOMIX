import binascii
import scapy.all as scapy


MAX_PACKET_NUM = 20
MAX_PACKET_LEN = 128


def cut(obj, sec):
    return [obj[i:i + sec] for i in range(0, len(obj), sec)]

def bigram_generation(packet_hex):
    result = []
    chars = cut(packet_hex, 1)
    for i in range(len(chars) - 1):
        token = chars[i] + chars[i + 1]
        result.append(token)
    return " ".join(result)


def clean_packet(pkt):
    pkt = pkt.copy()

    if pkt.haslayer(scapy.Ether):
        pkt = pkt[scapy.Ether].payload

    if pkt.haslayer(scapy.IP):
        pkt = pkt[scapy.IP].payload
    elif pkt.haslayer(scapy.IPv6):
        pkt = pkt[scapy.IPv6].payload

    if pkt.haslayer(scapy.TCP):
        pkt[scapy.TCP].sport = 0
        pkt[scapy.TCP].dport = 0
    elif pkt.haslayer(scapy.UDP):
        pkt[scapy.UDP].sport = 0
        pkt[scapy.UDP].dport = 0
    return pkt


def packet_to_token(pkt):
    try:
        pkt = clean_packet(pkt)
        pkt_bytes = bytes(pkt)
        pkt_hex = binascii.hexlify(pkt_bytes).decode()
        pkt_hex = pkt_hex[:MAX_PACKET_LEN]
        return bigram_generation(pkt_hex)
    except Exception:
        return None


def extract_etbert_features(pcap_path, token_limit=None):
    try:
        reader = scapy.PcapReader(pcap_path)
    except Exception:
        return None
    tokens = []
    remaining = token_limit
    try:
        for i, pkt in enumerate(reader):
            if i >= MAX_PACKET_NUM:
                break
            token = packet_to_token(pkt)
            if token is None:
                continue
            if remaining is not None:
                words = token.split()[:remaining]
                token = " ".join(words)
                remaining -= len(words)
            tokens.append(token)
            if remaining == 0:
                break
    finally:
        reader.close()
    if len(tokens) == 0:
        return None
    return " ".join(tokens)
