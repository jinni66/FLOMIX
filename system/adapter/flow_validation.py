from __future__ import annotations

from adapter.cnn_adapter import extract_cnn_features
from adapter.etbert_adapter import extract_etbert_features
from adapter.statistical_adapter import extract_statistical_features


def validate_flow(pcap_path: str) -> tuple[bool, str]:

    if extract_statistical_features(pcap_path) is None:
        return False, "statistics_unavailable"
    if extract_cnn_features(pcap_path) is None:
        return False, "cnn_features_unavailable"
    if extract_etbert_features(pcap_path) is None:
        return False, "etbert_tokens_unavailable"
    return True, "ok"
