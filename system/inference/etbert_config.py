from __future__ import annotations

import json
from pathlib import Path


def sequence_length(model: Path, default: int = 128) -> int:


    metadata = model.parent / "etbert_deployment.json"
    if not metadata.is_file():
        return default
    try:
        value = json.loads(metadata.read_text(encoding="utf-8")).get("Sequence_Length", default)
        value = int(value)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return default
    return value if value > 0 else default
