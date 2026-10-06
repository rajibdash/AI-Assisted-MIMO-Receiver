"""Dependency-free JSONL experiment logging for local runs."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ExperimentTracker:
    """Append timestamped parameter and metric records to a JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def log(self, *, parameters: dict[str, Any], metrics: dict[str, float]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "parameters": parameters,
            "metrics": metrics,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
