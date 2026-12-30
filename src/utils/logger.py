"""Lightweight W&B-free append-only JSONL logger."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any


def _to_jsonable(value: Any) -> Any:
    """Convert tensors, NumPy scalars, and Paths into JSON-safe values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return str(value)
        return value
    if hasattr(value, "item") and callable(value.item):
        try:
            scalar = value.item()
            return _to_jsonable(scalar)
        except (ValueError, TypeError):
            pass
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


class JSONLLogger:
    """Append-only, flushed JSONL metrics logger for local and cloud runs."""

    def __init__(
        self,
        run_dir: str | Path,
        filename: str = "metrics.jsonl",
        header: dict[str, Any] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / filename
        self._fp = self.path.open("a", encoding="utf-8")

        if header is not None:
            record = {
                "type": "header",
                "timestamp": time.time(),
                **_to_jsonable(header),
            }
            self._write_line(record)

    def _write_line(self, record: dict[str, Any]) -> None:
        self._fp.write(json.dumps(record, sort_keys=True) + "\n")
        self._fp.flush()

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Append a single flushed JSON record."""
        record: dict[str, Any] = {
            "type": "metrics",
            "timestamp": time.time(),
        }
        if step is not None:
            record["step"] = int(step)
        record.update(_to_jsonable(metrics))
        self._write_line(record)

    def close(self) -> None:
        """Close the underlying file handle."""
        if not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> JSONLLogger:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
