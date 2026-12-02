"""Append-only JSONL log, one file per run.

Every line: run_id, seq, ts, type, data. Flushed per line, so a killed process still
leaves everything up to the crash. Never put headers or API keys in `data`.
"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

from .pricing import cost_usd

EventType = Literal[
    "run_start", "llm_request", "llm_response", "tool_call", "tool_result", "error", "run_end"
]


class Trajectory:
    def __init__(self, mode: str, config: dict[str, Any], runs_dir: Path = Path("runs")):
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{stamp}-{mode}-{uuid.uuid4().hex[:8]}"
        runs_dir.mkdir(parents=True, exist_ok=True)
        self.path = runs_dir / f"{self.run_id}.jsonl"
        self._seq = 0
        self._file = self.path.open("x", encoding="utf-8")  # "x": never overwrite a run
        self.log("run_start", mode=mode, config=config)

    def log(self, type: EventType, **data: Any) -> None:
        event = {
            "run_id": self.run_id,
            "seq": self._seq,
            "ts": datetime.now(UTC).isoformat(),
            "type": type,
            "data": data,
        }
        # allow_nan=False: NaN is not valid JSON and would break other readers.
        self._file.write(json.dumps(event, allow_nan=False) + "\n")
        self._file.flush()
        self._seq += 1

    def llm_response(self, body: dict[str, Any], latency_s: float) -> None:
        """Log a raw Messages API response body with its cost."""
        usage = body["usage"]
        cost = cost_usd(body["model"], usage)
        self.log("llm_response", body=body, latency_s=latency_s, cost_usd=cost)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None:
            self.log("error", kind=exc_type.__name__, message=str(exc), fatal=True)
        self.close()


def read(path: Path) -> list[dict[str, Any]]:
    """Load a run. A truncated final line (crash mid-write) is dropped; others raise."""
    lines = path.read_text(encoding="utf-8").splitlines()
    events = []
    for i, line in enumerate(lines):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return events
