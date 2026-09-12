"""Task 12 - ELK-style structured logging (JSON Lines).

Every request is written as ONE JSON object per line to logs/requests.jsonl with
a trace id and timing. The logged input text is PII-masked with the SAME masker
the guardrails use, so a fixed-format contact number never reaches disk in the
clear.
"""
import json
import os
import time
import uuid

import config
from guardrails import mask_pii


def new_trace_id() -> str:
    """A short unique id correlating all log lines for one request."""
    return uuid.uuid4().hex


def _ensure_log_dir() -> None:
    os.makedirs(config.LOG_DIR, exist_ok=True)


def log_request(trace_id: str, endpoint: str, text: str, latency_ms: float,
                outcome: str, extra: dict | None = None) -> None:
    """Append one JSON-Lines entry describing a handled request."""
    _ensure_log_dir()
    masked, _ = mask_pii(text)  # never write raw PII to disk
    entry = {
        "trace_id": trace_id,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "endpoint": endpoint,
        "latency_ms": round(latency_ms, 2),
        "outcome": outcome,
        "input": masked,
    }
    if extra:
        entry.update(extra)
    line = json.dumps(entry, ensure_ascii=False)
    with open(config.LOG_FILE, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line)  # also stream to console (ELK collectors tail stdout)


class Timer:
    """Context manager returning elapsed milliseconds via .ms."""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self._start) * 1000.0
        return False
