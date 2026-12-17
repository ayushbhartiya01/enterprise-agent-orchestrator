import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    """Rough blended USD estimate (default ~$0.59/M input, $0.79/M output for Llama-3.3-70B)."""
    cost = (prompt_tokens / 1_000_000) * 0.59 + (completion_tokens / 1_000_000) * 0.79
    return round(cost, 6)


@dataclass
class SpanRecord:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    status: str
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @staticmethod
    def new_span_id() -> str:
        return uuid.uuid4().hex[:16]


class TraceCollector:
    """Lightweight OpenTelemetry-style span recorder writing JSONL traces."""

    def __init__(self, trace_path: str | Path = ".data/traces.jsonl") -> None:
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, span: SpanRecord) -> None:
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(span), default=str) + "\n")

    def read_trace(self, trace_id: str) -> list[dict[str, Any]]:
        if not self.trace_path.exists():
            return []
        spans: list[dict[str, Any]] = []
        with self.trace_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("trace_id") == trace_id:
                    spans.append(record)
        return spans
