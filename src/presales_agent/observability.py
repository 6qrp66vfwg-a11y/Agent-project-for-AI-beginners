from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS = Counter(
    "presales_agent_requests_total",
    "Number of solution requests",
    ["status", "provider"],
)
LATENCY = Histogram(
    "presales_agent_request_duration_seconds",
    "End-to-end solution generation latency",
    ["provider"],
)
RETRIEVAL_RESULTS = Histogram(
    "presales_agent_retrieval_results",
    "Number of knowledge chunks returned",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "trace_id"):
            payload["trace_id"] = record.trace_id
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())


class TraceRecorder:
    """Writes privacy-aware JSONL workflow traces for local inspection."""

    def __init__(
        self, trace_id: str, directory: Path, enabled: bool, include_content: bool
    ) -> None:
        self.trace_id = trace_id
        self.directory = directory
        self.enabled = enabled
        self.include_content = include_content
        self.started = time.perf_counter()
        self.events: list[dict[str, Any]] = []

    def event(self, node: str, **metadata: Any) -> None:
        if not self.enabled:
            return
        safe_metadata = (
            metadata
            if self.include_content
            else {
                key: value
                for key, value in metadata.items()
                if key not in {"prompt", "response", "customer_text", "context"}
            }
        )
        self.events.append(
            {
                "trace_id": self.trace_id,
                "timestamp": datetime.now(UTC).isoformat(),
                "elapsed_ms": round((time.perf_counter() - self.started) * 1_000, 2),
                "node": node,
                "metadata": safe_metadata,
            }
        )

    def flush(self) -> None:
        if not self.enabled:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{self.trace_id}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def prometheus_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
