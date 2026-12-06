"""Privacy-conscious local telemetry for live RAG requests.

Only operational metadata is stored. Raw questions, answers, and webpage text
are deliberately excluded from the event log.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path


def _log_path():
    return Path(os.getenv("RAG_METRICS_PATH", "logs/rag_events.jsonl"))


def record_rag_event(
    *,
    status,
    total_ms,
    query_rewrite_ms=None,
    retrieval_ms=None,
    generation_ms=None,
    retrieved_chunks=0,
    source_count=0,
    error_type=None,
):
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "rag_request",
        "status": status,
        "total_ms": round(total_ms, 2),
        "query_rewrite_ms": round(query_rewrite_ms, 2) if query_rewrite_ms is not None else None,
        "retrieval_ms": round(retrieval_ms, 2) if retrieval_ms is not None else None,
        "generation_ms": round(generation_ms, 2) if generation_ms is not None else None,
        "retrieved_chunks": int(retrieved_chunks),
        "source_count": int(source_count),
        "error_type": error_type,
    }
    try:
        path = _log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event) + "\n")
    except OSError:
        # Monitoring must never break the user-facing chat request.
        pass
