"""
Append-only response cache.

A panel run is a few thousand paid API calls. Losing them to a crash at 90%,
or re-spending them because you wanted to re-render the report, is the main
practical failure mode of this kind of tool. So every response is written to
a JSONL file the moment it arrives, keyed by a content hash of the agent,
question, model, and persona prompt.

Append-only on purpose: a half-written line at the end of the file costs one
response, not the whole run. Bad lines are skipped on load and counted.
"""

from __future__ import annotations

import json
import os
from typing import Iterator, Optional

from .models import AgentResponse, ParseStatus


class ResponseCache:
    """
    JSONL-backed store of prior responses.

    Usage:
        cache = ResponseCache("runs/panel.cache.jsonl")
        hit = cache.get(key)
        if hit is None:
            ...
            cache.put(key, response)
    """

    def __init__(self, path: Optional[str], enabled: bool = True):
        self.path = path
        self.enabled = enabled and bool(path)
        self._entries: dict[str, dict] = {}
        self._handle = None
        self.corrupt_lines = 0

        if self.enabled:
            self._load()

    # ── loading ────────────────────────────────────────────────────────
    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    key = record["key"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    self.corrupt_lines += 1
                    continue
                # Later writes win, so a re-run after a prompt change that
                # produced the same key still reflects the newest answer.
                self._entries[key] = record

    # ── access ─────────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def get(self, key: str) -> Optional[AgentResponse]:
        record = self._entries.get(key)
        if record is None:
            return None
        try:
            return AgentResponse(
                agent_id=record["agent_id"],
                question_id=record["question_id"],
                raw_response=record.get("raw_response", ""),
                choice=record.get("choice"),
                parse_status=ParseStatus(record.get("parse_status", "ok")),
                input_tokens=record.get("input_tokens", 0),
                output_tokens=record.get("output_tokens", 0),
                latency_ms=record.get("latency_ms", 0.0),
                cached=True,
                error=record.get("error", ""),
            )
        except (KeyError, ValueError):
            self.corrupt_lines += 1
            return None

    def put(self, key: str, response: AgentResponse) -> None:
        record = {"key": key, **response.to_dict()}
        record["cached"] = False        # store what was actually fetched
        self._entries[key] = record

        if not self.enabled or not self.path:
            return

        if self._handle is None:
            parent = os.path.dirname(os.path.abspath(self.path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._handle = open(self.path, "a", encoding="utf-8")

        self._handle.write(json.dumps(record) + "\n")
        self._handle.flush()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "ResponseCache":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def records(self) -> Iterator[dict]:
        yield from self._entries.values()
