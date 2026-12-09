"""Redacted projection of Copilot SDK session events, for fixtures and live checks.

Keeps structure only: event types, enum-like fields (pattern, scope, phase, role,
status, verdict, outcome), whether IDs are present (as aliases local to one
capture), chunk positions, tool-request counts and text lengths. Never content,
arguments, tokens, real IDs, session or account data, or paths.
"""
import json
import re

# Enum-like values are kept when they look like one; anything else is 'other'.
WORD = re.compile(r"[a-z][a-z0-9_]{0,39}")
MODEL = re.compile(r"[a-z][a-z0-9.\-]{0,39}")
HANDOFF_TAG = "<fusion_handoff>"
ENUMS = ("pattern", "conversationScope", "phaseKind", "role", "status", "verdict", "outcome", "phase", "reason")


def _enum(value, pattern=WORD):
    if value is None:
        return None
    return value if isinstance(value, str) and pattern.fullmatch(value) else "other"


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


class Projector:
    """Projects events for one capture; ID aliases (``id1``, ...) are local to it."""

    def __init__(self, tool_names=()):
        self.tool_names = frozenset(tool_names)
        self.aliases = {}

    def alias(self, value):
        if value is None or value == "":
            return None
        return self.aliases.setdefault(str(value), f"id{len(self.aliases) + 1}")

    def project(self, event):
        kind = event.get("type")
        data = event.get("data") or {}
        fusion = data.get("fusion") if isinstance(data.get("fusion"), dict) else {}
        row: dict = {"type": _enum(kind, re.compile(r"[a-z_][a-z0-9_.]{0,63}"))}
        if event.get("agentId") is not None or data.get("agentId") is not None:
            row["agent"] = True
        for key in ENUMS:
            if (value := data.get(key, fusion.get(key))) is not None:
                row[key] = _enum(value)
        for key in ("model", "primaryModel", "followUpModel", "targetModel", "chosenModel", "fallbackModel"):
            if isinstance(data.get(key), str):
                row[key] = _enum(data[key], MODEL)
        for key in ("fusionId", "commitId", "phaseId", "sourcePhaseId", "targetPhaseId", "apiCallId",
                    "messageId", "requestId", "toolCallId"):
            if (value := data.get(key, fusion.get(key))) is not None:
                row[key] = self.alias(value)
        for key in ("chunkIndex", "chunkCount", "currentTokens"):
            if type(data.get(key)) is int:
                row[key] = data[key]
        if isinstance(data.get("phasePlan"), list):
            row["phasePlan"] = [{k: _enum(p.get(k)) for k in ("kind", "role", "scope") if p.get(k) is not None}
                                | ({"conditional": p["conditional"]} if isinstance(p.get("conditional"), bool)
                                   else {})
                                for p in data["phasePlan"] if isinstance(p, dict)]
        if isinstance(data.get("toolRequests"), list):
            row["toolRequests"] = len(data["toolRequests"])
        if isinstance(data.get("content"), str):
            row["contentLength"] = len(data["content"])
        if isinstance(data.get("deltaContent"), str):
            row["deltaLength"] = len(data["deltaContent"])
        if kind == "external_tool.requested":
            name = data.get("toolName")
            row["toolName"] = name if name in self.tool_names else "other"
            row["hasHandler"] = data.get("hasHandler")
        if isinstance(data.get("aborted"), bool):
            row["aborted"] = data["aborted"]
        if kind == "model.messages_snapshot":
            row["dataKeys"] = sorted(k for k in data if isinstance(k, str) and WORD.fullmatch(k))
            for value in data.values():
                if isinstance(value, list) and value and all(isinstance(m, dict) for m in value):
                    row["messages"] = [{"role": _enum(m.get("role")),
                                        "contentLength": sum(len(s) for s in _strings(m.get("content")))}
                                       for m in value]
                    break
        if any(HANDOFF_TAG in text for text in _strings(data)):
            row["handoffTag"] = True
        return row


DROPPED = frozenset({"assistant.streaming_delta"})  # content-free progress pings between real deltas


def collapse(rows):
    """Drop progress pings, then merge each run of consecutive deltas of one message
    into a single row with ``repeat`` and the summed lengths; order is kept."""
    out = []
    for row in rows:
        if row.get("type") in DROPPED:
            continue
        prev = out[-1] if out else None
        if (prev is not None and row.get("type", "").endswith("_delta") and prev.get("type") == row.get("type")
                and {k: v for k, v in prev.items() if k not in {"deltaLength", "repeat"}}
                == {k: v for k, v in row.items() if k != "deltaLength"}):
            prev["repeat"] = prev.get("repeat", 1) + 1
            if "deltaLength" in row:
                prev["deltaLength"] = prev.get("deltaLength", 0) + row["deltaLength"]
            continue
        out.append(dict(row))
    return out


def scrub_check(rows, secrets):
    """Return the secrets (raw IDs, markers, text) that appear anywhere in *rows*.

    Rows are saved as JSON, where a quote, newline, backslash or non-ASCII
    character is escaped, so each secret is searched for both raw and in the
    escaped forms ``json.dumps`` gives it (ASCII-only, as saved, and UTF-8).
    """
    blobs = (json.dumps(rows), json.dumps(rows, ensure_ascii=False))
    return [s for s in secrets if s and any(
        form in blob for blob in blobs for form in {s, json.dumps(s)[1:-1], json.dumps(s, ensure_ascii=False)[1:-1]})]
