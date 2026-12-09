"""Opt-in live check: a staged Fusion commit after a rebuild-as-continuation.

Billable: every attempt runs a Fusion turn with tool rounds (default fusion-max,
up to three attempts). Skipped unless COPILOT_SDK_LIVE=1; never run in CI. Run it
through the dev harness (see CONTRIBUTING.md):

    COPILOT_SDK_LIVE=1 scripts/dev-harness.sh live fusion-staged

During the first tool pause the test rewrites the conversation's history, as
Hermes context compression does, then hands back the executed results. The
plugin must rebuild the SDK session with those results as history and continue
(no tool re-dispatch), and the turn must end with a text answer (no 422).

COPILOT_SDK_CAPTURE=<file> writes a redacted projection of the selected
attempt's events (structure only, see tests/fusion_capture.py) for use as a
fixture. COPILOT_SDK_LIVE_FUSION_MODEL (default fusion-max) and
COPILOT_SDK_LIVE_ATTEMPTS (1-3, default 3) tune the run.
"""
import json
import logging
import os
from decimal import Decimal
from pathlib import Path
import time
from uuid import uuid4

import pytest

from fusion_capture import HANDOFF_TAG, Projector, collapse, scrub_check

pytestmark = pytest.mark.skipif(os.environ.get("COPILOT_SDK_LIVE") != "1", reason="opt-in billable Copilot calls")

MODEL = os.environ.get("COPILOT_SDK_LIVE_FUSION_MODEL") or "fusion-max"
ATTEMPTS = max(1, min(3, int(os.environ.get("COPILOT_SDK_LIVE_ATTEMPTS") or 3)))
MAX_ROUNDS = 8
TOOLS = [{"type": "function", "function": {
    "name": "ledger_lookup",
    "description": "Return the ledger entries (opening balance, debits and credits) for one account.",
    "parameters": {"type": "object", "properties": {"account": {"type": "string"}},
                   "required": ["account"], "additionalProperties": False}}}]
ACCOUNTS = ("A1", "A2", "A3")


def ledger(account, ref):
    # Deliberately fiddly: a reversal, a same-day duplicate and a threshold edge.
    rows = {
        "A1": [("opening", 1200), ("debit", -480), ("credit", 75), ("debit", -480), ("reversal", 480)],
        "A2": [("opening", 900), ("debit", -361), ("credit", 40), ("debit", -15)],
        "A3": [("opening", 2500), ("debit", -1000), ("credit", 1000), ("debit", -1001)],
    }[account]
    return json.dumps({"account": account, "currency": "EUR", "ref": ref,
                       "entries": [{"seq": n, "kind": kind, "amount": amount} for n, (kind, amount) in enumerate(rows)]})


class Recorder:
    """Keeps the raw events in memory only (never printed or written)."""

    def __init__(self):
        self.rows = []
        self.turns = {}

    def event(self, turn, event):
        self.rows.append(("event", self.turns.setdefault(id(turn), f"t{len(self.turns) + 1}"),
                          turn.generation, event))

    def mark(self, **row):
        self.rows.append(("mark", None, None, row))

    def turn_events(self, alias):
        return [e for kind, t, _g, e in self.rows if kind == "event" and t == alias]


@pytest.fixture
def recorder(monkeypatch):
    from copilot_sdk import turn as turn_module

    rec = Recorder()
    original = turn_module.Turn.observe

    def observe(self, event):
        rec.event(self, event)
        return original(self, event)

    monkeypatch.setattr(turn_module.Turn, "observe", observe)
    return rec


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _raw_secrets(rec, extra):
    ids, texts = set(extra), set()
    for kind, _t, _g, event in rec.rows:
        if kind != "event":
            continue
        data = event.get("data") or {}
        fusion = data.get("fusion") or {}
        for key in ("fusionId", "commitId", "phaseId", "sourcePhaseId", "targetPhaseId", "apiCallId",
                    "messageId", "requestId", "toolCallId", "interactionId", "turnId", "sessionId"):
            for value in (data.get(key), fusion.get(key)):
                if isinstance(value, str) and len(value) >= 4:
                    ids.add(value)
        for key in ("id", "parentId"):
            if isinstance(event.get(key), str):
                ids.add(event[key])
        for key in ("content", "deltaContent", "transformedContent", "reasoningText", "arguments"):
            for text in _strings(data.get(key)):
                if len(text.strip()) >= 16:
                    texts.add(text.strip()[:40])
    return ids, texts


def _persisted(home, since, fusion_ids):
    """Structure of the persisted SDK event logs touched by this attempt: counts only."""
    rows = []
    for path in sorted((home / "copilot-sdk").glob("**/session-state/*/events.jsonl")):
        if path.stat().st_mtime < since:
            continue
        lines = path.read_text(errors="replace").splitlines()
        types = []
        for line in lines:
            try:
                types.append(json.loads(line).get("type"))
            except ValueError:
                types.append(None)
        repair = next((i for i, line in enumerate(lines) if '"phaseKind":"repair"' in line.replace(" ", "")
                       and types[i] == "assistant.fusion_phase_started"), None)
        tagged = [i for i, line in enumerate(lines) if HANDOFF_TAG in line or "\\u003cfusion_handoff\\u003e" in line]
        after = None
        if repair is not None:
            nxt = next((i for i in range(repair + 1, len(lines))
                        if types[i] in {"assistant.message", "external_tool.requested", "assistant.usage"}), len(lines))
            after = {"types_between": [t for t in types[repair + 1:nxt]],
                     "handoff_tag_before_first_output": any(repair < i < nxt for i in tagged)}
        rows.append({"continuation": any(f in "\n".join(lines) for f in fusion_ids),
                     "events": len(lines), "handoff_tag_lines": len(tagged),
                     "fusion_handoff_events": types.count("session.fusion_handoff"),
                     "repair_phase": repair is not None, "repair_first_request": after})
    return rows


def _attempt(client, profile, rec, caplog, home):
    started = time.time()
    case = f"CASE-{uuid4().hex[:10]}"
    refs = {a: f"LEDGER-{uuid4().hex[:10]}" for a in ACCOUNTS}
    summary_marker = f"SUMMARY-{uuid4().hex[:10]}"
    system = {"role": "system", "content": "You are a meticulous financial auditor. Use tools for every fact."}
    earlier = [{"role": "user", "content": "Earlier we agreed amounts are EUR and a reversal cancels one debit."},
               {"role": "assistant", "content": "Agreed: EUR amounts; a reversal cancels exactly one earlier debit."}]
    prompt = {"role": "user", "content": (
        f"Audit case {case}. Call ledger_lookup once for each of the accounts {', '.join(ACCOUNTS)} (you may call "
        "them in parallel). Then, for each account: compute the closing balance; list every debit whose absolute "
        "amount exceeds 40% of the opening balance, after cancelling reversed debits; and say whether the account "
        "ever goes negative in sequence order. Double-check the arithmetic and the 40% threshold edges. End with "
        "one line 'REFS:' followed by the three ledger ref values.")}
    summary = [{"role": "user", "content": f"[Context summary {summary_marker}] Earlier: amounts are EUR; a "
                                           "reversal cancels exactly one earlier debit."},
               {"role": "assistant", "content": "Noted."}]
    extra = {"_copilot_sdk": {"session_id": f"live-fusion-staged-{uuid4().hex[:12]}"}}
    cost, statuses, calls, executed = Decimal(0), [], [], []

    def send(messages, kind):
        nonlocal cost
        rec.mark(type="_harness.request", kind=kind, messages=len(messages))
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS, extra_body=extra)
        usage_cost = profile.get_usage_cost(MODEL, response.usage)
        statuses.append(usage_cost.status)
        if usage_cost.amount_usd is not None:
            cost += usage_cost.amount_usd
        choice = response.choices[0]
        tool_calls = choice.message.tool_calls or []
        rec.mark(type="_harness.response", finish=choice.finish_reason, toolCalls=len(tool_calls),
                 contentLength=len(choice.message.content or ""))
        return choice

    def run_tools(choice):
        rows = []
        for call in choice.message.tool_calls:
            assert call.id not in {c.id for c in calls}, "a tool call was surfaced twice"
            calls.append(call)
            args = json.loads(call.function.arguments)
            assert call.function.name == "ledger_lookup" and args.get("account") in refs
            executed.append((call.function.name, args["account"]))
            rows.append({"role": "tool", "tool_call_id": call.id, "content": ledger(args["account"], refs[args["account"]])})
        return rows

    head = [system, *earlier, prompt]
    choice = send(head, "initial")
    if choice.finish_reason != "tool_calls":
        return {"exercised": False, "why": "no tool pause on the first request", "cost": cost, "statuses": statuses}
    assistant = choice.message.model_dump(exclude_none=True)
    results = run_tools(choice)
    # Compression-style rewrite between the tool batch and its results.
    messages = [system, *summary, prompt, assistant, *results]
    choice = send(messages, "rewritten_handback")
    rounds = 0
    while choice.finish_reason == "tool_calls":
        rounds += 1
        assert rounds <= MAX_ROUNDS, "too many tool rounds"
        messages = [*messages, choice.message.model_dump(exclude_none=True), *run_tools(choice)]
        choice = send(messages, "handback")
    answer = choice.message.content or ""
    assert choice.finish_reason == "stop" and answer.strip(), "the turn ended without a text answer"
    assert not choice.message.tool_calls

    plugin_logs = [r for r in caplog.records if r.name.startswith("copilot_sdk")]
    text = "\n".join(r.getMessage() for r in plugin_logs)
    assert "history was rewritten during a tool pause" in text, "the rewrite did not rebuild as a continuation"
    assert "unambiguous committed root answer" not in text and "commit shape on 422" not in text
    ids, raw_texts = _raw_secrets(rec, ())
    leaks = [s for s in (case, summary_marker, *refs.values(), answer[:40], prompt["content"][:40], *raw_texts)
             if s and s in text]
    assert not leaks, f"plugin logs carry content ({len(leaks)} matches)"

    # Turns: t1 = the routed first request, the rest = the rebuilt continuation.
    turns = sorted({t for kind, t, _g, _e in rec.rows if kind == "event"})
    cont = turns[-1]
    cont_events = rec.turn_events(cont)
    root = [e for e in cont_events if e.get("agentId") is None and (e.get("data") or {}).get("agentId") is None]
    pattern = next(((e["data"] or {}).get("pattern") for e in root if e["type"] == "session.fusion_resolved"), None)
    kinds = [(e.get("data") or {}).get("phaseKind") for e in root if e["type"] == "assistant.fusion_phase_started"]
    committed = [e for e in root if e["type"] == "assistant.message"
                 and ((e["data"].get("fusion") or {}).get("commitId"))]
    completed = [e for e in root if e["type"] == "session.fusion_completed"]
    requested = [e for e in cont_events if e["type"] == "external_tool.requested"]
    fusion_ids = {(e.get("data") or {}).get("fusionId") for e in root if e["type"] == "session.fusion_resolved"} - {None}
    # Every Hermes tool call came from a live external request, once: nothing from the commit replay.
    all_requests = [e for kind, _t, _g, e in rec.rows if kind == "event" and e.get("type") == "external_tool.requested"]
    assert len(calls) == len({(e["data"] or {}).get("requestId") for e in all_requests})
    repeats = len(executed) - len(set(executed))
    # What each continuation phase's model request carried (booleans only), from the
    # runtime's request snapshots: the user prompt, the executed tool results, the
    # compression summary and the repair handoff tag.
    snapshots, phase = [], None
    for e in cont_events:
        data = e.get("data") or {}
        if e.get("type") == "assistant.fusion_phase_started":
            phase = data.get("phaseKind")
        elif e.get("type") == "model.messages_snapshot":
            blob = "\n".join(_strings(data))
            snapshots.append({"phase": phase, "prompt": case in blob, "tool_results": any(r in blob for r in refs.values()),
                              "summary": summary_marker in blob, "handoff_tag": HANDOFF_TAG in blob})
    result = {
        "exercised": True, "turns": len(turns), "continuation_pattern": pattern, "phase_kinds": kinds,
        "initial_pattern": next(((e.get("data") or {}).get("pattern") for e in rec.turn_events(turns[0])
                                 if e.get("type") == "session.fusion_resolved"), None),
        "fusion_handoff_events": sum(e["type"] == "session.fusion_handoff" for e in root),
        "repair": "repair" in kinds, "staged": pattern in {"cascade", "critique"},
        "committed_root_messages": len(committed),
        "committed_with_tools": sum(bool(e["data"].get("toolRequests")) for e in committed),
        "committed_phases": sorted({e["data"].get("phase") or "-" for e in committed}),
        "committed_api_call_ids": sum(bool(e["data"].get("apiCallId")) for e in committed),
        "committed_chunk_index": sum(type(e["data"].get("chunkIndex")) is int for e in committed),
        "completed_outcome": [(e.get("data") or {}).get("outcome") for e in completed],
        "tool_calls": len(calls), "repeated_tool_args": repeats, "continuation_requests": len(requested),
        "answer_length": len(answer), "handoff_tag_in_stream": any(
            HANDOFF_TAG in s for e in cont_events for s in _strings(e.get("data") or {})),
        "persisted": _persisted(home, started - 1, fusion_ids), "snapshots": snapshots,
        "cost": cost, "statuses": statuses,
    }
    if result["staged"]:
        assert committed and completed, "a staged continuation committed no root answer"
        assert completed[-1]["data"].get("outcome") == "completed"
    return result


def test_live_fusion_staged_commit_after_rebuild(recorder, caplog, monkeypatch):
    from copilot_sdk.profile import profile
    from copilot_sdk.runtime import _hermes_home

    caplog.set_level(logging.DEBUG)
    home = _hermes_home()
    client = profile.create_client()
    capture = os.environ.get("COPILOT_SDK_CAPTURE")
    outcomes, total = [], Decimal(0)
    for attempt in range(1, ATTEMPTS + 1):
        recorder.rows.clear()
        recorder.turns.clear()
        caplog.clear()
        try:
            result = _attempt(client, profile, recorder, caplog, home)
        except BaseException:
            if capture:  # keep the failing attempt's shape for diagnosis
                _write_capture(capture, list(recorder.rows), {"attempt": attempt, "failed": True}, home)
            raise
        total += result.pop("cost")
        result["attempt"] = attempt
        outcomes.append((result, list(recorder.rows)))
        print(json.dumps({k: v for k, v in result.items()}, default=str))
        if result.get("staged") and result.get("repair"):
            break
    print(f"{MODEL}: attempts={len(outcomes)} cost_usd={total} statuses="
          f"{sorted({s for r, _ in outcomes for s in r['statuses']})}")
    assert any(r["exercised"] for r, _ in outcomes), "no attempt reached a tool pause"
    if capture:
        chosen = next((o for o in outcomes if o[0].get("repair")), None) \
            or next((o for o in reversed(outcomes) if o[0].get("staged")), outcomes[-1])
        result, rows = chosen
        _write_capture(capture, rows, {"attempt": result["attempt"], "repair": result.get("repair"),
                                       "continuationPattern": result.get("continuation_pattern")}, home)


def _write_capture(path, rows, meta, home):
    projector = Projector(tool_names=("ledger_lookup",))
    lines = [{"type": "_harness.capture", "model": MODEL, "sdk": "2.0.9", **meta}]
    for kind, turn, _generation, event in rows:
        lines.append(event if kind == "mark" else {"turn": turn, **projector.project(event)})
    lines = collapse(lines)
    holder = Recorder()
    holder.rows = rows
    ids, texts = _raw_secrets(holder, ())
    leaks = scrub_check(lines, [*ids, *texts, str(home)])
    assert not leaks, f"capture would leak {len(leaks)} raw values"
    Path(path).write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines))
    print(f"capture: {len(lines)} rows")
