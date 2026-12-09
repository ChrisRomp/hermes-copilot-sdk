"""Replay live captures of a Fusion staged commit after a rebuild-as-continuation.

The fixtures are redacted projections written by ``tests/test_live_fusion_staged.py``
(``COPILOT_SDK_CAPTURE``): a fusion-max tool turn whose hand-back rewrote history, so
the plugin rebuilt the session as a continuation that routed as a Cascade (primary,
judge reject, repair) and committed the repair's answer. Content is gone; each
message is rebuilt here as a distinct placeholder of its recorded length.
"""
import json
import logging
from pathlib import Path

import pytest

from copilot_sdk.output import Output
from fusion_capture import Projector, collapse, scrub_check

FIXTURES = Path(__file__).parent / "fixtures"
CAPTURES = {
    # One-chunk repair commit: final_answer only.
    "fusion-staged-continuation.jsonl": 1,
    # Two-chunk repair commit: an empty unphased chunk, then the final_answer chunk.
    "fusion-staged-continuation-chunked.jsonl": 2,
}
FUSION_KEYS = ("conversationScope", "commitId", "fusionId")
DATA_KEYS = ("pattern", "phasePlan", "fusionId", "commitId", "outcome", "conversationScope", "phaseKind",
             "role", "model", "phase", "apiCallId", "messageId", "chunkIndex", "chunkCount", "currentTokens",
             "primaryModel", "followUpModel", "fallbackModel", "chosenModel", "verdict")


def load(name):
    return [json.loads(line) for line in (FIXTURES / name).read_text().splitlines() if line.strip()]


def event(row, n):
    """Rebuild an SDK-shaped event from a projected row, with placeholder text."""
    data = {k: row[k] for k in DATA_KEYS if k in row}
    if row["type"] == "assistant.message":
        data["fusion"] = {k: data.pop(k) for k in FUSION_KEYS if k in data}
        data["content"] = (chr(ord("a") + n % 26) * row.get("contentLength", 0))
        data["toolRequests"] = [{"name": "ledger_lookup"}] * row.get("toolRequests", 0)
    elif row["type"] in {"assistant.message_delta", "assistant.reasoning_delta"}:
        data["deltaContent"] = "x" * row.get("deltaLength", 0)
    out = {"type": row["type"], "data": data}
    if row.get("agent"):
        out["agentId"] = "sub"
    return out


def segments(rows):
    """Split the capture into the requests Hermes made, with each one's event rows."""
    out = []
    for row in rows:
        if row["type"] == "_harness.request":
            out.append({"request": row, "rows": [], "response": None})
        elif row["type"] == "_harness.response":
            out[-1]["response"] = row
        elif out and "turn" in row:
            out[-1]["rows"].append(row)
    return out


def replay(rows, *, awaiting_route, has_tools):
    output, emitted = Output(awaiting_route), []
    for n, row in enumerate(rows):
        output.observe(event(row, n), lambda kind, text: emitted.append((kind, text)))
    answer, reasoning = output.answer(None, has_tools=has_tools,
                                      emit=lambda kind, text: emitted.append((kind, text)))
    return output, answer, reasoning, emitted


@pytest.mark.parametrize("name,chunks", CAPTURES.items())
def test_capture_shape(name, chunks):
    rows = load(name)
    header = rows[0]
    assert header["type"] == "_harness.capture" and header["continuationPattern"] == "cascade" and header["repair"]
    initial, cont = segments(rows)
    assert initial["request"]["kind"] == "initial" and cont["request"]["kind"] == "rewritten_handback"
    assert initial["response"]["finish"] == "tool_calls" and initial["response"]["toolCalls"] == 3
    assert {r["turn"] for r in initial["rows"]} == {"t1"} and {r["turn"] for r in cont["rows"]} == {"t2"}
    # The initial turn was routed Single and paused on three parallel tool calls.
    resolved = [r for r in initial["rows"] if r["type"] == "session.fusion_resolved"]
    assert [r["pattern"] for r in resolved] == ["single"]
    assert sum(r["type"] == "external_tool.requested" for r in initial["rows"]) == 3
    # The continuation re-routed as a Cascade: primary, review judge rejected, handoff, repair.
    plan = next(r for r in cont["rows"] if r["type"] == "session.fusion_resolved")
    assert plan["pattern"] == "cascade"
    assert [(p["kind"], p["scope"]) for p in plan["phasePlan"]] == [
        ("primary", "root"), ("judge", "review"), ("repair", "root")]
    phases = [(r["phaseKind"], r["conversationScope"]) for r in cont["rows"]
              if r["type"] == "assistant.fusion_phase_started"]
    assert phases == [("primary", "root"), ("judge", "review"), ("repair", "root")]
    assert any(r.get("verdict") == "reject" for r in cont["rows"])
    handoff = [r for r in cont["rows"] if r["type"] == "session.fusion_handoff"]
    assert len(handoff) == 1
    # No phase of the continuation asked for a tool again, and no request text carried
    # the repair handoff tag.
    assert not any(r["type"] == "external_tool.requested" for r in cont["rows"])
    assert not any(r.get("handoffTag") for r in rows)
    # The commit replays the repair's chunks under one commitId, which completion names.
    committed = [r for r in cont["rows"] if r["type"] == "assistant.message" and "commitId" in r]
    completed = [r for r in cont["rows"] if r["type"] == "session.fusion_completed"]
    assert len(committed) == chunks and len(completed) == 1 and completed[0]["outcome"] == "completed"
    assert {r["commitId"] for r in committed} == {completed[0]["commitId"]}
    assert {r["phaseKind"] for r in committed} == {"repair"} and {r["conversationScope"] for r in committed} == {"root"}
    assert len({r["apiCallId"] for r in committed}) == 1
    assert [r.get("chunkIndex", 0) for r in committed] == list(range(chunks))
    assert committed[-1]["phase"] == "final_answer" and committed[-1]["contentLength"] > 0
    assert all("phase" not in r and r["contentLength"] == 0 for r in committed[:-1])
    started = [r for r in cont["rows"] if r["type"] == "session.fusion_commit_started"]
    assert [r["commitId"] for r in started] == [completed[0]["commitId"]]


@pytest.mark.parametrize("name,chunks", CAPTURES.items())
def test_continuation_selects_committed_repair_answer(name, chunks, caplog):
    initial, cont = segments(load(name))
    caplog.set_level(logging.DEBUG, logger="copilot_sdk")
    # The initial Single turn pauses for its tools: reasoning may stream, no answer text.
    _out, answer, _reasoning, emitted = replay(initial["rows"], awaiting_route=True, has_tools=True)
    assert answer is None and not [kind for kind, _text in emitted if kind == "content"]
    # The rebuilt continuation has no route pending and stages the Cascade.
    output, answer, reasoning, emitted = replay(cont["rows"], awaiting_route=False, has_tools=False)
    assert output.mode == "staged" and output.pattern == "cascade"
    committed = [r for r in cont["rows"] if r["type"] == "assistant.message" and "commitId" in r]
    final = next(n for n, r in enumerate(cont["rows"]) if r is committed[-1])
    expected = event(committed[-1], final)["data"]["content"]
    assert answer == expected and len(answer) == cont["response"]["contentLength"]
    assert reasoning is None
    # The answer is emitted once, whole, and the primary's rejected draft never is.
    assert emitted == [("content", expected)]
    assert "unambiguous committed root answer" not in caplog.text
    assert "commit shape on 422" not in caplog.text


def test_projector_redacts_content_ids_and_paths():
    secrets = ["ghu_fixture_native", "real-session-0001", "fusion-guid-77", "commit-guid-88",
               "~/.hermes/sessions/x", "Please audit my ledger", "msg-guid-99", "call-guid-12"]
    raw = [
        {"type": "session.fusion_resolved", "id": "evt-1",
         "data": {"fusionId": "fusion-guid-77", "pattern": "cascade", "sessionId": "real-session-0001",
                  "phasePlan": [{"kind": "primary", "role": "solver", "scope": "root", "conditional": False,
                                 "prompt": "Please audit my ledger"}]}},
        {"type": "assistant.message", "id": "evt-2",
         "data": {"messageId": "msg-guid-99", "apiCallId": "call-guid-12", "content": "Please audit my ledger",
                  "phase": "final_answer", "chunkIndex": 1, "chunkCount": 2, "token": "ghu_fixture_native",
                  "fusion": {"commitId": "commit-guid-88", "fusionId": "fusion-guid-77",
                             "conversationScope": "root"}}},
        {"type": "system.message", "data": {"content": "<fusion_handoff>see ~/.hermes/sessions/x</fusion_handoff>",
                                            "role": "system"}},
        {"type": "assistant.message", "data": {"phase": "Please audit my ledger", "content": ""}},
    ]
    projector = Projector()
    rows = [projector.project(e) for e in raw]
    assert scrub_check(rows, secrets) == []
    text = json.dumps(rows)
    assert not any(s in text for s in secrets)
    assert rows[0]["pattern"] == "cascade" and rows[0]["fusionId"] == "id1"
    assert rows[1]["fusionId"] == "id1" and rows[1]["commitId"] != rows[1]["fusionId"]
    assert rows[1]["contentLength"] == len("Please audit my ledger") and rows[1]["phase"] == "final_answer"
    assert rows[1]["chunkIndex"] == 1 and rows[1]["chunkCount"] == 2
    assert rows[2].get("handoffTag") is True
    assert rows[3]["phase"] == "other"
    assert scrub_check([{"x": "ghu_fixture_native"}], secrets) == ["ghu_fixture_native"]


# Rows are saved as JSON, so a secret with a quote, newline, backslash or
# non-ASCII character appears escaped there; the guard must still find it.
@pytest.mark.parametrize("secret", [
    pytest.param('say "fixture secret" twice', id="quote"),
    pytest.param("fixture secret\nsecond line", id="newline"),
    pytest.param("fixture\tsecret", id="tab"),
    pytest.param("C:\\fixture\\secret", id="backslash"),
    pytest.param("fixture secret café", id="non-ascii"),
    pytest.param("fixture secret 😀", id="astral"),
])
def test_scrub_check_finds_secrets_that_json_escapes(secret):
    rows = [{"type": "x", "note": "prefix " + secret + " suffix"}]
    saved = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)  # as _write_capture saves them
    assert secret not in saved  # only the escaped form is there, which a raw search misses
    assert scrub_check(rows, [secret]) == [secret]
    assert scrub_check([{"type": "x"}], [secret]) == []


def test_collapse_merges_delta_runs_only():
    rows = [{"type": "assistant.message_delta", "messageId": "id1", "deltaLength": 3},
            {"type": "assistant.message_delta", "messageId": "id1", "deltaLength": 4},
            {"type": "assistant.message_delta", "messageId": "id2", "deltaLength": 5},
            {"type": "assistant.message", "messageId": "id2", "contentLength": 5},
            {"type": "assistant.streaming_delta"}]
    out = collapse(rows)
    assert [r["type"] for r in out] == ["assistant.message_delta", "assistant.message_delta", "assistant.message"]
    assert out[0]["deltaLength"] == 7 and out[0]["repeat"] == 2
    assert out[1]["deltaLength"] == 5 and "repeat" not in out[1]
