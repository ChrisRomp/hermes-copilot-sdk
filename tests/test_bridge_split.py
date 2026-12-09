"""Hand-back after Hermes splits a bundled tool_call bridge call (split_bridge_handback)."""
from copy import deepcopy
from dataclasses import replace
import json
import logging
import re

import pytest

from copilot_sdk.auth import SessionCredential
from copilot_sdk.errors import CopilotError
from copilot_sdk.reconcile import canonical

from test_handback import COMPACTED_HEAD, CONFIG, CRED, FIXTURES, ROTATED, USER, event, make_registry, run

SPLIT = json.loads((FIXTURES / "bridge-split.json").read_text())
ENTRIES = SPLIT["paused"]["arguments"]["calls"]
THIRD = {"name": "read_file", "arguments": {"path": "<path>"}}
BRIDGE = ("tool_call",)
FINAL = [event("assistant.message", content="after split"), event("session.idle")]


def _round(*calls):
    """One SDK tool round: the declaration, then a live external request per call."""
    requests = [{"toolCallId": cid, "name": name, "arguments": args} for cid, _, name, args in calls]
    return [event("assistant.message", toolRequests=requests, content=""),
            *(event("external_tool.requested", toolCallId=cid, requestId=rid, toolName=name,
                    hasHandler=False, arguments=args) for cid, rid, name, args in calls)]


async def _paused(entries=ENTRIES, *, sibling=False, name="tool_call", after=(FINAL,)):
    paused = SPLIT["paused"]
    calls = [(paused["toolCallId"], paused["requestId"], name, {"calls": entries})]
    tools = (name,)
    if sibling:
        calls.append(("id3", "id4", "fixture_lookup", {"slot": 1}))
        tools += ("fixture_lookup",)
    reg, wire = make_registry(_round(*calls), *after)
    response = await run(reg, tools=tools)
    assert response.choices[0].finish_reason == "tool_calls"
    assert len(response.choices[0].message.tool_calls) == len(calls)  # the pause knows one bundled call
    return reg, wire, tools, response


def _hermes_split(response):
    """Apply Hermes's own split (turn_tool_round.py) to the paused turn and
    return what Hermes persists and hands back: the assistant row and one
    tool row per piece, as canonical rows."""
    from agent.tool_call_batches import expand_local_tool_batches

    message = response.choices[0].message
    calls = expand_local_tool_batches(deepcopy(message.tool_calls))
    assistant = canonical({"role": "assistant", "content": message.content, "tool_calls": [
        {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
        for c in calls]})
    results = SPLIT["results"] + [f"<result-{n}>" for n in range(len(SPLIT["results"]) + 1, len(calls) + 1)]
    return assistant, [{"role": "tool", "tool_call_id": c["id"], "content": text}
                       for c, text in zip(assistant["tool_calls"], results)]


@pytest.mark.asyncio
async def test_fixture_matches_hermes_split():
    reg, wire, tools, response = await _paused(after=())
    parent = response.choices[0].message.tool_calls[0].id
    assistant, replies = _hermes_split(response)
    assert len(assistant["tool_calls"]) == len(SPLIT["persisted"]) == len(replies)
    for piece, shape in zip(assistant["tool_calls"], SPLIT["persisted"]):
        assert piece["id"] == parent if shape["id"] == "parent" else re.fullmatch(shape["id"], piece["id"])
        assert piece["function"]["name"] == shape["name"]
        assert json.loads(piece["function"]["arguments"]) == {"calls": [ENTRIES[shape["entry"]]]}


@pytest.mark.asyncio
@pytest.mark.parametrize("entries,sibling", [(ENTRIES, False), ([*ENTRIES, THIRD], False), (ENTRIES, True)],
                         ids=["two", "three", "two_with_sibling"])
async def test_split_handback_rebuilds_with_results_as_history(entries, sibling, caplog):
    nxt = [event("assistant.message", content="next turn"), event("session.idle")]
    reg, wire, tools, response = await _paused(entries, sibling=sibling, after=(FINAL, nxt))
    first = next(p for n, p in wire.calls if n == "create")["session_id"]
    assistant, replies = _hermes_split(response)
    assert len(replies) == len(entries) + sibling
    with caplog.at_level(logging.INFO, logger="copilot_sdk.registry"):
        done = await run(reg, [USER, assistant, *reversed(replies)], tools=tools)
    assert done.choices[0].message.content == "after split"
    assert "split_bridge_batch" in caplog.text
    assert not wire.replies  # the stale pause gets nothing, and nothing is re-dispatched
    assert [n for n, _ in wire.calls].count("create") == 2 and ("abort", first) in wire.calls
    imported = [p for n, p in wire.calls if n == "session.history.importConversation"][-1]
    completes = [row for row in imported["events"] if row["type"] == "tool.execution_complete"]
    assert len(completes) == len(replies)
    assert wire.calls[-1][0] == "session.sendMessages" and wire.calls[-1][1]["messages"] == []
    state = reg.sessions["sid"]
    assert not state.pending and not state.dirty
    # The rebuilt session saw Hermes's split history, so the next user turn appends in place.
    after = canonical(done.choices[0].message.model_dump(exclude_none=True))
    nxt_done = await run(reg, [USER, assistant, *reversed(replies), after, {"role": "user", "content": "next"}],
                         tools=tools)
    assert nxt_done.choices[0].message.content == "next turn"
    assert [n for n, _ in wire.calls].count("create") == 2 and not wire.replies


@pytest.mark.asyncio
@pytest.mark.parametrize("compressed,refreshed", [(True, False), (False, True), (True, True)],
                         ids=["compressed", "token_refresh", "both"])
async def test_split_composes_with_compression_and_token_refresh(compressed, refreshed):
    reg, wire, tools, response = await _paused()
    assistant, replies = _hermes_split(response)
    head = COMPACTED_HEAD if compressed else [USER]
    cred = ROTATED if refreshed else CRED
    config = replace(CONFIG, fingerprint=cred.fingerprint)
    done = await run(reg, [*head, assistant, *replies], config=config, cred=cred, tools=tools)
    assert done.choices[0].message.content == "after split"
    assert not wire.replies
    creates = [p for n, p in wire.calls if n == "create"]
    assert len(creates) == 2 and creates[-1]["github"]["token"] == cred.token
    imported = [p for n, p in wire.calls if n == "session.history.importConversation"][-1]
    kinds = [row["type"] for row in imported["events"]]
    assert kinds[-2:] == ["tool.execution_complete"] * 2
    assert kinds.count("user.message") == (2 if compressed else 1)
    assert reg.sessions["sid"].config.fingerprint == cred.fingerprint


def _piece(call_id, entry):
    return {"id": call_id, "type": "function",
            "function": {"name": "tool_call", "arguments": json.dumps({"calls": [entry]})}}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["changed_args", "extra_call", "missing_result", "extra_result", "reordered",
                                  "parent_id_moved", "reused_id", "changed_content", "unknown_result"])
async def test_inconsistent_split_still_fails_closed(case):
    reg, wire, tools, response = await _paused()
    assistant, replies = _hermes_split(response)
    calls = assistant["tool_calls"]
    head, config = [USER], CONFIG
    if case == "changed_args":
        calls[1] = canonical({"role": "assistant", "tool_calls": [_piece(calls[1]["id"], THIRD)]})["tool_calls"][0]
    elif case == "extra_call":
        calls.append(canonical({"role": "assistant", "tool_calls": [_piece("call_0123456789ab", THIRD)]})
                     ["tool_calls"][0])
        replies.append({"role": "tool", "tool_call_id": "call_0123456789ab", "content": "<extra>"})
    elif case == "missing_result":
        replies.pop()
    elif case == "extra_result":
        replies.append(dict(replies[-1]))
    elif case == "reordered":
        calls.reverse()
    elif case == "parent_id_moved":
        calls[0], calls[1] = dict(calls[0], id=calls[1]["id"]), dict(calls[1], id=calls[0]["id"])
    elif case == "reused_id":
        # The new piece's ID already belongs to an earlier call in the transcript.
        old = calls[1]["id"]
        head = [USER, canonical({"role": "assistant", "content": "", "tool_calls": [_piece(old, THIRD)]}),
                {"role": "tool", "tool_call_id": old, "content": "earlier"}, USER]
    elif case == "changed_content":
        assistant["content"] = "rewritten"
    else:
        replies[-1] = dict(replies[-1], tool_call_id="unknown")
    with pytest.raises(CopilotError, match="do not match a live SDK pause") as caught:
        await run(reg, [*head, assistant, *replies], config=config, tools=tools)
    assert caught.value.code == "copilot_tool_state_lost"
    if case in {"changed_args", "extra_call", "missing_result", "reordered", "changed_content"}:
        assert "Hermes split a bundled tool_call" in str(caught.value)
    assert not wire.replies
    assert [n for n, _ in wire.calls].count("create") == 1  # no rebuild, no re-dispatch


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["model", "tools"])
async def test_split_under_another_model_or_tool_set_rebuilds(change):
    # Hermes's fallback model (or a changed tool set) re-sends the split batch:
    # the executed results are imported under the new settings; nothing is
    # handed back to the stale pause and no tool runs again.
    reg, wire, tools, response = await _paused()
    assistant, replies = _hermes_split(response)
    config = replace(CONFIG, model=("other", None)) if change == "model" else replace(CONFIG, tools="other tools")
    done = await run(reg, [USER, assistant, *replies], config=config, tools=tools)
    assert done.choices[0].message.content == "after split" and not wire.replies
    creates = [p for n, p in wire.calls if n == "create"]
    assert len(creates) == 2 and creates[-1]["model"] == config.model[0]
    imported = [p for n, p in wire.calls if n == "session.history.importConversation"][-1]
    assert len([row for row in imported["events"] if row["type"] == "tool.execution_complete"]) == len(replies)
    assert wire.calls[-1][0] == "session.sendMessages" and wire.calls[-1][1]["messages"] == []


@pytest.mark.asyncio
async def test_split_with_sign_in_change_fails_closed():
    reg, wire, tools, response = await _paused()
    assistant, replies = _hermes_split(response)
    other = SessionCredential("other", "account-b")
    with pytest.raises(CopilotError, match="sign-in changed"):
        await run(reg, [USER, assistant, *replies], config=replace(CONFIG, fingerprint=other.fingerprint),
                  cred=other, tools=tools)
    assert not wire.replies and [n for n, _ in wire.calls].count("create") == 1


@pytest.mark.asyncio
async def test_split_of_a_non_bridge_call_fails_closed():
    # Only Hermes's tool_call bridge is ever split; the same shape on another tool is not a split.
    reg, wire, tools, response = await _paused(name="bundle")
    call = canonical(response.choices[0].message.model_dump(exclude_none=True))["tool_calls"][0]
    pieces = [dict(_piece(call["id"], ENTRIES[0]), function={"name": "bundle", "arguments": json.dumps(
        {"calls": [ENTRIES[0]]})}), dict(_piece("call_0123456789ab", ENTRIES[1]), function={
            "name": "bundle", "arguments": json.dumps({"calls": [ENTRIES[1]]})})]
    assistant = canonical({"role": "assistant", "content": "", "tool_calls": pieces})
    replies = [{"role": "tool", "tool_call_id": p["id"], "content": "ok"} for p in pieces]
    with pytest.raises(CopilotError, match="do not match a live SDK pause"):
        await run(reg, [USER, assistant, *replies], tools=tools)
    assert not wire.replies and [n for n, _ in wire.calls].count("create") == 1


@pytest.mark.asyncio
async def test_unsplit_bundled_call_still_hands_back_live():
    # Hermes leaves a bundle intact (e.g. connector-only): the live pause gets one reply.
    reg, wire, tools, response = await _paused()
    assistant = canonical(response.choices[0].message.model_dump(exclude_none=True))
    reply = {"role": "tool", "tool_call_id": assistant["tool_calls"][0]["id"], "content": "combined"}
    done = await run(reg, [USER, assistant, reply], tools=tools)
    assert done.choices[0].message.content == "after split"
    assert [r["requestId"] for r in wire.replies] == [SPLIT["paused"]["requestId"]]
    assert [n for n, _ in wire.calls].count("create") == 1
