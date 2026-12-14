"""Replay M1's redacted event projections through the pinned SDK boundary."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace

import pytest
from agent.transports.chat_completions import ChatCompletionsTransport
try:  # Hermes v1.0.x
    from tools.context import set_interrupt
except ImportError:  # Hermes v0.23.2
    from tools.interrupt import set_interrupt

from copilot_sdk.auth import SessionCredential
from copilot_sdk.errors import CopilotError, classify
from copilot_sdk.facade import _Ticket
from copilot_sdk.profile import profile
from copilot_sdk.reconcile import Action, canonical, reconcile
from copilot_sdk.registry import Config, Live, Registry, _empty_stop_shape, empty_stop_retry
from copilot_sdk.sdk_compat import SDKAdapter, _history_events, _tool_options

FIXTURES = Path(__file__).resolve().parent / "fixtures"
USER = {"role": "user", "content": "Use the fixture"}
# A native sign-in: pool row, then (client ID, grant_id) as auth.grant_of reads them.
CRED = SessionCredential("offline", "account-a", grant=("test-client-id", "grant-1"))
CONFIG = Config(CRED.fingerprint, ("fixed", None), "system", "tools", None, True)


def event(kind, **data):
    return {"type": kind, "data": data}


def fixed(case):
    rows = json.loads((FIXTURES / "fixed-sdk-2.0.9.json").read_text())["probes"][case]["timeline"]
    live = {r["toolCallId"]: r["slot"] for r in rows if r.get("event") == "external_tool.requested"}
    # Place the denied sibling completion before hand-back, not after the
    # captured run's eager host reply; the production collector must await it.
    for row in rows:
        kind = row.get("event")
        if kind == "assistant.message":
            calls = [{"toolCallId": r["call"], "name": r["tool"], "arguments": {"slot": live.get(r["call"], 2)}}
                     for r in row["toolRequests"]]
            yield event(kind, toolRequests=calls, content="" if calls else "final")
        elif kind == "external_tool.requested":
            yield event(kind, toolCallId=row["toolCallId"], requestId=row["requestId"], toolName=row["tool"],
                        hasHandler=False, arguments={"slot": row["slot"]})
        elif kind in {"tool.execution_complete", "session.idle"}:
            yield event(kind, **{k: v for k, v in row.items() if k != "event"})


def fusion():
    rows = json.loads((FIXTURES / "fusion.json").read_text())["cases"]["high-complex"]
    for row in rows:
        kind = row["type"]
        if kind in {"assistant.message", "session.fusion_resolved", "assistant.fusion_phase_started", "assistant.fusion_phase_completed",
                    "external_tool.requested", "tool.execution_complete", "session.fusion_completed", "session.idle"}:
            yield event(kind, **{**row, "hasHandler": False, "content": (
                "committed" if (row.get("fusion") or {}).get("commitId") else "draft") if row.get("hasContent") else ""})


def schema(name):
    return {"name": name, "description": "Fixture", "parameters": {"type": "object"}}


class FakeWire:
    _transport_closed = False
    notification_handler = None

    def __init__(self, *rounds):
        self.rounds = list(rounds)
        self.calls = []
        self.replies = []
        self.batch_size = 0
        self.entered = asyncio.Event()

    def set_notification_handler(self, handler):
        self.notification_handler = handler

    def emit(self, sid, row):
        assert self.notification_handler is not None
        self.notification_handler("session.event", {"sessionId": sid, "event": row})

    def next_round(self, sid):
        batch = self.rounds.pop(0)
        self.batch_size = sum(row["type"] == "external_tool.requested" for row in batch)
        for row in batch:
            self.emit(sid, row)
        self.entered.set()

    async def request(self, method, params):
        self.calls.append((method, params))
        if method == "session.sendMessages":
            sid = params["sessionId"]
            if params["messages"]:
                self.emit(sid, event("user.message", clientTurnId=params["clientTurnId"]))
            self.next_round(sid)

    async def reply(self, sid, request):
        self.replies.append(request.to_dict())
        self.batch_size -= 1
        if not self.batch_size:
            self.next_round(sid)
        return SimpleNamespace(success=True)


def make_registry(*rounds):
    wire = FakeWire(*rounds)

    class Client:
        _cli_process = SimpleNamespace(poll=lambda: None)

        async def create_session(self, **options):
            sid = options["session_id"]
            wire.calls.append(("create", options))

            async def abort(_request=None):
                wire.calls.append(("abort", sid))
                wire.emit(sid, event("session.idle", aborted=True))
                return SimpleNamespace(success=True, error=None)

            async def disconnect():
                wire.calls.append(("disconnect", sid))

            async def hand_back(request):
                return await wire.reply(sid, request)

            async def set_tier(tier):
                wire.calls.append(("set_tier", tier))
                return SimpleNamespace(previous_tier="standard", new_tier=tier)

            return SimpleNamespace(
                disconnect=disconnect, set_fusion_tier=set_tier,
                rpc=SimpleNamespace(abort=abort, tools=SimpleNamespace(handle_pending_tool_call=hand_back)),
            )

        async def delete_session(self, sid):
            wire.calls.append(("delete", sid))

    return Registry(SDKAdapter(Client(), wire, Path("/isolated"))), wire


async def run(reg, incoming=None, *, config=CONFIG, key="sid", cred=CRED, tools=(), ticket=None):
    return await reg.run(key, config, [USER] if incoming is None else incoming, credential=cred,
                         tools=[schema(name) for name in tools], ticket=ticket or _Ticket("fixed", None, False))


def results(response, *, content="ok"):
    assistant = canonical(response.choices[0].message.model_dump(exclude_none=True))
    return [assistant, *({"role": "tool", "tool_call_id": call["id"], "content": content}
                         for call in assistant["tool_calls"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["single", "parallel", "permission"])
async def test_fixed_replay(case):
    trace = list(fixed(case))
    split = max(i for i, row in enumerate(trace) if row["type"] == "external_tool.requested") + 1
    if case == "permission":
        split += 1  # unsuccessful completion of the sibling
    first, last = trace[:split], trace[split:]
    if case == "parallel":
        first[-2:] = first[-2:][::-1]  # reversed external arrival
    names = ("fixture_lookup",) if case != "parallel" else ("fixture_lookup", "fixture_label")
    reg, wire = make_registry(first, last)
    response = await run(reg, tools=names)
    projected = ChatCompletionsTransport().normalize_response(response)
    assert projected.finish_reason == "tool_calls"
    assert [c.function.name for c in response.choices[0].message.tool_calls] == list(names)
    content = '{"error":"denied"}' if case == "single" else "  raw result\n"
    assistant, *replies = results(response, content=content)
    if case == "permission":
        # The model settled with no text after the round: an empty stop.
        done = await run(reg, [USER, assistant, *replies], tools=names)
        assert done.choices[0].finish_reason == "stop" and done.choices[0].message.content == ""
        assert not done.choices[0].message.tool_calls
    else:
        done = await run(reg, [USER, assistant, *reversed(replies)], tools=names)
        assert done.choices[0].message.content == "final"
    expected = {"single": ["id3"], "parallel": ["id6", "id5"], "permission": ["id5"]}
    assert [r["requestId"] for r in wire.replies] == expected[case]
    for r in wire.replies:
        assert "error" not in r
        ext = r["result"]
        assert ext["textResultForLlm"] == content
        assert ext["skipLargeOutputProcessing"] is True
        assert ext["resultType"] == ("failure" if case == "single" else "success")
        assert ext.get("error") == ("denied" if case == "single" else None)
    assert [n for n, _ in wire.calls].count("create") == 1


@pytest.mark.asyncio
async def test_cascade_four_pauses_including_repair_and_commit_replay():
    batches, current = [], []
    for row in fusion():
        current.append(row)
        if row["type"] == "external_tool.requested":
            batches.append(current)
            current = []
    batches.append(current)
    first_request = batches[0][-1]
    batches[-1].insert(0, first_request)  # duplicate transport notification, not a new tool
    reg, wire = make_registry(*batches)

    tools = ("get_magic_number",)
    incoming, seen, slots = [USER], [], []
    for _ in range(4):
        response = await run(reg, incoming, tools=tools)
        assert response.choices[0].finish_reason == "tool_calls"
        call, = response.choices[0].message.tool_calls
        seen.append(call.id)
        slots.append(json.loads(call.function.arguments)["slot"])
        incoming += results(response)
    final = await run(reg, incoming, tools=tools)
    assert final.choices[0].finish_reason == "stop"
    assert final.choices[0].message.content == "committed"
    assert slots == [1, 3, 1, 3]
    assert len(set(seen)) == len({r["requestId"] for r in wire.replies}) == 4
    assert len(reg.sessions["sid"].turn.ledger) == 4
    assert reg.sessions["sid"].generation == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["partial", "extra", "account"])
async def test_pending_fails_closed_then_rebuilds(case):
    trace = list(fixed("parallel"))
    split = max(i for i, row in enumerate(trace) if row["type"] == "external_tool.requested") + 1
    reg, wire = make_registry(trace[:split], [event("assistant.message", content="fresh"), event("session.idle")])
    tools = ("fixture_lookup", "fixture_label")
    ticket = _Ticket("fixed", None, False, get_ident())
    response = await run(reg, tools=tools, ticket=ticket)
    assistant, *replies = results(response)
    config, cred = CONFIG, CRED
    if case == "partial":
        replies.pop()
    elif case == "extra":
        replies.append({"role": "tool", "tool_call_id": "extra", "content": "no"})
    elif case == "account":
        cred = replace(CRED, account="b")
        config = replace(CONFIG, fingerprint=cred.fingerprint)
    lost = "sign-in changed during a tool pause" if case == "account" else "do not match a live SDK pause"
    with pytest.raises(CopilotError, match=lost):
        await run(reg, [USER, assistant, *replies], config=config, cred=cred, tools=tools)
    assert not wire.replies
    assert [n for n, _ in wire.calls][-3:] == ["abort", "disconnect", "delete"]
    assert reg.sessions["sid"].dirty
    await run(reg, [{"role": "user", "content": "Next"}], config=config, cred=cred, tools=tools)
    assert [n for n, _ in wire.calls].count("create") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["stopped", "superseded"])
async def test_lost_pause_is_handled_like_a_stateless_provider(case):
    # Once the live pause is gone (Hermes interrupted it, or a new user turn
    # superseded it), a request is rebuilt from its own history: the executed
    # results are imported and an empty send continues. No tool runs again.
    trace = list(fixed("parallel"))
    split = max(i for i, row in enumerate(trace) if row["type"] == "external_tool.requested") + 1
    reg, wire = make_registry(trace[:split], [event("assistant.message", content="fresh"), event("session.idle")])
    tools = ("fixture_lookup", "fixture_label")
    ticket = _Ticket("fixed", None, False, get_ident())
    assistant, *replies = results(await run(reg, tools=tools, ticket=ticket), content="executed")
    first = next(p for n, p in wire.calls if n == "create")["session_id"]
    if case == "stopped":
        set_interrupt(True)
        try:
            reg.check_interrupts()
            await asyncio.gather(*reg._stops.values())
        finally:
            set_interrupt(False)
        done = await run(reg, [USER, assistant, *replies], tools=tools)
        imported = [p for n, p in wire.calls if n == "session.history.importConversation"][-1]
        assert [row["type"] for row in imported["events"]][-2:] == ["tool.execution_complete"] * 2
        assert wire.calls[-1][0] == "session.sendMessages" and wire.calls[-1][1]["messages"] == []
    else:
        # The same request again, without the results, is a retry of the
        # paused turn, not a new one: refused, nothing sent, pause kept.
        before = list(wire.calls)
        with pytest.raises(CopilotError, match="still waiting on Hermes's results") as caught:
            await run(reg, [USER], tools=tools)
        assert caught.value.code == "copilot_tool_pause_waiting" and caught.value.terminal
        assert wire.calls == before and reg.sessions["sid"].pending and not reg.sessions["sid"].dirty
        # A genuine new user turn supersedes the pause.
        follow_up = {"role": "user", "content": "Something else"}
        done = await run(reg, [USER, follow_up], tools=tools)
        assert wire.calls[-1][1]["messages"][0]["prompt"] == follow_up["content"]
    assert done.choices[0].message.content == "fresh"
    assert not wire.replies and ("abort", first) in wire.calls
    assert [n for n, _ in wire.calls].count("create") == 2


@pytest.mark.asyncio
async def test_inflight_abort_then_retry_and_late_cancel():
    reg, wire = make_registry([], [event("assistant.message", content="fresh"), event("session.idle")])
    old = _Ticket("fixed", None, False)
    task = asyncio.create_task(run(reg, ticket=old))
    await wire.entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert reg.sessions["sid"].dirty
    assert [n for n, _ in wire.calls][-3:] == ["abort", "disconnect", "delete"]
    await run(reg)
    await reg.invalidate("sid", ticket=old)
    assert not reg.sessions["sid"].dirty


@pytest.mark.asyncio
async def test_append_user_uses_same_sdk_and_new_generation():
    charge = event("assistant.usage", accounting={"sourceSessionId": "test", "usageId": "one"},
                   copilotUsage={"totalNanoAiu": 123}, aiCreditsStatus="complete")
    second_charge = event("assistant.usage", accounting={"sourceSessionId": "test", "usageId": "two"},
                          copilotUsage={"totalNanoAiu": 456}, aiCreditsStatus="complete")
    reg, wire = make_registry([charge, event("assistant.message", content="  first  "), event("session.idle")],
                              [charge, second_charge, event("assistant.message", content="second"), event("session.idle")])
    first = await run(reg)
    assert first.usage.copilot_usage["total_nano_aiu"] == 123
    incoming = [USER, {"role": "assistant", "content": "first"}, dict(USER, content="Next user")]
    second = await run(reg, incoming)
    assert second.usage.copilot_usage["total_nano_aiu"] == 456
    assert reg.sessions["sid"].generation == 2
    assert [n for n, _ in wire.calls] == ["create", "session.sendMessages", "session.sendMessages"]


@pytest.mark.asyncio
async def test_closer_rebuild_imports_only_historical_tools_and_empty_sends():
    trace = list(fixed("single"))
    split = next(i for i, row in enumerate(trace) if row["type"] == "external_tool.requested") + 1
    reg, wire = make_registry(trace[:split], [event("assistant.message", content="new"), event("session.idle")])
    tools = ("fixture_lookup",)
    response = await run(reg, tools=tools)
    closer = {"role": "assistant", "content": "Previous tool round interrupted"}
    response = await run(reg, [USER, *results(response, content='{"error":"Interrupted"}'), closer], tools=tools)
    assert response.choices[0].message.content == "new"
    assert not wire.replies
    imported = next(p for n, p in wire.calls if n == "session.history.importConversation")
    assert [row["type"] for row in imported["events"]] == ["user.message", "assistant.message", "tool.execution_start",
                                                            "tool.execution_complete", "assistant.message"]
    assert wire.calls[-1][1]["messages"] == []


@pytest.mark.parametrize("case,reason", [("normal", "new_user"), ("new-id compression", "new_session"),
                                        ("in-place compaction", "history_changed"), ("undo", "history_changed"),
                                        ("retry", "dirty"), ("closer", "pending_batch_mismatch"),
                                        ("model switch", "model_changed")])
def test_reconcile_table(case, reason):
    known = [USER, {"role": "assistant", "content": "response"}]
    newer = {"role": "user", "content": "next"}
    state, config, incoming = Live(CONFIG, known=known), CONFIG, [*known, newer]
    if case == "new-id compression":
        state = None
    elif case == "in-place compaction":
        incoming = [dict(USER, content="summary"), newer]
    elif case == "undo":
        incoming = [USER]
    elif case == "retry":
        state.dirty, incoming = True, [USER]
    elif case == "closer":
        state.pending = {"call": object()}
        incoming = [*known, {"role": "assistant", "content": "tool round interrupted"}]
    elif case == "model switch":
        config = replace(config, model=("fusion", "high"))
    decision = reconcile(state, config, incoming)
    assert (decision.action, decision.reason) == (Action.APPEND_USER if case == "normal" else Action.REBUILD, reason)


def test_private_id_schema_and_permission():
    from copilot._generated.session_events import PermissionRequestCustomTool

    kw = ChatCompletionsTransport().build_kwargs("fixed", [USER], provider_profile=profile, session_id="pinned-id")
    assert kw["extra_body"]["_copilot_sdk"] == {"session_id": "pinned-id", "owner_tid": get_ident()}
    cfg, perms = _tool_options([schema("lookup")])
    assert cfg["available_tools"] == ["custom:lookup"] and cfg["definitions"][0].handler is None
    callback = perms["on_request"]
    def req(name, managed=False):
        return PermissionRequestCustomTool(tool_name=name, tool_description="", managed_approval_required=managed)
    assert callback(req("lookup"), None).to_dict()["kind"] == "approve-once"
    for request in [req("other"), req("lookup", True), SimpleNamespace(tool_name="lookup")]:
        assert callback(request, None).to_dict()["kind"] == "reject"


def test_import_is_completed_history_only():
    from copilot._generated import rpc

    call = {"id": "id", "function": {"name": "lookup", "arguments": '{ "b": 1, "a": 2 }'}}
    assistant = canonical({"role": "assistant", "content": None, "tool_calls": [call], "reasoning": "ignored"})
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"a":2,"b":1}'
    reply = {"role": "tool", "tool_call_id": "id", "content": '{"error":"denied"}'}
    imported = _history_events([USER, assistant, reply])
    assert [row["type"] for row in imported] == ["user.message", "assistant.message", "tool.execution_start", "tool.execution_complete"]
    # Runtime rejects unknown fields on user.message (only content/attachments allowed).
    assert set(imported[0]["data"]) == {"content"}
    assert "messageId" in imported[1]["data"]
    assert imported[-1]["data"] == {
        "toolCallId": "id",
        "success": False,
        "error": {"message": "denied"},
        "result": {"content": '{"error":"denied"}'},
    }
    assert rpc.SessionHistoryImportConversationRequest.from_dict({"events": imported}).to_dict()["events"]
    with pytest.raises(CopilotError, match="incomplete tool batch"):
        _history_events([USER, assistant])


@pytest.mark.asyncio
async def test_auto_resolved_followup_turn_streams_without_reroute_event():
    fusion_cfg = replace(CONFIG, model=("fusion", "standard"))
    reg, wire = make_registry(
        [event("session.auto_mode_resolved", chosenModel="mai-code-2-flash"),
         event("assistant.message", content="turn-one"), event("session.idle")],
        # Follow-up turns on a session that resolved legacy Auto do not re-emit
        # session.auto_mode_resolved; deltas and message arrive directly.
        [event("assistant.message_delta", deltaContent="turn-"),
         event("assistant.message_delta", deltaContent="two"),
         event("assistant.message", content="turn-two"), event("session.idle")],
        # If a later turn enters modern staged Fusion routing, it must still
        # withhold provisional text and require a committed root answer.
        [event("session.fusion_route_started"),
         event("session.fusion_resolved", pattern="cascade", fusionId="f3",
               phasePlan=[{"kind": "judge", "scope": "review"}]),
         event("assistant.message", content="draft"),
         event("assistant.message", content="turn-three", messageId="m3",
               fusion={"commitId": "c3", "fusionId": "f3", "conversationScope": "root"}),
         event("session.fusion_completed", outcome="completed", fusionId="f3", commitId="c3"),
         event("session.idle")],
    )
    first = await run(reg, [USER], config=fusion_cfg, ticket=_Ticket("fusion", None, False))
    assert first.choices[0].message.content == "turn-one"
    assert reg.sessions["sid"].auto_resolved is True

    emitted_t2 = []
    t2_ticket = _Ticket("fusion", None, False, emit=lambda *p: emitted_t2.append(p))
    hist2 = [USER, {"role": "assistant", "content": "turn-one"}, {"role": "user", "content": "Follow-up"}]
    second = await run(reg, hist2, config=fusion_cfg, ticket=t2_ticket)
    assert second.choices[0].message.content == "turn-two"
    assert emitted_t2 == [("content", "turn-"), ("content", "two")]
    assert reg.sessions["sid"].auto_resolved is True

    emitted_t3 = []
    t3_ticket = _Ticket("fusion", None, False, emit=lambda *p: emitted_t3.append(p))
    hist3 = [*hist2, {"role": "assistant", "content": "turn-two"}, {"role": "user", "content": "Complex"}]
    third = await run(reg, hist3, config=fusion_cfg, ticket=t3_ticket)
    assert third.choices[0].message.content == "turn-three"
    assert emitted_t3 == [("content", "turn-three")]
    assert reg.sessions["sid"].auto_resolved is False
    assert [n for n, _ in wire.calls] == ["create", "set_tier", "session.sendMessages", "session.sendMessages", "session.sendMessages"]


@pytest.mark.asyncio
async def test_gc_lru_ttl_and_busy():
    reg, wire = make_registry(*([[event("assistant.message", content="ok"), event("session.idle")]] * 3))
    reg.limit = 2
    await run(reg, key="older")
    await run(reg, key="newer")
    await run(reg, key="next")
    assert set(reg.sessions) == {"newer", "next"}
    reg.sessions["newer"].busy = True
    reg.ttl = -1
    await reg.collect()
    assert set(reg.sessions) == {"newer"}
    assert [n for n, _ in wire.calls].count("delete") == 2


@pytest.mark.asyncio
async def test_waiting_pause_outlives_ttl_and_room_pressure_and_takes_its_handback():
    # A Hermes tool (delegate_task, a long terminal job) can run for hours; the
    # runtime never expires a pending external-tool call, so neither do we.
    reg, wire, tools, (assistant, *replies) = await _paused_parallel(
        [event("assistant.message", content="after a long tool"), event("session.idle")])
    reg.limit, reg.ttl = 1, -1
    await reg.collect()
    reg.sessions["sid"].touched -= 10_000
    assert reg.sessions["sid"].pending  # neither TTL nor collection dropped it
    with pytest.raises(CopilotError) as full:
        await run(reg, key="other")  # needs the only slot, which holds a waiting pause
    err = full.value
    assert (err.code, err.status_code, err.terminal) == ("copilot_session_limit", 503, False)
    assert classify(err, status_code=503) is None  # Hermes retries with backoff
    assert "retry" in err.message.lower()
    assert set(reg.sessions) == {"sid"} and [n for n, _ in wire.calls].count("create") == 1
    done = await run(reg, [USER, assistant, *replies], tools=tools)
    assert done.choices[0].message.content == "after a long tool"
    assert len(wire.replies) == 2  # the live pause took its exact results
    assert [n for n, _ in wire.calls].count("create") == 1 and not any(n == "abort" for n, _ in wire.calls)
    # Now idle, the session makes room for another Hermes session.
    wire.rounds.append([event("assistant.message", content="other"), event("session.idle")])
    reg.ttl = 1800
    assert (await run(reg, key="other")).choices[0].message.content == "other"
    assert set(reg.sessions) == {"other"}


# Redacted shape of a mid-turn in-place compression: the head was replaced by
# a summary, and the paused assistant batch plus both executed results stay
# in the protected tail.
COMPACTED_HEAD = [
    {"role": "user", "content": "[CONTEXT COMPACTION] Summary of earlier turns: checked the fixture twice."},
    {"role": "assistant", "content": "Continuing from the summary."},
    {"role": "user", "content": "Use the fixture"},
]


async def _paused_parallel(after):
    trace = list(fixed("parallel"))
    split = max(i for i, row in enumerate(trace) if row["type"] == "external_tool.requested") + 1
    reg, wire = make_registry(trace[:split], after)
    tools = ("fixture_lookup", "fixture_label")
    response = await run(reg, tools=tools)
    assert response.choices[0].finish_reason == "tool_calls"
    return reg, wire, tools, results(response, content="executed")


@pytest.mark.asyncio
async def test_compression_during_pause_rebuilds_with_results_as_history():
    reg, wire, tools, (assistant, *replies) = await _paused_parallel(
        [event("assistant.message", content="after compression"), event("session.idle")])
    first_session = next(p for n, p in wire.calls if n == "create")["session_id"]
    done = await run(reg, [*COMPACTED_HEAD, assistant, *replies], tools=tools)
    assert done.choices[0].message.content == "after compression"
    assert not wire.replies  # nothing handed back to the stale pause, nothing re-dispatched
    names = [n for n, _ in wire.calls]
    assert names.count("create") == 2
    assert ("abort", first_session) in wire.calls
    imported = [p for n, p in wire.calls if n == "session.history.importConversation"][-1]
    kinds = [row["type"] for row in imported["events"]]
    assert kinds[-2:] == ["tool.execution_complete", "tool.execution_complete"]
    assert kinds[:3] == ["user.message", "assistant.message", "user.message"]
    assert wire.calls[-1][0] == "session.sendMessages" and wire.calls[-1][1]["messages"] == []
    state = reg.sessions["sid"]
    assert not state.pending and not state.dirty


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["unknown", "partial", "changed_call"])
async def test_compression_during_pause_still_fails_closed_on_inconsistent_results(case):
    reg, wire, tools, (assistant, *replies) = await _paused_parallel([])
    if case == "unknown":
        replies[-1] = dict(replies[-1], tool_call_id="unknown")
    elif case == "partial":
        replies.pop()
    else:
        assistant = dict(assistant, tool_calls=[dict(assistant["tool_calls"][0], id="other"), *assistant["tool_calls"][1:]])
    with pytest.raises(CopilotError, match="do not match a live SDK pause"):
        await run(reg, [*COMPACTED_HEAD, assistant, *replies], tools=tools)
    assert not wire.replies


ROTATED = SessionCredential("rotated", CRED.account, grant=CRED.grant)  # refreshed, same sign-in


@pytest.mark.asyncio
@pytest.mark.parametrize("compressed", [False, True])
async def test_token_refresh_during_pause_rebuilds_with_results_as_history(compressed):
    # A long tool can outlast the bound token's minimum TTL; the next request
    # then resolves a refreshed token for the same pool row.
    reg, wire, tools, (assistant, *replies) = await _paused_parallel(
        [event("assistant.message", content="after refresh"), event("session.idle")])
    first = next(p for n, p in wire.calls if n == "create")
    head = COMPACTED_HEAD if compressed else [USER]
    config = replace(CONFIG, fingerprint=ROTATED.fingerprint)
    done = await run(reg, [*head, assistant, *replies], config=config, cred=ROTATED, tools=tools)
    assert done.choices[0].message.content == "after refresh"
    assert not wire.replies  # the stale pause gets nothing, and nothing is re-dispatched
    creates = [p for n, p in wire.calls if n == "create"]
    assert len(creates) == 2 and ("abort", first["session_id"]) in wire.calls
    assert creates[-1]["github"]["token"] == "rotated"
    imported = [p for n, p in wire.calls if n == "session.history.importConversation"][-1]
    assert [row["type"] for row in imported["events"]][-2:] == ["tool.execution_complete"] * 2
    state = reg.sessions["sid"]
    assert state.config.fingerprint == ROTATED.fingerprint and not state.pending and not state.dirty


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["partial", "explicit"])
async def test_token_refresh_during_pause_still_fails_closed(case):
    reg, wire, tools, (assistant, *replies) = await _paused_parallel([])
    old, new = CRED, ROTATED
    if case == "explicit":
        old, new = SessionCredential("one", "explicit"), SessionCredential("two", "explicit")
        reg.sessions["sid"].config = replace(CONFIG, fingerprint=old.fingerprint)
    config = replace(CONFIG, fingerprint=new.fingerprint)
    if case == "partial":
        replies.pop()
    lost = "sign-in changed" if case == "explicit" else "do not match a live SDK pause"
    with pytest.raises(CopilotError, match=lost):
        await run(reg, [USER, assistant, *replies], config=config, cred=new, tools=tools)
    assert not wire.replies


@pytest.mark.asyncio
@pytest.mark.parametrize("rotated", [False, True])
async def test_model_change_during_pause_rebuilds_with_results_as_history(rotated):
    # Hermes's fallback model (after a hand-back timeout) re-sends the same
    # messages under another model; the runtime supports continuing imported
    # history on any model, so the batch is imported, not refused.
    reg, wire, tools, (assistant, *replies) = await _paused_parallel(
        [event("assistant.message", content="from the fallback"), event("session.idle")])
    first = next(p for n, p in wire.calls if n == "create")
    cred = ROTATED if rotated else CRED
    config = replace(CONFIG, fingerprint=cred.fingerprint, model=("other", None))
    done = await run(reg, [USER, assistant, *replies], config=config, cred=cred, tools=tools)
    assert done.choices[0].message.content == "from the fallback"
    assert not wire.replies and ("abort", first["session_id"]) in wire.calls
    creates = [p for n, p in wire.calls if n == "create"]
    assert len(creates) == 2 and creates[-1]["model"] == "other"
    imported = [p for n, p in wire.calls if n == "session.history.importConversation"][-1]
    assert [row["type"] for row in imported["events"]][-2:] == ["tool.execution_complete"] * 2
    assert wire.calls[-1][0] == "session.sendMessages" and wire.calls[-1][1]["messages"] == []


FUSION = replace(CONFIG, model=("fusion", "standard"))
# Hermes's empty-after-tools nudge is appended to the last tool result.
NUDGE = "\n\n[System: You just executed tool calls but returned an empty response. Continue.]"


def _fusion_ticket():
    return _Ticket("fusion", None, False)


def _single_pause(*, route):
    trace = list(fixed("single"))
    split = max(i for i, row in enumerate(trace) if row["type"] == "external_tool.requested") + 1
    head = [event("session.auto_mode_resolved", chosenModel="mai-code-2-flash")] if route else []
    return [*head, *trace[:split]]


@pytest.mark.asyncio
async def test_fusion_continuation_after_compression_attributes_answer_without_route_event():
    # A session rebuilt from compacted history continues with an
    # empty send, and the runtime emits no session.auto_mode_resolved for it. The
    # answer must not be withheld as unattributed routing output.
    reg, wire = make_registry(_single_pause(route=True),
                              [event("assistant.message", phase="final_answer", content="answer after compression"),
                               event("session.idle")])
    paused = await run(reg, config=FUSION, tools=("fixture_lookup",), ticket=_fusion_ticket())
    assert paused.choices[0].finish_reason == "tool_calls"
    assistant, *replies = results(paused, content="executed")
    done = await run(reg, [*COMPACTED_HEAD, assistant, *replies], config=FUSION,
                     tools=("fixture_lookup",), ticket=_fusion_ticket())
    assert done.choices[0].message.content == "answer after compression"
    assert reg.sessions["sid"].auto_resolved is True
    assert wire.calls[-1][0] == "session.sendMessages" and wire.calls[-1][1]["messages"] == []


async def _empty_stop(after, cred=CRED):
    # A routing turn whose route never resolves ends with the documented empty stop.
    reg, wire = make_registry(_single_pause(route=False),
                              [event("assistant.message_delta", deltaContent="unattributed"),
                               event("assistant.message", content="unattributed"), event("session.idle")],
                              after)
    config = replace(FUSION, fingerprint=cred.fingerprint)
    paused = await run(reg, config=config, cred=cred, tools=("fixture_lookup",), ticket=_fusion_ticket())
    assistant, *replies = results(paused, content="executed")
    emitted = []
    # The exact live hand-back to the same unchanged SDK session (any credential).
    stop = await run(reg, [USER, assistant, *replies], config=config, cred=cred, tools=("fixture_lookup",),
                     ticket=_Ticket("fusion", None, False, emit=lambda *p: emitted.append(p)))
    assert stop.choices[0].finish_reason == "stop" and stop.choices[0].message.content == ""
    assert not emitted  # a genuinely unresolved route must not stream its buffered text
    assert len(wire.replies) == 1
    return reg, wire, assistant, replies


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [[USER], COMPACTED_HEAD], ids=["unchanged", "compressed"])
async def test_empty_fusion_stop_then_hermes_nudge_rebuilds_instead_of_400(prefix):
    reg, wire, assistant, replies = await _empty_stop(
        [event("assistant.message", content="final"), event("session.idle")])
    nudged = [*replies[:-1], dict(replies[-1], content=replies[-1]["content"] + NUDGE)]
    done = await run(reg, [*prefix, assistant, *nudged], config=FUSION, tools=("fixture_lookup",),
                     ticket=_fusion_ticket())
    assert done.choices[0].message.content == "final"
    assert len(wire.replies) == 1  # the executed tool was neither handed back again nor re-dispatched
    assert [n for n, _ in wire.calls].count("create") == 2
    imported = [p for n, p in wire.calls if n == "session.history.importConversation"][-1]
    last = imported["events"][-1]
    assert last["type"] == "tool.execution_complete" and last["data"]["result"]["content"] == nudged[-1]["content"]
    assert wire.calls[-1][0] == "session.sendMessages" and wire.calls[-1][1]["messages"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["unknown", "changed_call", "replaced_result", "different_account"])
async def test_empty_fusion_stop_retry_still_fails_closed_on_inconsistent_results(case):
    reg, wire, assistant, replies = await _empty_stop([])
    config = FUSION
    if case == "unknown":
        replies = [dict(replies[-1], tool_call_id="unknown")]
    elif case == "changed_call":
        call = assistant["tool_calls"][0]
        assistant = dict(assistant, tool_calls=[dict(call, function=dict(call["function"], arguments="{}"))])
    elif case == "replaced_result":
        replies = [dict(replies[-1], content="not the delivered result" + NUDGE)]
    else:
        config = replace(FUSION, fingerprint=("other",))
    lost = "sign-in changed" if case == "different_account" else "do not match a live SDK pause"
    with pytest.raises(CopilotError, match=lost):
        await run(reg, [*COMPACTED_HEAD, assistant, *replies], config=config, tools=("fixture_lookup",),
                  ticket=_fusion_ticket())
    assert len(wire.replies) == 1 and [n for n, _ in wire.calls].count("create") == 1


@pytest.mark.asyncio
async def test_empty_fusion_stop_retry_under_another_tier_rebuilds():
    # Same sign-in, another tier or model (a fallback): the accepted round
    # continues in a rebuilt session; nothing is handed back or run again.
    reg, wire, assistant, replies = await _empty_stop([event("assistant.message", content="final"),
                                                       event("session.idle")])
    nudged = [*replies[:-1], dict(replies[-1], content=replies[-1]["content"] + NUDGE)]
    done = await run(reg, [USER, assistant, *nudged], config=replace(FUSION, model=("fusion", "high")),
                     tools=("fixture_lookup",), ticket=_fusion_ticket())
    assert done.choices[0].message.content == "final" and len(wire.replies) == 1
    assert [n for n, _ in wire.calls].count("create") == 2 and wire.calls[-1][1]["messages"] == []


# The empty-stop rebuild imports accepted results into a replacement SDK
# session, so it needs a verifiable sign-in like any carried pause.
GRANTLESS = SessionCredential("no-grant", CRED.account)
EXPLICIT = SessionCredential("explicit-token", "explicit")


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [[USER], COMPACTED_HEAD], ids=["unchanged", "compressed"])
async def test_empty_fusion_stop_retry_needs_a_recorded_native_grant(prefix):
    reg, wire, assistant, replies = await _empty_stop([event("assistant.message", content="final"),
                                                       event("session.idle")], cred=GRANTLESS)
    config = replace(FUSION, fingerprint=GRANTLESS.fingerprint)
    nudged = [*replies[:-1], dict(replies[-1], content=replies[-1]["content"] + NUDGE)]
    state = reg.sessions["sid"]
    assert _empty_stop_shape(state, config, [*prefix, assistant, *nudged])
    assert not empty_stop_retry(state, config, [*prefix, assistant, *nudged])
    before = len(wire.calls)
    with pytest.raises(CopilotError, match="no recorded grant.*sign in again"):
        await run(reg, [*prefix, assistant, *nudged], config=config, cred=GRANTLESS, tools=("fixture_lookup",),
                  ticket=_fusion_ticket())
    assert not [n for n, _ in wire.calls[before:] if n in {"create", "session.sendMessages"}]
    assert len(wire.replies) == 1  # the live hand-back was the only delivery
    # The refusal ended the live state, but the settled round's ledger stays
    # until the grant decision is made: the same nudged retry is refused
    # again, never rebuilt statelessly around the grant gate.
    assert reg.sessions["sid"].dirty and "sid" in reg._ledgers
    with pytest.raises(CopilotError, match="no recorded grant"):
        await run(reg, [*prefix, assistant, *nudged], config=config, cred=GRANTLESS,
                  tools=("fixture_lookup",), ticket=_fusion_ticket())
    assert not [n for n, _ in wire.calls[before:] if n in {"create", "session.sendMessages"}]
    # A new user turn ends that turn: it is sent as one, and the ledger is gone.
    await run(reg, [*prefix, assistant, *nudged, {"role": "user", "content": "Next"}], config=config,
              cred=GRANTLESS, tools=("fixture_lookup",), ticket=_fusion_ticket())
    assert wire.calls[-1][0] == "session.sendMessages" and len(wire.replies) == 1
    assert "Next" in json.dumps(wire.calls[-1][1]["messages"]) and "sid" not in reg._ledgers


@pytest.mark.asyncio
async def test_empty_fusion_stop_retry_with_unchanged_explicit_token_still_rebuilds():
    reg, wire, assistant, replies = await _empty_stop([event("assistant.message", content="final"),
                                                       event("session.idle")], cred=EXPLICIT)
    nudged = [*replies[:-1], dict(replies[-1], content=replies[-1]["content"] + NUDGE)]
    done = await run(reg, [USER, assistant, *nudged], config=replace(FUSION, fingerprint=EXPLICIT.fingerprint),
                     cred=EXPLICIT, tools=("fixture_lookup",), ticket=_fusion_ticket())
    assert done.choices[0].message.content == "final" and len(wire.replies) == 1
    assert [n for n, _ in wire.calls].count("create") == 2 and wire.calls[-1][1]["messages"] == []
