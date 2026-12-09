"""Resume after a runtime loss (docs/DESIGN.md#resume-after-a-runtime-loss):
live hand-back, then resume and reconcile, then part 1's rebuild; never a
second run of a tool."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from copilot_sdk import runtime
from copilot_sdk.auth import SessionCredential
from copilot_sdk.errors import CopilotError
from copilot_sdk.registry import Registry, for_adapter
from copilot_sdk.sdk_compat import SDKAdapter
from test_handback import CONFIG, CRED, USER, FakeWire, event, results, run

ARGS = {"slot": 1}
PAUSE = [
    event("assistant.message", content="", toolRequests=[{"toolCallId": "call-1", "name": "probe", "arguments": ARGS}]),
    event("external_tool.requested", requestId="req-1", toolCallId="call-1", toolName="probe", arguments=ARGS,
          hasHandler=False),
]
FINAL = [event("assistant.message", content="final"), event("session.idle")]
PENDING = [{"requestId": "req-1", "toolCallId": "call-1", "toolName": "probe", "arguments": ARGS}]
TOOLS = ("probe",)


class Wire(FakeWire):
    """FakeWire plus the session-store RPCs the resume path uses."""

    def __init__(self, *rounds):
        super().__init__(*rounds)
        self.pending = []
        self.held = []
        self.candidates = []
        self.accept = True
        self.die_on_reply = False

    async def request(self, method, params):
        if method == "sessions.save":
            self.calls.append((method, params))
            return {}
        if method == "sessions.checkInUse":
            self.calls.append((method, params))
            return {"inUse": self.held}
        if method == "session.tools.listPendingRequests":
            self.calls.append((method, params))
            if isinstance(self.pending, Exception):
                raise self.pending
            return {"items": self.pending}
        if method == "sessions.pruneOld":
            self.calls.append((method, params))
            return {"candidates": self.candidates} if params["dryRun"] else {"deleted": list(self.candidates)}
        return await super().request(method, params)

    async def reply(self, sid, request):
        if self.die_on_reply:
            self._transport_closed = True
            raise ConnectionError("stdio closed")
        if not self.accept:
            self.replies.append(request.to_dict())
            return SimpleNamespace(success=False, error="no such request")
        return await super().reply(sid, request)


def generation(*rounds, recovery=None, base=Path("/isolated")):
    """One runtime generation over a fake client and wire (shared base dir)."""
    wire = Wire(*rounds)

    def session(sid):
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

        return SimpleNamespace(disconnect=disconnect, set_fusion_tier=set_tier, transcript_recovery=recovery,
                               rpc=SimpleNamespace(abort=abort,
                                                   tools=SimpleNamespace(handle_pending_tool_call=hand_back)))

    class Process:
        code = None

        def poll(self):
            return self.code

        def kill(self):
            self.code = -9

        def wait(self, timeout=None):
            return self.code

    class Client:
        _cli_process = Process()
        resume_error = None

        async def stop(self):
            self._cli_process.code = 0

        async def force_stop(self):
            self._cli_process.code = -9

        async def create_session(self, **options):
            wire.calls.append(("create", options))
            return session(options["session_id"])

        async def resume_session(self, sid, **options):
            wire.calls.append(("resume", {"session_id": sid, **options}))
            if self.resume_error is not None:
                raise self.resume_error
            return session(sid)

        async def delete_session(self, sid):
            wire.calls.append(("delete", sid))

    client = Client()
    return SDKAdapter(client, wire, base), wire, client


def names(wire):
    return [name for name, _ in wire.calls]


def first(wire, method):
    return next(params for name, params in wire.calls if name == method)


async def paused(key="sid"):
    """Generation 1 pauses on one tool call, then its runtime dies."""
    adapter, wire, _ = generation(PAUSE)
    old = Registry(adapter)
    response = await run(old, tools=TOOLS, key=key)
    assert response.choices[0].finish_reason == "tool_calls"
    wire._transport_closed = True
    return old, wire, results(response, content="executed")


async def adopted(*rounds, key="sid", **options):
    old, old_wire, history = await paused(key)
    adapter, wire, client = generation(*rounds, **options)
    wire.batch_size = 1  # the resumed session still waits on one call
    registry = Registry(adapter)
    registry.adopt(old)
    await asyncio.gather(*registry._retired)
    return registry, wire, client, old_wire, history


@pytest.mark.asyncio
async def test_live_rung_flushes_the_pause_and_owns_it_until_it_ends():
    adapter, wire, _ = generation(PAUSE, FINAL)
    registry = Registry(adapter)
    response = await run(registry, tools=TOOLS)
    sid = first(wire, "create")["session_id"]
    # The pause is made durable (buffered writes could lose its tail on SIGKILL).
    assert ("sessions.save", {"sessionId": sid, "force": True}) in wire.calls
    assert names(wire).index("sessions.save") > names(wire).index("session.sendMessages")
    assert "sid" in registry.held()
    done = await run(registry, [USER, *results(response, content="executed")], tools=TOOLS)
    assert done.choices[0].message.content == "final"
    assert "sid" not in registry.held()
    assert names(wire).count("sessions.save") == 1 and "resume" not in names(wire)


@pytest.mark.asyncio
async def test_resume_hands_results_to_the_original_pending_call():
    registry, wire, client, old_wire, history = await adopted(FINAL)
    wire.pending = PENDING
    state = registry.sessions["sid"]
    sid = first(old_wire, "create")["session_id"]
    assert state.suspended and state.handle == (sid, None)
    # Adoption suspends: no abort and no delete of the paused session.
    assert ("delete", sid) not in wire.calls + old_wire.calls and "abort" not in names(old_wire)
    done = await run(registry, [USER, *history], tools=TOOLS)
    assert done.choices[0].message.content == "final"
    order = [n for n in names(wire) if n in {"sessions.checkInUse", "resume", "session.tools.listPendingRequests"}]
    assert order == ["sessions.checkInUse", "resume", "session.tools.listPendingRequests"]
    assert "create" not in names(wire) and "session.sendMessages" not in names(wire)
    created, resumed = first(old_wire, "create"), first(wire, "resume")
    # The same session, with exactly the configuration it was created with.
    assert resumed.pop("continue_pending_work") is True and resumed.pop("allow_transcript_recovery") is False
    # (The permission handler is a fresh closure per session; same behaviour.)
    assert resumed.pop("permissions").keys() == created.pop("permissions").keys()
    assert resumed == created
    assert [r["requestId"] for r in wire.replies] == ["req-1"]
    assert wire.replies[0]["result"]["textResultForLlm"] == "executed"
    assert not state.suspended and state.handle[0] == sid and not state.pending
    assert first(wire, "sessions.checkInUse") == {"sessionIds": [sid]}


def _mismatch(case, wire, client):
    if case == "request":
        wire.pending = [{**PENDING[0], "requestId": "req-other"}]
    elif case == "call":
        wire.pending = [{**PENDING[0], "toolCallId": "call-other"}]
    elif case == "name":
        wire.pending = [{**PENDING[0], "toolName": "other"}]
    elif case == "arguments":
        wire.pending = [{**PENDING[0], "arguments": {"slot": 2}}]
    elif case == "extra":
        wire.pending = [*PENDING, {**PENDING[0], "requestId": "req-2", "toolCallId": "call-2"}]
    elif case == "none":
        wire.pending = []
    elif case == "subagent":
        wire.pending = [{**PENDING[0], "agentId": "agent-1"}]
    elif case == "listing":
        wire.pending = RuntimeError("listing failed")
    elif case == "resume_error":
        client.resume_error = RuntimeError("Session not found")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["request", "call", "name", "arguments", "extra", "none", "subagent", "listing",
                                  "resume_error", "recovered", "staged"])
async def test_resume_mismatch_or_failure_falls_back_to_rebuild(case):
    recovery = {"droppedLines": 3} if case == "recovered" else None
    registry, wire, client, old_wire, history = await adopted(FINAL, recovery=recovery)
    sid = first(old_wire, "create")["session_id"]
    wire.pending = PENDING
    _mismatch(case, wire, client)
    if case == "staged":
        registry.sessions["sid"].turn.output.mode = "staged"
    done = await run(registry, [USER, *history], tools=TOOLS)
    assert done.choices[0].message.content == "final"
    # No result went to any SDK request: the tool is never run again either.
    assert wire.replies == []
    rebuilt = first(wire, "create")
    assert rebuilt["session_id"] != sid
    imported = first(wire, "session.history.importConversation")["events"]
    assert "executed" in json.dumps(imported)
    assert first(wire, "session.sendMessages")["messages"] == []
    # The persisted session is given up (aborted if it was attached, then deleted).
    assert ("delete", sid) in wire.calls
    if case in {"request", "call", "name", "arguments", "extra", "none", "subagent", "listing", "recovered"}:
        assert ("abort", sid) in wire.calls
    if case == "staged":
        assert "resume" not in names(wire)


@pytest.mark.asyncio
async def test_resumed_session_refusing_the_result_rebuilds():
    registry, wire, _, old_wire, history = await adopted(FINAL)
    wire.pending, wire.accept = PENDING, False
    done = await run(registry, [USER, *history], tools=TOOLS)
    assert done.choices[0].message.content == "final"
    sid = first(old_wire, "create")["session_id"]
    assert [r["requestId"] for r in wire.replies] == ["req-1"]  # refused, so never ran in the SDK
    assert ("abort", sid) in wire.calls and ("delete", sid) in wire.calls
    assert first(wire, "session.sendMessages")["messages"] == []


@pytest.mark.asyncio
async def test_live_refusal_stays_terminal():
    adapter, wire, _ = generation(PAUSE, FINAL)
    registry = Registry(adapter)
    response = await run(registry, tools=TOOLS)
    wire.accept = False
    with pytest.raises(CopilotError, match="SDK rejected a pending result") as caught:
        await run(registry, [USER, *results(response)], tools=TOOLS)
    assert caught.value.code == "copilot_tool_state_lost"
    assert names(wire).count("create") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["account", "no_grant"])
async def test_native_grant_gate_applies_before_resume(case):
    if case == "no_grant":
        # A native sign-in with no recorded grant can't carry a tool round over.
        ungranted = SessionCredential("offline", "account-a")
        old_adapter, old_wire, _ = generation(PAUSE)
        old = Registry(old_adapter)
        config = replace(CONFIG, fingerprint=ungranted.fingerprint)
        response = await run(old, tools=TOOLS, cred=ungranted, config=config)
        old_wire._transport_closed = True
        history, cred = results(response), ungranted
    else:
        old, old_wire, history = await paused()
        cred = replace(CRED, account="account-b")
        config = replace(CONFIG, fingerprint=cred.fingerprint)
    adapter, wire, _ = generation(FINAL)
    registry = Registry(adapter)
    registry.adopt(old)
    await asyncio.gather(*registry._retired)
    wire.pending = PENDING
    with pytest.raises(CopilotError, match="sign-in|grant|sign in"):
        await run(registry, [USER, *history], tools=TOOLS, cred=cred, config=config)
    assert "resume" not in names(wire) and "create" not in names(wire) and wire.replies == []
    sid = first(old_wire, "create")["session_id"]
    assert ("delete", sid) in wire.calls  # the refused pause is abandoned


@pytest.mark.asyncio
async def test_changed_settings_use_the_gated_rebuild_not_resume():
    registry, wire, _, _, history = await adopted(FINAL)
    wire.pending = PENDING
    fallback = replace(CONFIG, model=("other", None))
    done = await run(registry, [USER, *history], tools=TOOLS, config=fallback)
    assert done.choices[0].message.content == "final"
    assert "resume" not in names(wire) and wire.replies == []
    assert first(wire, "create")["model"] == "other"
    assert first(wire, "session.sendMessages")["messages"] == []


@pytest.mark.asyncio
async def test_runtime_death_during_delivery_keeps_the_pause_for_the_next_runtime():
    adapter, old_wire, _ = generation(PAUSE)
    old = Registry(adapter)
    response = await run(old, tools=TOOLS)
    history = results(response, content="executed")
    old_wire.die_on_reply = True
    with pytest.raises(CopilotError) as caught:
        await run(old, [USER, *history], tools=TOOLS)
    assert caught.value.status_code == 503 and not caught.value.terminal
    sid = first(old_wire, "create")["session_id"]
    state = old.sessions["sid"]
    assert state.suspended and state.pending and not state.dirty
    assert "delete" not in names(old_wire) and "abort" not in names(old_wire)
    adapter, wire, _ = generation(FINAL)
    wire.batch_size, wire.pending = 1, PENDING
    registry = Registry(adapter)
    registry.adopt(old)
    done = await run(registry, [USER, *history], tools=TOOLS)
    assert done.choices[0].message.content == "final"
    assert first(wire, "resume")["session_id"] == sid and [r["requestId"] for r in wire.replies] == ["req-1"]


@pytest.mark.asyncio
async def test_runtime_dying_during_resume_keeps_the_pause_suspended():
    registry, wire, client, _, history = await adopted(FINAL)

    async def dies(*args, **kwargs):
        wire._transport_closed = True
        raise ConnectionError("stdio closed")

    client.resume_session = dies
    with pytest.raises(CopilotError) as caught:
        await run(registry, [USER, *history], tools=TOOLS)
    assert caught.value.status_code == 503 and not caught.value.terminal
    state = registry.sessions["sid"]
    assert state.suspended and state.pending and not state.dirty and not state.busy


@pytest.mark.asyncio
async def test_adoption_orphans_idle_and_interrupted_sessions():
    adapter, old_wire, _ = generation(PAUSE, FINAL)
    old = Registry(adapter)
    await run(old, tools=TOOLS, key="paused")
    await run(old, tools=TOOLS, key="idle")
    paused_sid, idle_sid = [p["session_id"] for n, p in old_wire.calls if n == "create"]
    old_wire._transport_closed = True
    new_adapter, wire, _ = generation()
    registry = Registry(new_adapter)
    registry.adopt(old)
    await asyncio.gather(*registry._retired)
    assert list(registry.sessions) == ["paused"] and registry.sessions["paused"].suspended
    assert ("delete", idle_sid) in wire.calls and ("delete", paused_sid) not in wire.calls
    assert not old.sessions
    # The prune after adoption excludes the suspended pause.
    dry = next(p for n, p in wire.calls if n == "sessions.pruneOld")
    assert dry["dryRun"] is True and paused_sid in dry["excludeSessionIds"] and dry["includeNamed"] is False


@pytest.mark.asyncio
async def test_prune_dry_run_first_and_skips_if_a_pending_session_is_listed():
    adapter, wire, _ = generation(PAUSE)
    registry = Registry(adapter)
    await run(registry, tools=TOOLS)
    sid = first(wire, "create")["session_id"]
    wire.candidates = ["stale-1"]
    await registry.prune()
    dry, real = [p for n, p in wire.calls if n == "sessions.pruneOld"]
    assert dry["dryRun"] is True and real["dryRun"] is False
    for params in (dry, real):
        assert sid in params["excludeSessionIds"] and params["olderThanDays"] == 1
    wire.calls.clear()
    wire.candidates = ["stale-1", sid]  # a runtime that ignored the exclusion
    await registry.prune()
    assert [p["dryRun"] for n, p in wire.calls if n == "sessions.pruneOld"] == [True]


@pytest.mark.asyncio
async def test_abandoned_suspended_pause_is_deleted():
    registry, wire, _, old_wire, _ = await adopted()
    sid = first(old_wire, "create")["session_id"]
    await registry.close()
    assert ("delete", sid) in wire.calls and "resume" not in names(wire)
    assert not registry.held()


# --- Runtime generations share one home ------------------------------------------------------

def test_generations_share_one_home_and_resume_across_a_crash(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    stale = root / ("run-" + "0" * 32)
    stale.mkdir(parents=True)
    gens = []

    async def start(base, env, timeout):
        adapter, wire, _ = generation(*([PAUSE] if not gens else [FINAL]), base=base)
        if gens:
            wire.batch_size, wire.pending = 1, PENDING
        gens.append((base, adapter, wire))
        return adapter

    monkeypatch.setattr(runtime.SDKAdapter, "start", start)
    manager = runtime.RuntimeManager(root)

    def call(incoming):
        return manager.submit(lambda adapter: run(for_adapter(adapter), incoming, tools=TOOLS)).result(5)

    try:
        response = call(None)
        assert not stale.exists()  # the crashed-Hermes sweep still runs
        history = results(response, content="executed")
        gens[0][2]._transport_closed = True  # the runtime crashed
        done = call([USER, *history])
        assert done.choices[0].message.content == "final"
        (base1, _, wire1), (base2, _, wire2) = gens
        assert base1 == base2 and base1.is_dir()
        sid = first(wire1, "create")["session_id"]
        assert first(wire2, "resume")["session_id"] == sid and "create" not in names(wire2)
    finally:
        manager.close()
    assert list(root.glob("run-*")) == []  # a graceful close removes the home


def test_start_failure_after_a_crash_keeps_the_home(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    gens = []

    async def start(base, env, timeout):
        if len(gens) == 1:
            gens.append(None)
            raise OSError("spawn failed")
        adapter, wire, _ = generation(PAUSE, base=base)
        gens.append(adapter)
        return adapter

    monkeypatch.setattr(runtime.SDKAdapter, "start", start)
    manager = runtime.RuntimeManager(root)
    try:
        manager.submit(lambda adapter: run(for_adapter(adapter), tools=TOOLS)).result(5)
        home = manager._home.path
        gens[0]._wire._transport_closed = True
        with pytest.raises(OSError):
            manager.submit(lambda adapter: asyncio.sleep(0)).result(5)
        assert manager._home is not None and manager._home.path == home and home.is_dir()
        third = manager.submit(lambda adapter: asyncio.sleep(0, adapter)).result(5)
        assert third is gens[2] and "sid" in third.registry.sessions  # still carried
    finally:
        manager.close()
