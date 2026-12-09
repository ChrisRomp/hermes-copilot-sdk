"""Release guards for waiting tool pauses (docs/DESIGN.md#tool-hand-back,
#upgrades-restart-the-gateway, #resume-after-a-runtime-loss): an identical
retry is not a new turn, even after the turn was rebuilt; cleanup outlives
the request that started it; a settled Fusion round's ledger outlives its
state until the grant decision; a session another loaded copy of the plugin
or another runtime process holds is never touched (retryable 503); a copy
never starts beside an older one that still holds sessions; and cancelling a
resume settles what it attached."""
import asyncio
from dataclasses import replace
import importlib
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

from copilot_sdk import copies, facade, runtime, sdk_compat
from copilot_sdk.errors import CopilotError
from copilot_sdk.facade import _Ticket
from test_handback import (COMPACTED_HEAD, CONFIG, CRED, FUSION, GRANTLESS, NUDGE, USER, _empty_stop,
                           _fusion_ticket, _single_pause, event, results, run)
from test_resume import ARGS, FINAL, PAUSE, PENDING, TOOLS, adopted, first, generation, names

from copilot_sdk.registry import Registry

NEXT = {"role": "user", "content": "Something else"}
SENDS = {"create", "resume", "session.sendMessages", "session.history.importConversation"}


def _variant(change):
    """The same canonical input rerouted: other model or settings, a refreshed
    token of the same grant, or another account entirely."""
    if change == "model":
        return replace(CONFIG, model=("other", None)), CRED
    if change == "settings":
        return replace(CONFIG, system="changed", effort="high", parallel=False), CRED
    if change == "refreshed":
        cred = replace(CRED, token="offline-refreshed")
        return replace(CONFIG, fingerprint=cred.fingerprint), cred
    if change == "account":
        cred = replace(CRED, account="account-b")
        return replace(CONFIG, fingerprint=cred.fingerprint), cred
    return CONFIG, CRED


# --- 1. An identical retry of a waiting pause is not a new turn ------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["same", "model", "settings", "refreshed", "account"])
@pytest.mark.parametrize("suspended", [False, True], ids=["live", "suspended"])
async def test_identical_retry_of_a_waiting_pause_sends_nothing(suspended, change):
    key = "retry"
    if suspended:
        reg, wire, _, _, history = await adopted(FINAL, key=key)
        wire.pending = PENDING
    else:
        adapter, wire, _ = generation(PAUSE, FINAL)
        reg = Registry(adapter)
        history = results(await run(reg, key=key, tools=TOOLS), content="executed")
    state = reg.sessions[key]
    original = list(state.pending)
    config, cred = _variant(change)
    before = list(wire.calls)
    try:
        with pytest.raises(CopilotError) as caught:
            await run(reg, [USER], key=key, config=config, cred=cred, tools=TOOLS)
        assert caught.value.code == "copilot_tool_pause_waiting" and caught.value.terminal
        # Nothing created, resumed, sent or handed back; no new tool call ID.
        assert wire.calls == before and not wire.replies
        assert reg.sessions[key] is state and list(state.pending) == original
        assert state.suspended is suspended and not state.dirty
        # The pause is still recoverable by its exact hand-back.
        done = await run(reg, [USER, *history], key=key, tools=TOOLS)
        assert done.choices[0].message.content == "final"
        assert [r["requestId"] for r in wire.replies] == ["req-1"]
        assert names(wire).count("create") == (0 if suspended else 1)
        assert names(wire).count("session.sendMessages") == (0 if suspended else 1)
    finally:
        await reg.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["invalidated", "interrupted"])
async def test_same_prompt_after_the_pause_is_cancelled_is_a_new_request(how):
    adapter, wire, _ = generation(PAUSE, FINAL)
    reg = Registry(adapter)
    ticket = _Ticket("fixed", None, False)
    await run(reg, key="again", tools=TOOLS, ticket=ticket)
    if how == "invalidated":
        await reg.invalidate("again")
    else:
        ticket.cancelled.set()
    try:
        done = await run(reg, [USER], key="again", tools=TOOLS)
        assert done.choices[0].message.content == "final"
        assert names(wire).count("session.sendMessages") == 2 and not wire.replies
        # No lasting fence: the turn after it runs normally too.
        assert not reg.sessions["again"].pending
    finally:
        await reg.close()


@pytest.mark.asyncio
async def test_catalog_denial_of_an_identical_retry_keeps_the_pause():
    adapter, wire, _ = generation(PAUSE, FINAL)
    reg = Registry(adapter)
    history = results(await run(reg, key="deny", tools=TOOLS), content="executed")
    state = reg.sessions["deny"]
    other = replace(CRED, account="account-b").fingerprint
    try:
        await reg.reject("deny", other, [USER])
        assert state.pending and state.handle is not None and "abort" not in names(wire)
        done = await run(reg, [USER, *history], key="deny", tools=TOOLS)
        assert done.choices[0].message.content == "final"
    finally:
        await reg.close()


@pytest.mark.asyncio
async def test_catalog_denial_of_a_new_turn_still_closes_the_pause():
    adapter, wire, _ = generation(PAUSE)
    reg = Registry(adapter)
    await run(reg, key="deny-new", tools=TOOLS)
    state = reg.sessions["deny-new"]
    await reg.reject("deny-new", replace(CRED, account="account-b").fingerprint, [USER, NEXT])
    assert not state.pending and state.dirty and "abort" in names(wire)
    assert "deny-new" not in reg.held()


PAUSE2 = [
    event("assistant.message", content="", toolRequests=[{"toolCallId": "call-2", "name": "probe", "arguments": ARGS}]),
    event("external_tool.requested", requestId="req-2", toolCallId="call-2", toolName="probe", arguments=ARGS,
          hasHandler=False),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("rebuild", ["compacted", "fallback"])
async def test_identical_retry_is_refused_after_the_turn_was_rebuilt(rebuild):
    """The turn's original request still identifies it after a same-turn
    rebuild (compression, Hermes's fallback model) opened a new pause."""
    adapter, wire, _ = generation(PAUSE, PAUSE2, FINAL)
    reg = Registry(adapter)
    try:
        history = results(await run(reg, key="rebuilt", tools=TOOLS), content="executed")
        if rebuild == "compacted":
            incoming, config = [*COMPACTED_HEAD, *history], CONFIG
        else:
            incoming, config = [USER, *history], replace(CONFIG, model=("other", None))
        second = await run(reg, incoming, key="rebuilt", config=config, tools=TOOLS)
        assert second.choices[0].finish_reason == "tool_calls" and names(wire).count("create") == 2
        before = list(wire.calls)
        retries = [[USER], COMPACTED_HEAD] if rebuild == "compacted" else [[USER]]
        for retry in retries:
            with pytest.raises(CopilotError) as caught:
                await run(reg, retry, key="rebuilt", tools=TOOLS)
            assert caught.value.code == "copilot_tool_pause_waiting"
        # Refused before any SDK call: no new session, send or tool batch.
        assert wire.calls == before and not wire.replies
        assert reg.sessions["rebuilt"].pending
        # After genuine cancellation the same request is a new one.
        await reg.invalidate("rebuilt")
        done = await run(reg, [USER], key="rebuilt", tools=TOOLS)
        assert done.choices[0].message.content == "final"
        assert names(wire).count("create") == 3 and not wire.replies
    finally:
        await reg.close()


# --- 2. Cleanup outlives the request that started it ------------------------------------------

@pytest.mark.asyncio
async def test_cancelling_the_request_does_not_cut_its_cleanup_short(monkeypatch):
    adapter, wire, _ = generation(PAUSE, FINAL)
    reg = Registry(adapter)
    await run(reg, key="cleanup", tools=TOOLS)
    sid = first(wire, "create")["session_id"]
    entered, release = asyncio.Event(), asyncio.Event()
    drop = adapter.drop_session

    async def blocked(handle, **options):
        entered.set()
        await release.wait()
        return await drop(handle, **options)

    monkeypatch.setattr(adapter, "drop_session", blocked)
    # A new turn supersedes the pause: its abort, disconnect and delete block.
    superseding = asyncio.create_task(run(reg, [USER, NEXT], key="cleanup", tools=TOOLS))
    following = None
    try:
        await asyncio.wait_for(entered.wait(), 2)
        superseding.cancel()
        with pytest.raises(asyncio.CancelledError):
            await superseding
        # Its cleanup still runs, and the session stays held until it ends.
        assert "cleanup" in reg._closing and "cleanup" in reg.held()
        following = asyncio.create_task(run(reg, [USER, NEXT], key="cleanup", tools=TOOLS))
        await asyncio.sleep(0.05)
        assert not following.done() and names(wire).count("create") == 1  # waits for the cleanup
        release.set()
        done = await asyncio.wait_for(following, 2)
        assert done.choices[0].message.content == "final"
        assert [n for n, p in wire.calls if p == sid] == ["abort", "disconnect", "delete"]
        assert "cleanup" not in reg._closing and "cleanup" not in reg.held()
    finally:
        release.set()
        for task in (superseding, following):
            if task is not None:
                await asyncio.gather(task, return_exceptions=True)
        await reg.close()


# --- 3. A settled Fusion empty stop keeps its ledger until the grant decision -----------------

@pytest.mark.asyncio
@pytest.mark.parametrize("grant", ["recorded", "missing"])
async def test_empty_stop_ledger_survives_collection_and_keeps_the_grant_gate(grant):
    cred = CRED if grant == "recorded" else GRANTLESS
    reg, wire, assistant, replies = await _empty_stop(FINAL, cred=cred)
    config = replace(FUSION, fingerprint=cred.fingerprint)
    nudged = [USER, assistant, *replies[:-1], dict(replies[-1], content=replies[-1]["content"] + NUDGE)]
    # Unrelated pressure collects the idle state; the ledger stays.
    limit, reg.limit = reg.limit, 0
    await reg.collect()
    reg.limit = limit
    assert "sid" not in reg.sessions and "sid" in reg._ledgers and "sid" in reg.held()
    before = len(wire.calls)
    try:
        if grant == "missing":
            for _ in range(2):  # a refusal keeps the ledger: the repeat is judged the same way
                with pytest.raises(CopilotError, match="no recorded grant"):
                    await run(reg, nudged, config=config, cred=cred, tools=("fixture_lookup",),
                              ticket=_fusion_ticket())
            assert not {n for n, _ in wire.calls[before:]} & SENDS and "sid" in reg._ledgers
        else:
            done = await run(reg, nudged, config=config, cred=cred, tools=("fixture_lookup",),
                             ticket=_fusion_ticket())
            assert done.choices[0].message.content == "final" and len(wire.replies) == 1
            assert names(wire).count("create") == 2 and wire.calls[-1][1]["messages"] == []
            assert "sid" not in reg._ledgers
    finally:
        await reg.close()


# --- 4. Another loaded copy of the plugin is never touched (upgrade = restart) ----------------

@pytest.fixture
def copies_pair(monkeypatch):
    """This checkout loaded twice in one process, as Hermes's hot reload
    leaves it: the main ``copilot_sdk`` is the old copy, a reloaded package
    is the new one. ``hold`` makes an old-copy registry visible the way a
    running copy is: its manager's loop thread."""
    name = "reloaded_copilot_sdk"
    package = ModuleType(name)
    package.__path__ = [str(Path(facade.__file__).parent)]
    monkeypatch.setitem(sys.modules, name, package)
    managers = []

    def hold(registry, *, build=None, legacy=False):
        kind = runtime.RuntimeManager
        if legacy:
            class RuntimeManager(runtime.RuntimeManager):  # a copy from before held_keys and build
                held_keys = None
                build = None
            kind = RuntimeManager
        manager = kind(Path("/isolated"))
        if legacy:
            manager._adapter = SimpleNamespace(registry=registry)
        else:
            manager._carried = registry
        if build is not None:
            manager.build = build
        manager._loop = asyncio.new_event_loop()
        manager._thread = threading.Thread(target=manager._serve, name="copilot-sdk", daemon=True)
        managers.append(manager)
        manager._thread.start()
        return manager

    try:
        yield SimpleNamespace(registry=importlib.import_module(f"{name}.registry"),
                              facade=importlib.import_module(f"{name}.facade"),
                              runtime=importlib.import_module(f"{name}.runtime"),
                              profile=importlib.import_module(f"{name}.profile"),
                              account_usage=importlib.import_module(f"{name}.account_usage"),
                              copies=importlib.import_module(f"{name}.copies"), hold=hold)
    finally:
        for manager in managers:
            manager._adapter = manager._carried = None
            manager.close()
        for module in tuple(sys.modules):
            if module.startswith(name + "."):
                sys.modules.pop(module, None)


def _key(sid):
    return (str(runtime._hermes_home().resolve()), sid)


async def _held(new, pair, new_wire, key, incoming=None, config=CONFIG, cred=CRED, tools=TOOLS):
    """The new copy refuses with the retryable 503 before creating, sending,
    aborting or deleting anything, and keeps no state for the session."""
    with pytest.raises(Exception) as caught:
        await run(new, incoming, key=key, config=pair.registry.Config(**vars(config)), cred=cred, tools=tools)
    assert getattr(caught.value, "code", None) == "copilot_session_held"
    assert caught.value.status_code == 503 and not caught.value.terminal
    assert "restart the gateway" in str(caught.value)
    assert not set(names(new_wire)) & {*SENDS, "abort", "disconnect", "delete"}
    assert key not in new.sessions and key not in new.held()


@pytest.mark.asyncio
async def test_new_copy_never_touches_the_old_copys_paused_session(copies_pair):
    pair = copies_pair
    key = _key("paused")
    old_adapter, old_wire, _ = generation(PAUSE, FINAL)
    new_adapter, new_wire, _ = generation(FINAL)
    old, new = Registry(old_adapter), pair.registry.Registry(new_adapter)
    history = results(await run(old, key=key, tools=TOOLS), content="executed")
    pair.hold(old, build="0.0.9+old")
    state = old.sessions[key]
    pending, calls = dict(state.pending), list(old_wire.calls)
    try:
        for incoming in ([USER, *history], [USER], [USER, NEXT]):  # hand-back, retry, new turn
            await _held(new, pair, new_wire, key, incoming)
        # The old copy's pause is exactly as it was, and it still finishes there.
        assert old.sessions[key] is state and state.pending == pending and not state.dirty
        assert old_wire.calls == calls
        done = await run(old, [USER, *history], key=key, tools=TOOLS)
        assert done.choices[0].message.content == "final" and key not in old.held()
        # Once the old copy lets go, the new one serves the session.
        done = await run(new, [USER, *history, done.choices[0].message.model_dump(exclude_none=True), NEXT],
                         key=key, config=pair.registry.Config(**vars(CONFIG)))
        assert done.choices[0].message.content == "final"
    finally:
        await asyncio.gather(old.close(), new.close())


@pytest.mark.asyncio
async def test_new_copy_never_runs_beside_an_active_or_settling_turn(copies_pair, monkeypatch):
    pair = copies_pair
    key = _key("active")
    old_adapter, old_wire, _ = generation([])  # the turn never finishes
    new_adapter, new_wire, _ = generation(FINAL)
    old, new = Registry(old_adapter), pair.registry.Registry(new_adapter)
    pair.hold(old)  # the same build: still never two runtimes for one session
    entered, release = asyncio.Event(), asyncio.Event()
    drop = old_adapter.drop_session

    async def blocked(handle, **options):
        entered.set()
        await release.wait()
        return await drop(handle, **options)

    monkeypatch.setattr(old_adapter, "drop_session", blocked)
    call = asyncio.create_task(run(old, key=key))
    try:
        await asyncio.wait_for(old_wire.entered.wait(), 2)
        await _held(new, pair, new_wire, key, tools=())  # running
        call.cancel()
        await asyncio.wait_for(entered.wait(), 2)
        await _held(new, pair, new_wire, key, tools=())  # its cleanup is still settling
        release.set()
        await asyncio.gather(call, return_exceptions=True)
        assert names(old_wire)[-3:] == ["abort", "disconnect", "delete"]
        done = await run(new, key=key, config=pair.registry.Config(**vars(CONFIG)))
        assert done.choices[0].message.content == "final"
    finally:
        release.set()
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        await asyncio.gather(old.close(), new.close())


@pytest.mark.asyncio
async def test_new_copy_leaves_the_old_copys_empty_stop_ledger_alone(copies_pair):
    pair = copies_pair
    key = _key("stop")
    old_adapter, old_wire, _ = generation(
        _single_pause(route=False),
        [event("assistant.message", content="unattributed"), event("session.idle")])
    new_adapter, new_wire, _ = generation(FINAL)
    old, new = Registry(old_adapter), pair.registry.Registry(new_adapter)
    config = replace(FUSION, fingerprint=GRANTLESS.fingerprint)
    tools = ("fixture_lookup",)
    try:
        paused = await run(old, key=key, config=config, cred=GRANTLESS, tools=tools, ticket=_fusion_ticket())
        assistant, *replies = results(paused, content="executed")
        await run(old, [USER, assistant, *replies], key=key, config=config, cred=GRANTLESS, tools=tools,
                  ticket=_fusion_ticket())
        pair.hold(old, build="0.0.9+old")
        nudged = [USER, assistant, *replies[:-1], dict(replies[-1], content=replies[-1]["content"] + NUDGE)]
        # The nudged retry never escapes the grant gate by landing on a copy with no ledger.
        await _held(new, pair, new_wire, key, nudged, config=config, cred=GRANTLESS, tools=tools)
        with pytest.raises(CopilotError, match="no recorded grant"):
            await run(old, nudged, key=key, config=config, cred=GRANTLESS, tools=tools, ticket=_fusion_ticket())
        await _held(new, pair, new_wire, key, nudged, config=config, cred=GRANTLESS, tools=tools)
    finally:
        await asyncio.gather(old.close(), new.close())


@pytest.mark.asyncio
async def test_a_legacy_copy_is_seen_through_its_sessions(copies_pair):
    pair = copies_pair
    key = _key("legacy")
    old_adapter, _, _ = generation(PAUSE)
    new_adapter, new_wire, _ = generation(FINAL)
    old, new = Registry(old_adapter), pair.registry.Registry(new_adapter)
    try:
        history = results(await run(old, key=key, tools=TOOLS), content="executed")
        pair.hold(old, legacy=True)
        await _held(new, pair, new_wire, key, [USER, *history])
        assert pair.copies.upgrade_pending(key[0])
    finally:
        await asyncio.gather(old.close(), new.close())


@pytest.mark.asyncio
async def test_new_copy_refuses_to_start_beside_an_older_copy_holding_sessions(copies_pair, monkeypatch):
    pair = copies_pair
    key = _key("gate")
    old_adapter, _, _ = generation(PAUSE)
    old = Registry(old_adapter)
    history = results(await run(old, key=key, tools=TOOLS), content="executed")
    manager = pair.hold(old, build="0.0.9+old")
    client = pair.facade.LazyFacade(api_key="ghu_fixture_native", asynchronous=False)

    def create():
        return client.chat.completions.create(model="fixed", messages=[USER, *history], tools=[],
                                              extra_body={"_copilot_sdk": {"session_id": key[1]}})

    try:
        assert not pair.runtime.manager.started
        with pytest.raises(Exception) as caught:
            await asyncio.to_thread(create)
        assert getattr(caught.value, "code", None) == "copilot_restart_required"
        assert caught.value.status_code == 503 and not caught.value.terminal
        assert "Restart the gateway" in str(caught.value)
        assert not pair.runtime.manager.started  # no second runtime was started
        # Only an older or different build holding this Hermes home's sessions gates.
        assert not pair.copies.upgrade_pending("/other-home")
        manager.build = pair.copies.BUILD
        assert not pair.copies.upgrade_pending(key[0])
        manager.build = "0.0.9+old"
        old.sessions[key].pending.clear()
        assert not pair.copies.upgrade_pending(key[0])
    finally:
        await old.close()


def test_a_started_copy_is_not_gated(copies_pair, monkeypatch):
    pair = copies_pair
    # This copy's runtime home exists: its runtime already started.
    monkeypatch.setattr(pair.runtime.manager, "_home", object())
    monkeypatch.setattr(pair.copies, "upgrade_pending", lambda home: pytest.fail("checked after start"))

    reached = []

    def echo(*_args):
        reached.append(True)
        raise RuntimeError("past the gate")

    monkeypatch.setattr(pair.facade, "_take_echo", echo)
    client = pair.facade.LazyFacade(api_key="ghu_fixture_native", asynchronous=False)
    with pytest.raises(Exception) as caught:
        client.chat.completions.create(model="fixed", messages=[USER],
                                       extra_body={"_copilot_sdk": {"session_id": "started"}})
    assert reached and getattr(caught.value, "code", None) != "copilot_restart_required"


@pytest.mark.asyncio
async def test_no_caller_starts_a_runtime_beside_an_older_copy_holding_sessions(copies_pair, monkeypatch):
    # The gate is at runtime start, not only in the chat facade: Hermes's
    # credentialed metadata lookups (context length, model list) and the quota
    # read start nothing either, and fall back to their non-runtime answers.
    pair = copies_pair
    key = _key("metadata")
    old = Registry(generation(PAUSE)[0])
    await run(old, key=key, tools=TOOLS)
    pair.hold(old, build="0.0.9+old")
    started = []

    async def start(*args):
        started.append(args)
        raise AssertionError("a second runtime was started")

    monkeypatch.setattr(pair.runtime.SDKAdapter, "start", start)
    binding = lambda *_: SimpleNamespace(resolve=lambda: CRED, rejected=lambda credential, error: error)
    monkeypatch.setattr(pair.profile.auth, "CredentialBinding", binding)
    monkeypatch.setattr(pair.profile, "cached_models", lambda *_: None)
    catalog = SimpleNamespace(context_length=lambda model: 10000, selectable_ids=lambda: ["fixed"])

    async def get_models(*args, **kwargs):
        return catalog

    monkeypatch.setattr(pair.profile, "get_models", get_models)
    monkeypatch.setattr(pair.account_usage.auth, "quota_credential", lambda api_key: (CRED, 42))
    provider = pair.profile.profile
    try:
        assert await asyncio.to_thread(provider.live_context_length, "fixed", api_key="ghu_fixture_native") is None
        assert await asyncio.to_thread(provider.fetch_models, api_key="ghu_fixture_native") is None
        usage = await asyncio.to_thread(pair.account_usage.fetch, base_url=pair.profile.BASE_URL,
                                        api_key="ghu_fixture_native")
        assert usage.unavailable_reason == "Could not read Copilot account quota."
        refused = await asyncio.to_thread(pair.runtime.manager.submit, get_models)
        error = refused.exception(timeout=1)
        assert (error.status_code, error.code, error.terminal) == (503, "copilot_restart_required", False)
        assert not pair.runtime.manager.started and not started  # nothing was started
        # The older copy lets go: the gate opens.
        old.sessions[key].pending.clear()
        assert not await asyncio.to_thread(pair.runtime.manager.start_refused)
    finally:
        pair.runtime.manager.close()
        await old.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("old_holds", [True, False], ids=["gated", "control"])
async def test_a_queued_start_is_gated_again_when_it_actually_starts(copies_pair, monkeypatch, old_holds):
    # The gate's ordering boundary is the actual first start, not submission:
    # requests submitted while the older copy held nothing, whose start runs
    # only after it took a pause, start nothing beside it. Checked against the
    # submitter's Hermes home; the metadata lookup still falls back gracefully.
    pair = copies_pair
    key = _key("queued")
    old = Registry(generation(PAUSE)[0])
    pair.hold(old, build="0.0.9+old")
    manager = pair.runtime.manager
    started, queued, release = [], threading.Event(), threading.Event()

    async def start(*args):
        started.append(args)
        raise AssertionError("a second runtime was started")

    monkeypatch.setattr(pair.runtime.SDKAdapter, "start", start)
    serve = manager._serve

    def delayed():
        # The worker thread is scheduled late: everything submitted is queued.
        queued.set()
        release.wait(5)
        serve()

    monkeypatch.setattr(manager, "_serve", delayed)
    monkeypatch.setattr(pair.profile.auth, "CredentialBinding",
                        lambda *_: SimpleNamespace(resolve=lambda: CRED, rejected=lambda credential, error: error))
    monkeypatch.setattr(pair.profile, "cached_models", lambda *_: None)

    async def get_models(*args, **kwargs):
        return SimpleNamespace(context_length=lambda model: 10000)

    monkeypatch.setattr(pair.profile, "get_models", get_models)
    provider = pair.profile.profile
    lookup = None
    try:
        assert not pair.copies.upgrade_pending(key[0])  # idle: submission passes the early check
        lookup = asyncio.create_task(asyncio.to_thread(provider.live_context_length, "fixed",
                                                       api_key="ghu_fixture_native"))
        assert await asyncio.to_thread(queued.wait, 5)
        submitted = await asyncio.to_thread(manager.submit, get_models)
        assert manager._home is None and not started and not submitted.done()
        if old_holds:
            await run(old, key=key, tools=TOOLS)  # the older copy takes a pause meanwhile
            assert pair.copies.upgrade_pending(key[0])
        release.set()
        error = await asyncio.to_thread(submitted.exception, 5)
        context = await lookup
        if old_holds:
            assert (error.status_code, error.code, error.terminal) == (503, "copilot_restart_required", False)
            assert context is None and not started and manager._home is None
            assert old.sessions[key].pending  # the older copy's turn is untouched
        else:
            # Nothing held at the actual start either: the runtime starts.
            assert isinstance(error, AssertionError) and started
    finally:
        release.set()
        if lookup is not None:
            await asyncio.gather(lookup, return_exceptions=True)
        manager.close()
        await old.close()


def test_one_admission_lock_for_every_copy(copies_pair):
    assert copies_pair.copies.admission() is copies.admission()
    assert copies_pair.copies.BUILD == copies.BUILD  # the same files, the same build


# --- 5. A session another runtime process holds is left alone --------------------------------

async def _suspended(cred):
    """A pause made under *cred* whose runtime died, adopted by the next generation."""
    old_adapter, old_wire, _ = generation(PAUSE)
    old = Registry(old_adapter)
    config = replace(CONFIG, fingerprint=cred.fingerprint)
    history = results(await run(old, tools=TOOLS, cred=cred, config=config), content="executed")
    old_wire._transport_closed = True
    adapter, wire, _ = generation(FINAL)
    wire.batch_size = 1
    registry = Registry(adapter)
    registry.adopt(old)
    await asyncio.gather(*registry._retired)
    return registry, wire, old_wire, history, config


@pytest.mark.asyncio
@pytest.mark.parametrize("request_kind", ["handback", "fallback", "new_turn", "staged", "grantless"])
async def test_a_foreign_held_session_is_never_resumed_dropped_or_rebuilt_beside(request_kind):
    cred = GRANTLESS if request_kind == "grantless" else CRED
    registry, wire, old_wire, history, config = await _suspended(cred)
    sid = first(old_wire, "create")["session_id"]
    wire.pending, wire.held = PENDING, [sid]
    state = registry.sessions["sid"]
    incoming = [USER, *history]
    if request_kind == "fallback":
        config = replace(CONFIG, model=("other", None))  # Hermes's fallback model, same results
    elif request_kind == "new_turn":
        incoming = [USER, NEXT]
    elif request_kind == "staged":
        state.turn.output.mode = "staged"  # an exact hand-back of a staged Fusion phase
    with pytest.raises(CopilotError) as caught:
        # A grantless native sign-in's exact hand-back would be refused, and
        # the pause abandoned, if this process held it: it doesn't.
        await run(registry, incoming, config=config, cred=cred, tools=TOOLS)
    assert caught.value.code == "copilot_session_held"
    assert caught.value.status_code == 503 and not caught.value.terminal
    assert not set(names(wire)) & {*SENDS, "abort", "disconnect", "delete", "session.tools.listPendingRequests"}
    assert not wire.replies
    assert state.suspended and state.handle == (sid, None) and state.pending and not state.dirty
    assert sid in registry.protected() and "sid" in registry.held()
    if request_kind in {"staged", "grantless"}:
        await registry.close()
        return
    # Once the other process lets go, the exact hand-back resumes it.
    wire.held = []
    done = await run(registry, [USER, *history], tools=TOOLS)
    assert done.choices[0].message.content == "final"
    assert [r["requestId"] for r in wire.replies] == ["req-1"] and "create" not in names(wire)


async def _late_suspended(kind):
    """A suspended pause (staged Fusion phase, grantless native sign-in, or
    ordinary) whose session another runtime process is first reported to hold
    by the deletion guard: every earlier in-use check saw none."""
    staged = kind == "staged"
    cred = GRANTLESS if kind == "grantless" else CRED
    config = replace(FUSION if staged else CONFIG, fingerprint=cred.fingerprint)
    ticket = _fusion_ticket if staged else (lambda: None)
    trace = [event("session.fusion_resolved", pattern="cascade"), *PAUSE] if staged else PAUSE
    old_adapter, old_wire, _ = generation(trace)
    old = Registry(old_adapter)
    history = results(await run(old, config=config, cred=cred, tools=TOOLS, ticket=ticket()), content="executed")
    old_wire._transport_closed = True
    adapter, wire, _ = generation(FINAL)
    wire.batch_size, wire.pending = 1, PENDING
    registry = Registry(adapter)
    registry.adopt(old)
    await asyncio.gather(*registry._retired)
    sid = first(old_wire, "create")["session_id"]
    late = SimpleNamespace(on=True, checks=[])
    request = wire.request

    async def checked(method, params):
        if method == "sessions.checkInUse":
            late.checks.append(list(wire.held))
        return await request(method, params)

    drop = adapter.drop_session

    async def deletion_guard(handle, *args, **kwargs):
        if late.on:
            wire.held = [sid]  # the holder becomes visible only now
        return await drop(handle, *args, **kwargs)

    wire.request, adapter.drop_session = checked, deletion_guard
    return registry, wire, sid, history, config, cred, ticket, late


@pytest.mark.asyncio
@pytest.mark.parametrize("request_kind", ["staged", "grantless", "new_turn", "fallback"])
async def test_a_hold_first_reported_by_the_deletion_guard_keeps_the_pause(request_kind):
    registry, wire, sid, history, config, cred, ticket, late = await _late_suspended(request_kind)
    state = registry.sessions["sid"]
    assert state.suspended and (state.turn.output.mode == "staged") == (request_kind == "staged")
    incoming = [USER, *history]
    if request_kind == "fallback":
        config = replace(CONFIG, model=("other", None))  # Hermes's fallback model, same results
    elif request_kind == "new_turn":
        incoming = [USER, NEXT]
    try:
        for attempt in range(2):  # and its retry, while the hold lasts
            with pytest.raises(CopilotError) as caught:
                await run(registry, incoming, config=config, cred=cred, tools=TOOLS, ticket=ticket())
            assert (caught.value.status_code, caught.value.code, caught.value.terminal) == (
                503, "copilot_session_held", False)
            assert late.checks[0] == [] and wire.held == [sid]
            # Nothing local was dropped: the pause and its batch are intact,
            # and nothing was imported, sent, aborted or deleted beside it.
            assert registry.sessions["sid"] is state
            assert state.suspended and state.handle == (sid, None) and state.pending and not state.dirty
            assert not state.busy and not registry._owners
            assert not set(names(wire)) & {*SENDS, "abort", "disconnect", "delete"} and not wire.replies
            assert sid in registry.protected() and "sid" in registry.held()
        # The other process lets go: the kept pause recovers as it would have.
        late.on, wire.held = False, []
        if request_kind == "grantless":
            with pytest.raises(CopilotError, match="no recorded grant"):
                await run(registry, [USER, *history], config=config, cred=cred, tools=TOOLS)
            assert not set(names(wire)) & SENDS and not wire.replies
        elif request_kind == "staged":
            done = await run(registry, [USER, *history], config=config, cred=cred, tools=TOOLS, ticket=ticket())
            assert done.choices[0].message.content == "final" and ("delete", sid) in wire.calls
            assert first(wire, "create")["session_id"] != sid
            assert first(wire, "session.sendMessages")["messages"] == [] and not wire.replies
        else:
            done = await run(registry, [USER, *history], tools=TOOLS)
            assert done.choices[0].message.content == "final"
            assert [r["requestId"] for r in wire.replies] == ["req-1"] and "create" not in names(wire)
    finally:
        await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["cancel", "reject"])
async def test_a_late_hold_keeps_a_cancelled_or_rejected_pause(path):
    registry, wire, sid, history, config, cred, ticket, late = await _late_suspended("ordinary")
    state = registry.sessions["sid"]
    try:
        if path == "cancel":
            await registry.invalidate("sid")
            assert state.held_at > float("-inf")  # the interrupt watcher backs off
        else:
            await registry.reject("sid", ("other-account",), [USER, NEXT])
        assert registry.sessions["sid"] is state and not state.busy
        assert state.suspended and state.handle == (sid, None) and state.pending and not state.dirty
        assert not set(names(wire)) & {*SENDS, "abort", "disconnect", "delete"} and not wire.replies
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_closing_leaves_a_foreign_held_session_in_place():
    registry, wire, _, old_wire, _ = await adopted()
    sid = first(old_wire, "create")["session_id"]
    wire.held = [sid]
    await registry.close()
    assert ("delete", sid) not in wire.calls and "abort" not in names(wire)
    assert sid in registry.protected()  # never pruned by this registry
    assert ("sessions.checkInUse", {"sessionIds": [sid]}) in wire.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("hold", ["transient", "persistent", "absent"])
async def test_a_hold_reported_when_an_ordinary_resume_fails_keeps_the_pause(hold):
    # The first in-use check is clear and the SDK can't attach; the failed
    # attach's own deletion guard then sees the hold (later checks may not).
    registry, wire, client, old_wire, history = await adopted(FINAL)
    sid = first(old_wire, "create")["session_id"]
    state = registry.sessions["sid"]
    batch, prior = dict(state.pending), state.ticket
    client.resume_error = RuntimeError("fixture: resume failed before attaching")
    checks, request = [], wire.request

    async def checked(method, params):
        if method == "sessions.checkInUse":
            index = len(checks)
            wire.held = [sid] if (hold == "persistent" and index >= 1) or (hold == "transient" and index == 1) else []
            checks.append(bool(wire.held))
        return await request(method, params)

    wire.request = checked
    incoming = [USER, *history]
    try:
        if hold == "absent":
            # Control: no hold, so the failed resume rebuilds with the results.
            done = await run(registry, incoming, tools=TOOLS)
            assert done.choices[0].message.content == "final"
            assert first(wire, "session.sendMessages")["messages"] == [] and not wire.replies
            # The failed attach's confirmed deletion ends the pause; nothing deletes it again.
            assert names(wire).count("delete") == 1
            return
        with pytest.raises(CopilotError) as caught:
            await run(registry, incoming, tools=TOOLS)
        assert (caught.value.status_code, caught.value.code, caught.value.terminal) == (
            503, "copilot_session_held", False)
        assert checks == [False, True]  # nothing rechecked it after the guard's report
        assert registry.sessions["sid"] is state and state.handle == (sid, None)
        assert state.pending == batch and state.ticket is prior and state.suspended and not state.dirty
        assert not set(names(wire)) & {"create", "session.history.importConversation", "session.sendMessages",
                                       "delete", "abort"} and not wire.replies
        # Released: the exact hand-back resumes the original call.
        wire.request, wire.held, wire.pending, client.resume_error = request, [], PENDING, None
        done = await run(registry, incoming, tools=TOOLS)
        assert done.choices[0].message.content == "final"
        assert [r["requestId"] for r in wire.replies] == ["req-1"] and "create" not in names(wire)
    finally:
        await registry.close()


REPLACEMENT = {"create", "session.history.importConversation", "session.sendMessages"}


def _kept(registry, state, sid, batch, prior):
    """The pause is exactly as it was: same state, handle, ticket and batch."""
    return (registry.sessions["sid"] is state and state.handle == (sid, None) and state.ticket is prior
            and state.pending == batch and state.suspended and not state.dirty and not state.busy)


async def _held_handback(registry, wire, incoming):
    with pytest.raises(CopilotError) as caught:
        await run(registry, incoming, tools=TOOLS)
    assert (caught.value.status_code, caught.value.code, caught.value.terminal) == (503, "copilot_session_held", False)
    assert not set(names(wire)) & REPLACEMENT and not wire.replies


async def _released(registry, wire, incoming):
    """The holder lets go: the exact hand-back resumes the original call."""
    wire.held, wire.pending = [], PENDING
    done = await run(registry, incoming, tools=TOOLS)
    assert done.choices[0].message.content == "final"
    assert [r["requestId"] for r in wire.replies] == ["req-1"] and not set(names(wire)) & REPLACEMENT


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["preflight", "deletion_guard"])
async def test_a_cancelled_in_use_check_keeps_the_pause(monkeypatch, stage):
    # Cancelled while sessions.checkInUse is awaited, before anything
    # attached: in the first check, or in a failed attach's deletion guard.
    # Nothing confirmed a deletion, so the pause is kept as it is.
    registry, wire, client, old_wire, history = await adopted(FINAL)
    sid = first(old_wire, "create")["session_id"]
    state = registry.sessions["sid"]
    batch, prior = dict(state.pending), state.ticket
    if stage == "deletion_guard":
        client.resume_error = RuntimeError("fixture: resume failed before attaching")
    entered, request, checks = asyncio.Event(), wire.request, []
    blocked = 0 if stage == "preflight" else 1

    async def blocking(method, params):
        if method == "sessions.checkInUse":
            checks.append(params)
            if len(checks) - 1 == blocked:
                entered.set()
                await asyncio.Future()
        return await request(method, params)

    monkeypatch.setattr(wire, "request", blocking)
    incoming = [USER, *history]
    attempt = asyncio.create_task(run(registry, incoming, tools=TOOLS))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        wire.held, wire.pending = [sid], PENDING  # another runtime process holds it, and keeps holding it
        attempt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await attempt  # still surfaces as a cancellation
        assert _kept(registry, state, sid, batch, prior) and not registry._owners
        for _ in range(2):  # every hand-back while the hold lasts
            await _held_handback(registry, wire, incoming)
            assert _kept(registry, state, sid, batch, prior)
        assert not set(names(wire)) & {"delete", "abort", "disconnect"}
        monkeypatch.setattr(wire, "request", request)
        client.resume_error = None
        await _released(registry, wire, incoming)
    finally:
        if not attempt.done():
            attempt.cancel()
            await asyncio.gather(attempt, return_exceptions=True)
        await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["resume_failure", "invalidate", "supersession"])
async def test_a_refused_delete_keeps_the_pause(monkeypatch, path):
    # The in-use check is clear, then the persisted session gains a holder
    # and the runtime refuses its deletion (the SDK raises): the session is
    # still there, so the pause is kept and nothing is sent beside it.
    registry, wire, client, old_wire, history = await adopted(FINAL)
    sid = first(old_wire, "create")["session_id"]
    state = registry.sessions["sid"]
    batch, prior = dict(state.pending), state.ticket
    client.resume_error = RuntimeError("fixture: resume failed before attaching")
    delete = client.delete_session

    async def refused(session_id):
        if session_id != sid:
            return await delete(session_id)
        wire.calls.append(("delete_refused", session_id))
        wire.held = [sid]
        raise RuntimeError(f"Failed to delete session {session_id}: fixture refusal")

    monkeypatch.setattr(client, "delete_session", refused)
    incoming = [USER, *history]
    try:
        if path == "invalidate":
            await registry.invalidate("sid")
            assert state.held_at > float("-inf")  # the interrupt watcher backs off
            assert _kept(registry, state, sid, batch, prior)
            await _held_handback(registry, wire, incoming)  # the next hand-back
        else:
            # A failed resume of the exact hand-back, or a new turn superseding the pause.
            await _held_handback(registry, wire, incoming if path == "resume_failure" else [USER, NEXT])
        assert names(wire).count("delete_refused") == 1
        assert _kept(registry, state, sid, batch, prior) and sid in registry.protected()
        assert not set(names(wire)) & {"delete", "abort", "disconnect"}
        monkeypatch.setattr(client, "delete_session", delete)
        client.resume_error = None
        await _released(registry, wire, incoming)
    finally:
        await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["refused", "timeout"])
async def test_an_unconfirmed_delete_leaves_an_unattached_session_in_place(monkeypatch, outcome):
    adapter, wire, client = generation()
    monkeypatch.setattr(sdk_compat, "_CLEANUP_TIMEOUT", 0.05)

    async def unconfirmed(session_id):
        wire.calls.append(("delete", session_id))
        if outcome == "timeout":
            await asyncio.Future()
        raise RuntimeError(f"Failed to delete session {session_id}: Unknown error")

    monkeypatch.setattr(client, "delete_session", unconfirmed)
    assert await adapter.drop_session(("persisted", None), abort=False) is False
    assert ("delete", "persisted") in wire.calls
    # An attached one's failed delete is still logged and reported as dropped,
    # unless the caller needs the deletion confirmed.
    assert await adapter.drop_session(("attached", SimpleNamespace(disconnect=_noop)), abort=False) is True
    assert await adapter.drop_session(("attached", SimpleNamespace(disconnect=_noop)), abort=False,
                                      confirm=True) is False


async def _noop():
    return None


# --- 6. Cancelling a resume settles what it attached -----------------------------------------

@pytest.mark.asyncio
async def test_cancel_during_pending_listing_settles_the_attached_session(monkeypatch):
    registry, wire, _, old_wire, history = await adopted(key="cancel")
    sid = first(old_wire, "create")["session_id"]
    state = registry.sessions["cancel"]
    entered = asyncio.Event()
    request = wire.request

    async def blocked(method, params):
        if method == "session.tools.listPendingRequests":
            entered.set()
            await asyncio.Future()
        return await request(method, params)

    monkeypatch.setattr(wire, "request", blocked)
    ticket = _Ticket("fixed", "cancel", True)
    task = asyncio.create_task(run(registry, [USER, *history], key="cancel", tools=TOOLS, ticket=ticket))
    await asyncio.wait_for(entered.wait(), 2)
    assert sid in registry.adapter.attached_sessions()
    ticket.cancelled.set()
    task.cancel()
    await registry.invalidate("cancel", ticket=ticket)  # the facade's cancel targets this attempt
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not registry._closing
    assert sid not in registry.adapter.attached_sessions()
    assert state.dirty and state.handle is None and not state.suspended and not state.pending
    assert [n for n, p in wire.calls if p == sid] == ["abort", "disconnect", "delete"]
    assert "session.sendMessages" not in names(wire) and not wire.replies
    assert "cancel" not in registry.held()
    await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [True, False], ids=["held", "control"])
async def test_cancel_before_attach_keeps_a_held_pause(monkeypatch, held):
    registry, wire, client, old_wire, history = await adopted(FINAL)
    sid = first(old_wire, "create")["session_id"]
    state = registry.sessions["sid"]
    batch, prior = dict(state.pending), state.ticket
    entered = asyncio.Event()
    resume = client.resume_session

    async def blocked(session_id, **options):
        entered.set()
        await asyncio.Future()

    monkeypatch.setattr(client, "resume_session", blocked)
    incoming = [USER, *history]
    try:
        attempt = asyncio.create_task(run(registry, incoming, tools=TOOLS))
        await asyncio.wait_for(entered.wait(), 2)
        if held:
            wire.held = [sid]  # another runtime process holds it, and keeps holding it
        attempt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await attempt  # still surfaces as a cancellation
        assert not state.busy and not registry._owners
        if not held:
            # Control: the deletion guard saw no hold, so the pause is gone.
            assert ("delete", sid) in wire.calls
            assert state.dirty and state.handle is None and not state.suspended and not state.pending
            return
        assert registry.sessions["sid"] is state and state.handle == (sid, None)
        assert state.pending == batch and state.ticket is prior and state.suspended and not state.dirty
        for _ in range(2):  # every hand-back while the hold lasts
            with pytest.raises(CopilotError) as caught:
                await run(registry, incoming, tools=TOOLS)
            assert (caught.value.status_code, caught.value.code, caught.value.terminal) == (
                503, "copilot_session_held", False)
            assert state.pending == batch and state.suspended and not state.dirty
        assert not set(names(wire)) & {"create", "session.history.importConversation", "session.sendMessages",
                                       "delete", "abort"} and not wire.replies
        # Released: the exact hand-back resumes the original call.
        monkeypatch.setattr(client, "resume_session", resume)
        wire.held, wire.pending = [], PENDING
        done = await run(registry, incoming, tools=TOOLS)
        assert done.choices[0].message.content == "final"
        assert [r["requestId"] for r in wire.replies] == ["req-1"] and "create" not in names(wire)
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_runtime_death_during_pending_listing_keeps_the_pause(monkeypatch):
    registry, wire, _, old_wire, history = await adopted(key="death")
    sid = first(old_wire, "create")["session_id"]
    state = registry.sessions["death"]
    request = wire.request

    async def dying(method, params):
        if method == "session.tools.listPendingRequests":
            wire._transport_closed = True
            raise ConnectionError("stdio closed")
        return await request(method, params)

    monkeypatch.setattr(wire, "request", dying)
    with pytest.raises(CopilotError) as caught:
        await run(registry, [USER, *history], key="death", tools=TOOLS)
    assert caught.value.status_code == 503 and not caught.value.terminal
    assert state.suspended and state.handle == (sid, None) and state.pending and not state.dirty
    assert sid not in registry.adapter.attached_sessions()
    assert not set(names(wire)) & {"abort", "disconnect", "delete", "session.sendMessages"} and not wire.replies
    # The next runtime generation resumes it.
    adapter, third, _ = generation(FINAL)
    third.batch_size, third.pending = 1, PENDING
    successor = Registry(adapter)
    successor.adopt(registry)
    await asyncio.gather(*successor._retired)
    done = await run(successor, [USER, *history], key="death", tools=TOOLS)
    assert done.choices[0].message.content == "final"
    assert [r["requestId"] for r in third.replies] == ["req-1"] and "create" not in names(third)
    await successor.close()
