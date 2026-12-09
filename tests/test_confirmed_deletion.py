"""A recorded tool pause is dropped only once the runtime confirms its
session's deletion (docs/DESIGN.md#cancellation-contract).

Every way of abandoning a pause (superseded by a new turn, a catalog denial,
an invalidation, a reattached session whose pending list doesn't match, a
cancelled resume, a resumed session refusing a result, a runtime loss or a
new runtime generation) keeps its SDK session ID, Hermes key and full batch
until the delete is confirmed. Until then the session's requests get the
retryable session_held and nothing is rebuilt or sent beside it; the
deletion is retried and, once confirmed, the session carries on."""
import ast
import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from copilot_sdk import sdk_compat
from copilot_sdk.errors import CopilotError
from copilot_sdk.facade import _Ticket
from copilot_sdk.registry import Registry
from test_handback import CONFIG, CRED, event, results
from test_resume import FINAL, PAUSE, PENDING, TOOLS, USER, adopted, generation, names, run

HELD = (503, "copilot_session_held", False)
NEW = [USER, {"role": "user", "content": "new turn"}]
# The SDK calls that open or feed a replacement session.
REPLACEMENT = {"create", "session.history.importConversation", "session.sendMessages"}
REGISTRY = Path(__file__).resolve().parents[1] / "plugin" / "copilot_sdk" / "registry.py"


async def request(registry, incoming):
    try:
        response = await run(registry, incoming, tools=TOOLS)
    except CopilotError as exc:
        return exc.status_code, exc.code, exc.terminal
    return response.choices[0].message.content


def same_pause(registry, state, sid, batch):
    """The pause is kept as it was recorded: its Hermes key, SDK session ID
    and full batch, protected from collection and pruning."""
    return (registry.sessions.get("sid") is state and state.handle is not None
            and state.handle[0] == sid and state.pending == batch and "sid" in registry.held()
            and sid in registry.protected())


def fail_delete(monkeypatch, client, wire, sid, outcome):
    """The runtime refuses (or never answers) deleting *sid*, and reports it
    in use from then on. Returns a function that restores a working delete."""
    delete = client.delete_session
    monkeypatch.setattr(sdk_compat, "_CLEANUP_TIMEOUT", 0.05)

    async def bad_delete(target):
        if target != sid:
            return await delete(target)
        wire.calls.append((f"delete_{outcome}", target))
        wire.held = [sid]
        if outcome == "timeout":
            await asyncio.Future()
        raise RuntimeError("fixture: SDK delete RPC rejected")

    monkeypatch.setattr(client, "delete_session", bad_delete)

    def restore():
        monkeypatch.setattr(client, "delete_session", delete)
        wire.held = []

    return restore


def replacement(wire, start):
    return sorted(set(names(wire)[start:]) & REPLACEMENT)


# --- Unconfirmed deletion keeps the pause ----------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("case,outcome", [
    ("live_supersession", "refused"), ("live_supersession", "timeout"),
    ("live_invalidate", "refused"), ("attached_resume_mismatch", "refused"),
    ("attached_resume_cancel", "timeout"), ("suspended_supersession", "timeout"),
    ("resumed_reply_refused", "refused"), ("live_catalog_cleanup", "refused"),
])
async def test_pause_drop_requires_confirmed_delete(monkeypatch, case, outcome):
    if case.startswith("live_"):
        adapter, wire, client = generation(PAUSE, FINAL)
        registry = Registry(adapter)
        history = results(await run(registry, tools=TOOLS))
    else:
        registry, wire, client, _, history = await adopted(FINAL)
    state = registry.sessions["sid"]
    sid, batch = state.handle[0], dict(state.pending)
    start = len(wire.calls)
    fail_delete(monkeypatch, client, wire, sid, outcome)
    try:
        if case == "attached_resume_cancel":
            entered = asyncio.Event()
            call = wire.request

            async def block_listing(method, params):
                if method == "session.tools.listPendingRequests":
                    entered.set()
                    await asyncio.Future()
                return await call(method, params)

            monkeypatch.setattr(wire, "request", block_listing)
            ticket = _Ticket("fixed", "sid", True)
            task = asyncio.create_task(run(registry, [USER, *history], tools=TOOLS, ticket=ticket))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                assert sid in registry.adapter.attached_sessions()
                ticket.cancelled.set()
                task.cancel()
                # The cancelled request stays cancelled...
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            retained = same_pause(registry, state, sid, batch)
            # ...and the guard stays for the session's next request.
            reply = await request(registry, NEW)
        elif case in {"live_invalidate", "live_catalog_cleanup"}:
            if case == "live_invalidate":
                await registry.invalidate("sid")
            else:
                assert await registry.reject("sid", CONFIG.fingerprint, NEW) is True
            retained = same_pause(registry, state, sid, batch)
            reply = await request(registry, NEW)
        else:
            if case == "resumed_reply_refused":
                wire.pending, wire.accept = PENDING, False
            # Otherwise the default empty pending list mismatches the batch on resume.
            handback = case in {"attached_resume_mismatch", "resumed_reply_refused"}
            reply = await request(registry, [USER, *history] if handback else NEW)
            retained = same_pause(registry, state, sid, batch)
        actions = names(wire)[start:]
        assert f"delete_{outcome}" in actions
        assert [item["requestId"] for item in wire.replies] == (["req-1"] if case == "resumed_reply_refused" else [])
        assert (retained, reply, replacement(wire, start)) == (True, HELD, [])
    finally:
        await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["invalidate_after_runtime_loss", "adopt_interrupted_pause"])
async def test_runtime_replacement_cannot_lose_unconfirmed_pause(case):
    old_adapter, old_wire, _ = generation(PAUSE)
    old = Registry(old_adapter)
    original = _Ticket("fixed", "sid", True)
    await run(old, tools=TOOLS, ticket=original)
    state = old.sessions["sid"]
    sid, batch = state.handle[0], dict(state.pending)
    old_wire._transport_closed = True
    if case == "invalidate_after_runtime_loss":
        # No runtime to confirm the deletion: not a confirmation.
        await old.invalidate("sid", ticket=original)
    else:
        original.cancelled.set()
    assert same_pause(old, state, sid, batch)

    adapter, wire, _ = generation(FINAL)
    wire.held = [sid]
    registry = Registry(adapter)
    registry.adopt(old)
    await asyncio.gather(*registry._retired)
    try:
        assert same_pause(registry, state, sid, batch) and state.abandoned
        assert await request(registry, NEW) == HELD
        actions = names(wire)
        assert "delete" not in actions and "resume" not in actions and not wire.replies
        assert not set(actions) & REPLACEMENT
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_no_runtime_is_not_a_confirmed_delete_of_a_suspended_pause():
    registry, wire, _, _, _ = await adopted()
    try:
        state = registry.sessions["sid"]
        sid, batch = state.handle[0], dict(state.pending)
        wire._transport_closed = True
        await registry.invalidate("sid")
        assert "delete" not in names(wire) and same_pause(registry, state, sid, batch)
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_catalog_denial_with_another_fingerprint_keeps_an_unconfirmed_pause(monkeypatch):
    adapter, wire, client = generation(PAUSE, FINAL)
    registry = Registry(adapter)
    try:
        await run(registry, tools=TOOLS)
        state = registry.sessions["sid"]
        sid, batch = state.handle[0], dict(state.pending)
        fail_delete(monkeypatch, client, wire, sid, "refused")
        other = replace(CRED, account="account-b").fingerprint
        # True: the facade fails the request with session_held, not the denial.
        assert await registry.reject("sid", other, NEW) is True
        assert same_pause(registry, state, sid, batch) and state.abandoned
        assert not state.busy
    finally:
        await registry.close()


# --- Confirmed deletion releases it ----------------------------------------------------------

@pytest.mark.asyncio
async def test_confirmed_delete_of_a_live_pause_lets_the_new_turn_run():
    adapter, wire, _ = generation(PAUSE, FINAL)
    registry = Registry(adapter)
    try:
        await run(registry, tools=TOOLS)
        sid = registry.sessions["sid"].handle[0]
        start = len(wire.calls)
        assert await request(registry, NEW) == "final"
        actions = names(wire)[start:]
        assert actions.index("abort") < actions.index("delete") < actions.index("create")
        assert ("delete", sid) in wire.calls and registry.sessions["sid"].handle[0] != sid
    finally:
        await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("case,outcome", [
    ("live_supersession", "refused"), ("live_supersession", "timeout"),
    ("suspended_supersession", "timeout"), ("resumed_reply_refused", "refused"),
])
async def test_a_held_pause_is_released_once_a_later_delete_is_confirmed(monkeypatch, case, outcome):
    if case.startswith("live_"):
        adapter, wire, client = generation(PAUSE, FINAL)
        registry = Registry(adapter)
        history = results(await run(registry, tools=TOOLS))
    else:
        registry, wire, client, _, history = await adopted(FINAL)
    state = registry.sessions["sid"]
    sid, batch = state.handle[0], dict(state.pending)
    restore = fail_delete(monkeypatch, client, wire, sid, outcome)
    try:
        if case == "resumed_reply_refused":
            wire.pending, wire.accept = PENDING, False
            assert await request(registry, [USER, *history]) == HELD
            wire.accept = True
        else:
            assert await request(registry, NEW) == HELD
        # Retried while still held: still nothing sent beside it.
        start = len(wire.calls)
        assert await request(registry, NEW) == HELD
        assert same_pause(registry, state, sid, batch) and replacement(wire, start) == []
        restore()
        assert await request(registry, NEW) == "final"
        actions = names(wire)[start:]
        assert actions.index("delete") < actions.index("create")
        assert ("delete", sid) in wire.calls and "sid" in registry.sessions
        assert registry.sessions["sid"].handle[0] != sid and sid not in registry.protected()
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_the_interrupt_watcher_retries_an_abandoned_pause(monkeypatch):
    adapter, wire, client = generation(PAUSE)
    registry = Registry(adapter)
    try:
        await run(registry, tools=TOOLS)
        state = registry.sessions["sid"]
        sid, batch = state.handle[0], dict(state.pending)
        restore = fail_delete(monkeypatch, client, wire, sid, "refused")
        await registry.invalidate("sid")
        assert same_pause(registry, state, sid, batch) and state.abandoned
        # Still held: the watcher's retry keeps it.
        state.held_at = float("-inf")
        registry.check_interrupts()
        await asyncio.gather(*registry._stops.values())
        assert same_pause(registry, state, sid, batch) and ("delete", sid) not in wire.calls
        restore()
        state.held_at = float("-inf")
        registry.check_interrupts()
        await asyncio.gather(*registry._stops.values())
        assert ("delete", sid) in wire.calls
        assert not state.pending and state.handle is None and not state.abandoned
        assert "sid" not in registry.held() and sid not in registry.protected()
    finally:
        await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [True, False])
async def test_the_next_runtime_generation_retries_an_abandoned_pause(monkeypatch, held):
    """The intent to abandon survives a runtime loss: the next generation
    never resumes the pause, only deletes it once the delete is confirmed."""
    old_adapter, old_wire, old_client = generation(PAUSE)
    old = Registry(old_adapter)
    await run(old, tools=TOOLS)
    state = old.sessions["sid"]
    sid, batch = state.handle[0], dict(state.pending)
    fail_delete(monkeypatch, old_client, old_wire, sid, "refused")
    assert await request(old, NEW) == HELD and state.abandoned
    old_wire._transport_closed = True

    adapter, wire, _ = generation(FINAL)
    wire.held = [sid] if held else []
    registry = Registry(adapter)
    registry.adopt(old)
    await asyncio.gather(*registry._retired)
    try:
        if held:
            assert same_pause(registry, state, sid, batch) and state.abandoned
            assert await request(registry, NEW) == HELD and "delete" not in names(wire)
            wire.held = []
        else:
            # The adoption cleanup confirmed the delete.
            assert ("delete", sid) in wire.calls and not state.pending and "sid" not in registry.held()
        assert await request(registry, NEW) == "final"
        actions = names(wire)
        assert "resume" not in actions and not wire.replies
        assert actions.index("delete") < actions.index("create")
    finally:
        await registry.close()


# --- The registry entry stays the pause's until its deletion is confirmed ----------------------

class GuardedSessions(dict):
    """registry.sessions that records every replacement or removal of an
    entry still holding a recorded pause (its handle and batch): the pause's
    Hermes key must keep pointing at it until its deletion is confirmed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.displaced = []

    def _check(self, key, new=None):
        old = self.get(key)
        if old is not None and old is not new and old.pending and old.handle is not None:
            self.displaced.append((key, old.handle[0]))

    def __setitem__(self, key, value):
        self._check(key, value)
        super().__setitem__(key, value)

    def __delitem__(self, key):
        self._check(key)
        super().__delitem__(key)

    def pop(self, key, *default):
        self._check(key)
        return super().pop(key, *default)


async def request_with(registry, incoming, config):
    try:
        response = await run(registry, incoming, config=config, tools=TOOLS)
    except CopilotError as exc:
        return exc.status_code, exc.code, exc.terminal
    return response.choices[0].message.content


@pytest.mark.asyncio
@pytest.mark.parametrize("release", ["request", "watcher", "confirmed"])
async def test_a_cancelled_tier_rollback_keeps_the_candidate_indexed_until_its_delete_is_confirmed(
        monkeypatch, release):
    """A superseded Fusion tier candidate paused on tools: the request rolling
    it back is cancelled while the candidate's delete is in flight. The
    cleanup goes on in its own task; the prior tier is put back only once
    the candidate's deletion is confirmed. A refused delete keeps the
    candidate (with its prior tier) under its Hermes key, and nothing is
    created, imported or sent beside it until a later delete is confirmed."""
    single = event("session.fusion_resolved", pattern="single", phasePlan=[])
    adapter, wire, client = generation([single, *FINAL], [single, *PAUSE], [single, *FINAL])
    registry = Registry(adapter)
    registry.sessions = guarded = GuardedSessions()
    standard = replace(CONFIG, model=("fusion", "standard"))
    high = replace(CONFIG, model=("fusion", "high"))
    in_delete, settle = asyncio.Event(), asyncio.Event()
    original_delete = client.delete_session
    supersede = None
    try:
        await run(registry, config=standard, tools=TOOLS)
        previous = registry.sessions["sid"]
        attempted = [*previous.known, {"role": "user", "content": "try high"}]
        paused = await run(registry, attempted, config=high, tools=TOOLS)
        candidate = registry.sessions["sid"]
        sid, batch = candidate.handle[0], dict(candidate.pending)
        assert candidate.previous is previous and same_pause(registry, candidate, sid, batch)
        refused = release != "confirmed"

        async def delete(target):
            if target == sid:
                in_delete.set()
                await settle.wait()
                if refused:
                    wire.held = [sid]
                    wire.calls.append(("delete_refused", sid))
                    raise RuntimeError("fixture: SDK delete RPC rejected")
            return await original_delete(target)

        monkeypatch.setattr(client, "delete_session", delete)
        incoming = [*attempted, *results(paused), {"role": "user", "content": "supersede"}]
        start = len(wire.calls)
        supersede = asyncio.create_task(run(registry, incoming, config=standard, tools=TOOLS))
        await asyncio.wait_for(in_delete.wait(), 2)
        supersede.cancel()
        with pytest.raises(asyncio.CancelledError):
            await supersede
        # Cancellation propagated, but the cleanup still owns the candidate:
        # the prior tier isn't exposed, and nothing else touches it.
        assert same_pause(registry, candidate, sid, batch) and candidate.closing is not None
        assert await registry.reject("sid", CRED.fingerprint) is True
        await registry.invalidate("sid")
        candidate.held_at = float("-inf")
        registry.check_interrupts()
        assert not registry._stops and same_pause(registry, candidate, sid, batch)
        settle.set()
        await asyncio.gather(*registry._closing.get("sid", ()), return_exceptions=True)
        assert candidate.closing is None
        if not refused:
            assert ("delete", sid) in wire.calls and registry.sessions["sid"] is previous
            assert await request_with(registry, incoming, standard) == "final"
            actions = names(wire)[start:]
            assert actions.index("delete") < actions.index("create")
            assert guarded.displaced == []
            return
        # Refused: the candidate keeps its key, SDK ID, full batch and prior tier.
        assert ("delete_refused", sid) in wire.calls and ("delete", sid) not in wire.calls
        assert same_pause(registry, candidate, sid, batch) and candidate.previous is previous
        assert await request_with(registry, incoming, standard) == HELD
        assert same_pause(registry, candidate, sid, batch) and replacement(wire, start) == []
        # Once the delete is confirmed, the same key carries on.
        monkeypatch.setattr(client, "delete_session", original_delete)
        wire.held = []
        if release == "watcher":
            candidate.held_at = float("-inf")
            registry.check_interrupts()
            await asyncio.gather(*registry._stops.values())
            assert ("delete", sid) in wire.calls and registry.sessions["sid"] is previous
        assert await request_with(registry, incoming, standard) == "final"
        assert ("delete", sid) in wire.calls and not candidate.pending and sid not in registry.protected()
        actions = names(wire)[start:]
        assert actions.index("delete") < actions.index("create")
        assert guarded.displaced == []
    finally:
        settle.set()
        if supersede is not None and not supersede.done():
            supersede.cancel()
            await asyncio.gather(supersede, return_exceptions=True)
        await registry.close()


def test_the_guard_catches_a_displaced_pause():
    class State:
        def __init__(self, pending, handle):
            self.pending, self.handle = pending, handle

    guarded = GuardedSessions(a=State({"x": 1}, ("sid-a", None)), b=State({}, None), c=State({"y": 1}, ("c", 1)))
    guarded["a"] = State({}, None)
    guarded["b"] = State({}, None)
    del guarded["c"]
    assert guarded.displaced == [("a", "sid-a"), ("c", "c")]


def _session_index_writes(tree):
    """Function of every statement in *tree* that replaces or removes an entry
    of ``self.sessions`` (item assignment or ``del``, ``pop``/``popitem``/
    ``clear``/``update``/``setdefault``, or rebinding the dict)."""
    found = []

    def is_sessions(node):
        return isinstance(node, ast.Attribute) and node.attr == "sessions"

    def visit(node, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for target in targets:
                for element in (target.elts if isinstance(target, ast.Tuple) else [target]):
                    if is_sessions(element) or (isinstance(element, ast.Subscript) and is_sessions(element.value)):
                        found.append(function)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and is_sessions(node.func.value)
                and node.func.attr in {"pop", "popitem", "clear", "update", "setdefault"}):
            found.append(function)
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, None)
    return found


def test_only_known_sites_replace_a_session_entry():
    """Each site that replaces or removes a registry entry keeps a recorded
    pause indexed: __init__ (empty), adopt (a key not yet held here), collect
    (_collectable excludes pauses), _run (after the old state's confirmed
    discard, or staging over an idle tier), _restore (only once the candidate
    holds no handle) and close (the plugin's teardown, the documented
    exception). A new site must make the same argument; GuardedSessions
    checks it at runtime."""
    tree = ast.parse(REGISTRY.read_text())
    assert sorted(set(_session_index_writes(tree))) == ["__init__", "_restore", "_run", "adopt", "close", "collect"]
    stray = ast.parse("def a(self, key):\n    self.sessions[key] = None\n"
                      "def b(self, key):\n    del self.sessions[key]\n"
                      "def c(self, key):\n    self.sessions.pop(key)\n")
    assert _session_index_writes(stray) == ["a", "b", "c"]


# --- One helper drops pause state ------------------------------------------------------------

def _clears_pause_state(tree):
    """(function, line) of every statement in *tree* that clears a recorded
    pause's handle or batch: ``x.pending.clear()`` (or ``pop``/``popitem``),
    ``del x.pending``, ``x.pending = ...`` or ``x.handle = None`` (also in a
    tuple assignment). The one allowed reassignment of ``pending`` is the
    round advance in ``_run`` (a dict built from the new pending calls)."""
    found = []

    def visit(node, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = node.func.value
            if (node.func.attr in {"clear", "pop", "popitem"} and isinstance(owner, ast.Attribute)
                    and owner.attr == "pending"):
                found.append((function, node.lineno))
        if isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr in {"pending", "handle"}:
                    found.append((function, node.lineno))
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                pairs = ([(target, node.value)] if not isinstance(target, ast.Tuple) else
                         list(zip(target.elts, node.value.elts)) if isinstance(node.value, ast.Tuple) else
                         [(element, None) for element in target.elts])
                for element, value in pairs:
                    if not isinstance(element, ast.Attribute):
                        continue
                    if element.attr == "pending" and not (function == "_run" and isinstance(value, ast.DictComp)):
                        found.append((function, node.lineno))
                    if element.attr == "handle" and (value is None or (isinstance(value, ast.Constant)
                                                                       and value.value is None)):
                        found.append((function, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, None)
    return found


def test_only_the_forget_helper_clears_a_pause():
    tree = ast.parse(REGISTRY.read_text())
    assert {function for function, _ in _clears_pause_state(tree)} == {"_forget"}
    # The check itself catches a stray clear.
    stray = ast.parse("def elsewhere(state):\n    state.pending.clear()\n"
                      "def other(state):\n    state.dirty, state.handle = True, None\n"
                      "def third(state):\n    state.pending = {}\n")
    assert [function for function, _ in _clears_pause_state(stray)] == ["elsewhere", "other", "third"]
