"""Hand-back guards: a request is admitted only after its session's old
handle was dropped, and a live pause never crosses a native sign-in (grant).
Waiting pauses are never evicted (see test_handback), so only idle sessions
go through the cleanup window here."""
import asyncio
from dataclasses import replace

import pytest

from copilot_sdk import registry as registry_module
from copilot_sdk.auth import SessionCredential
from copilot_sdk.errors import CopilotError
from copilot_sdk.facade import _Ticket
from copilot_sdk.reconcile import canonical
from copilot_sdk.registry import Live
from test_handback import COMPACTED_HEAD, CONFIG, CRED, USER, _paused_parallel, event, fixed, make_registry, results, run

NEXT = {"role": "user", "content": "Next"}


def answer(content):
    return [event("assistant.message", content=content), event("session.idle")]


def fresh_pause():
    trace = list(fixed("parallel"))
    return trace[:max(i for i, row in enumerate(trace) if row["type"] == "external_tool.requested") + 1]


def dispatched(wire, since):
    return [name for name, _ in wire.calls[since:] if name in {"create", "session.sendMessages"}]


async def _blocked_cleanup(how):
    """An idle session, then an expiry whose drop_session of its handle blocks."""
    reg, wire = make_registry(answer("first"), answer("second"))
    await run(reg)
    first = next(p for n, p in wire.calls if n == "create")["session_id"]
    gate, entered = asyncio.Event(), asyncio.Event()
    drop = reg.adapter.drop_session

    async def blocked(handle, *, abort):
        if handle[0] == first:
            entered.set()
            await gate.wait()
        await drop(handle, abort=abort)

    reg.adapter.drop_session = blocked
    reg.ttl = -1
    if how == "watchdog":
        reg.schedule_collection()
        collector = reg._collection
    else:  # TTL expiry found by another Hermes session's request
        wire.rounds.insert(0, answer("other"))
        collector = asyncio.create_task(run(reg, key="other"))
    await entered.wait()
    reg.ttl = 1800
    assert "sid" not in reg.sessions and "sid" in reg._closing
    later = [USER, {"role": "assistant", "content": "first"}, NEXT]
    return reg, wire, later, first, gate, collector


async def _spin(n=50):
    for _ in range(n):
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["watchdog", "request"])
async def test_request_is_not_admitted_before_old_handle_cleanup(how):
    reg, wire, later, first, gate, collector = await _blocked_cleanup(how)
    before = len(wire.calls)
    task = asyncio.create_task(run(reg, later))
    await _spin()
    assert not task.done() and not dispatched(wire, before) and ("delete", first) not in wire.calls
    # The waiting request owns the Hermes session through the window.
    with pytest.raises(CopilotError, match="another request owns"):
        await run(reg, later)
    assert not dispatched(wire, before)
    gate.set()
    done = await task
    await collector
    assert done.choices[0].message.content == "second"
    names = list(wire.calls)
    deleted = names.index(("delete", first))
    creates = [i for i, (n, _) in enumerate(names) if n == "create"]
    assert all(i > deleted for i in creates[1:] if names[i][1]["session_id"] != first)
    assert not reg._closing


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", ["ticket", "task"])
async def test_late_cancel_during_cleanup_window_sends_nothing(cancel):
    reg, wire, later, first, gate, collector = await _blocked_cleanup("watchdog")
    before = len(wire.calls)
    ticket = _Ticket("fixed", None, False)
    task = asyncio.create_task(run(reg, later, ticket=ticket))
    await _spin()
    if cancel == "ticket":
        ticket.cancelled.set()
    else:
        task.cancel()
    await _spin()
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await collector
    assert ("delete", first) in wire.calls  # the old handle's cleanup still completed
    assert not dispatched(wire, before) and not reg._closing and not reg._owners


@pytest.mark.asyncio
async def test_cleanup_wait_is_bounded(monkeypatch):
    monkeypatch.setattr(registry_module, "_CLEANUP_WAIT", 0.05)
    reg, wire, later, first, gate, collector = await _blocked_cleanup("watchdog")
    before = len(wire.calls)
    with pytest.raises(CopilotError, match="previous SDK session is still closing"):
        await run(reg, later)
    assert not dispatched(wire, before) and not reg._owners
    gate.set()
    await collector
    assert ("delete", first) in wire.calls and not reg._closing


@pytest.mark.asyncio
async def test_collection_skips_a_session_whose_request_is_being_admitted():
    reg, _ = make_registry()
    reg.sessions["sid"] = Live(CONFIG, busy=False)
    reg._owners["sid"] = object()
    reg.ttl = -1
    await reg.collect()
    assert "sid" in reg.sessions
    del reg._owners["sid"]
    await reg.collect()
    assert "sid" not in reg.sessions


# Native grant continuity: carrying a pause forward needs the same pool row
# *and* the same sign-in (client ID and grant_id). A same-user re-sign-in keeps
# the row ID but writes a new grant_id (auth.save_device_login).
SIGNED_IN_AGAIN = "sign-in changed during a tool pause"
REFRESHED = SessionCredential("refreshed", CRED.account, grant=CRED.grant)
RESIGNED = SessionCredential("resigned", CRED.account, grant=(CRED.grant[0], "grant-2"))
OTHER_APP = SessionCredential("other-app", CRED.account, grant=("other-client-id", CRED.grant[1]))
OTHER_ACCOUNT = SessionCredential("other-account", "account-b", grant=CRED.grant)
NO_GRANT = SessionCredential("no-grant", CRED.account)


def _on(cred):
    return replace(CONFIG, fingerprint=cred.fingerprint), cred


async def _paused_on(how, after=None):
    """A live paused batch, handed back as is (`live`) or after compression."""
    reg, wire, tools, (assistant, *replies) = await _paused_parallel(after or answer("other"))
    head = COMPACTED_HEAD if how == "compressed" else [USER]
    return reg, wire, tools, [*head, assistant, *replies]


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["live", "compressed"])
@pytest.mark.parametrize("cred", [RESIGNED, OTHER_APP, OTHER_ACCOUNT, NO_GRANT,
                                  replace(RESIGNED, token=CRED.token)],
                         ids=["resigned", "other_app", "other_account", "no_grant", "resigned_same_token"])
async def test_handback_under_another_sign_in_fails_closed(how, cred):
    reg, wire, tools, handback = await _paused_on(how)
    before = len(wire.calls)
    config, cred = _on(cred)
    with pytest.raises(CopilotError, match=SIGNED_IN_AGAIN):
        await run(reg, handback, config=config, cred=cred, tools=tools)
    assert not dispatched(wire, before) and not wire.replies
    assert reg.sessions["sid"].dirty and not reg.sessions["sid"].pending
    # The live pause is gone, so a retry is handled like any stateless
    # provider: rebuilt from its own history under its own sign-in. Nothing
    # is handed back to the old pause and no tool runs again.
    retry_config, retry_cred = _on(REFRESHED)
    done = await run(reg, handback, config=retry_config, cred=retry_cred, tools=tools)
    assert done.choices[0].message.content == "other" and not wire.replies
    assert wire.calls[-1][1]["messages"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["live", "compressed"])
async def test_refresh_within_the_same_grant_still_continues(how):
    after = answer("refreshed")
    reg, wire, tools, handback = await _paused_on(how, after)
    config, cred = _on(REFRESHED)
    done = await run(reg, handback, config=config, cred=cred, tools=tools)
    assert done.choices[0].message.content == "refreshed"
    assert not wire.replies and wire.calls[-1][1]["messages"] == []
    assert [p for n, p in wire.calls if n == "create"][-1]["github"]["token"] == "refreshed"


def _second_pause():
    """The continuation pauses again on a new batch (fresh call and request IDs)."""
    rows = []
    for row in fresh_pause():
        data = dict(row["data"])
        for k in ("toolCallId", "requestId"):
            if k in data:
                data[k] += "-2"
        if "toolRequests" in data:
            data["toolRequests"] = [dict(r, toolCallId=r["toolCallId"] + "-2") for r in data["toolRequests"]]
        rows.append({"type": row["type"], "data": data})
    return rows


@pytest.mark.asyncio
@pytest.mark.parametrize("cred", [RESIGNED, OTHER_ACCOUNT, REFRESHED], ids=["resigned", "other_account", "refreshed"])
async def test_rebuilt_continuation_keeps_the_grant(cred):
    """A pause carried into a rebuilt session (here after a same-grant refresh)
    stays pinned to that grant for its next hand-back."""
    reg, wire, tools, (assistant, *replies) = await _paused_parallel(_second_pause())
    config, first = _on(replace(REFRESHED, token="refreshed-1"))
    paused = await run(reg, [USER, assistant, *replies], config=config, cred=first, tools=tools)
    assert paused.choices[0].finish_reason == "tool_calls" and not wire.replies
    assert reg.sessions["sid"].config.fingerprint == first.fingerprint
    second, *results2 = (canonical(paused.choices[0].message.model_dump(exclude_none=True)),
                         *({"role": "tool", "tool_call_id": c.id, "content": "two"}
                           for c in paused.choices[0].message.tool_calls))
    wire.rounds.append(answer("after both"))
    handback = [USER, assistant, *replies, second, *results2]
    before = len(wire.calls)
    config, cred = _on(cred)
    if cred is REFRESHED:
        done = await run(reg, handback, config=config, cred=cred, tools=tools)
        assert done.choices[0].message.content == "after both" and not wire.replies
        return
    with pytest.raises(CopilotError, match=SIGNED_IN_AGAIN):
        await run(reg, handback, config=config, cred=cred, tools=tools)
    assert not dispatched(wire, before) and not wire.replies


def test_same_grant_rule():
    same = registry_module._same_grant
    assert same(CRED.fingerprint, REFRESHED.fingerprint)
    assert same(CRED.fingerprint, CRED.fingerprint)
    for other in (RESIGNED, OTHER_APP, OTHER_ACCOUNT, NO_GRANT, replace(RESIGNED, token=CRED.token)):
        assert not same(CRED.fingerprint, other.fingerprint)
    # Missing native grant metadata fails closed, even for the unchanged credential.
    assert not same(NO_GRANT.fingerprint, NO_GRANT.fingerprint)
    assert not same(NO_GRANT.fingerprint, replace(NO_GRANT, token="next").fingerprint)
    half = SessionCredential("half", CRED.account, grant=(CRED.grant[0], ""))
    assert not same(half.fingerprint, half.fingerprint)
    explicit = SessionCredential("one", "explicit")
    assert same(explicit.fingerprint, explicit.fingerprint)
    assert not same(explicit.fingerprint, replace(explicit, token="two").fingerprint)
    assert not same(explicit.fingerprint, NO_GRANT.fingerprint)


# A native sign-in without a recorded grant can't prove its pause is still
# that sign-in's, so no hand-back carries it into a replacement SDK session.
NO_RECORDED_GRANT = "no recorded grant"
EXPLICIT = SessionCredential("explicit-token", "explicit")


async def _paused_under(cred, after):
    """A live pause handed back after compression (a rebuild of the live pause)."""
    config, cred = _on(cred)
    tools = ("fixture_lookup", "fixture_label")
    reg, wire = make_registry(fresh_pause(), after)
    pending = await run(reg, config=config, cred=cred, tools=tools)
    assert pending.choices[0].finish_reason == "tool_calls"
    return reg, wire, tools, config, cred, [*COMPACTED_HEAD, *results(pending)]


@pytest.mark.asyncio
async def test_grantless_native_handback_fails_closed():
    reg, wire, tools, config, cred, handback = await _paused_under(NO_GRANT, answer("continued"))
    before = len(wire.calls)
    with pytest.raises(CopilotError, match=NO_RECORDED_GRANT):
        await run(reg, handback, config=config, cred=cred, tools=tools)
    assert not dispatched(wire, before) and not wire.replies
    # An ordinary new user turn under the same credential is not a hand-back.
    wire.rounds[:] = [answer("new turn")]
    done = await run(reg, [USER, {"role": "assistant", "content": "x"}, NEXT], config=config, cred=cred, tools=tools)
    assert done.choices[0].message.content == "new turn"


@pytest.mark.asyncio
async def test_unchanged_explicit_token_handback_still_continues():
    reg, wire, tools, config, cred, handback = await _paused_under(EXPLICIT, answer("continued"))
    done = await run(reg, handback, config=config, cred=cred, tools=tools)
    assert done.choices[0].message.content == "continued"
    assert not wire.replies and wire.calls[-1][1]["messages"] == []
