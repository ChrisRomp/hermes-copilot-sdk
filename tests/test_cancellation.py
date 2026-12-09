"""Cancellation contract, session options and runtime context-event logging (docs/DESIGN.md)."""

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from copilot_sdk import sdk_compat


class Wire:
    _transport_closed = False
    notification_handler = None

    def __init__(self, calls):
        self.calls = calls

    def set_notification_handler(self, handler):
        self.notification_handler = handler

    def emit(self, sid, row):
        self.notification_handler("session.event", {"sessionId": sid, "event": row})

    async def request(self, method, params):
        self.calls.append((method, params))


def make_adapter(*, abort_result=True, idle_on_abort="root", idle_delay=0.0):
    """idle_on_abort: 'root' emits root idle, 'child' only a sub-agent idle, None nothing."""
    calls = []
    wire = Wire(calls)

    class Session:
        def __init__(self, sid):
            self.sid = sid
            self.rpc = self

        async def abort(self, request):
            assert type(request).__name__ == "AbortRequest"
            calls.append(("abort", self.sid))

            async def later():
                await asyncio.sleep(idle_delay)
                if idle_on_abort == "child":
                    wire.emit(self.sid, {"type": "session.idle", "agentId": "sub", "data": {}})
                elif idle_on_abort == "root":
                    calls.append(("idle", self.sid))
                    wire.emit(self.sid, {"type": "session.idle", "data": {"aborted": True}})

            if idle_on_abort:
                asyncio.get_running_loop().create_task(later())
            return SimpleNamespace(success=abort_result, error=None if abort_result else "refused")

        async def disconnect(self):
            calls.append(("disconnect", self.sid))

    class Client:
        _cli_process = SimpleNamespace(poll=lambda: None)

        async def create_session(self, **options):
            calls.append(("create", options))
            return Session(options["session_id"])

        async def delete_session(self, sid):
            calls.append(("delete", sid))

    return sdk_compat.SDKAdapter(Client(), wire, Path("/isolated")), wire, calls


async def open_busy(adapter):
    handle = await adapter.open_session("token", model="fixed", fusion_tier=None, reasoning_effort=None,
                                        system=None, history=[])
    adapter._lifecycles[handle[0]].busy()  # as advance() does before sending
    return handle


def names(calls):
    return [name for name, _ in calls if name != "create"]


@pytest.mark.asyncio
async def test_abort_waits_for_root_idle_before_disconnect():
    adapter, _, calls = make_adapter(idle_delay=0.05)
    handle = await open_busy(adapter)
    await adapter.drop_session(handle, abort=True)
    assert names(calls) == ["abort", "idle", "disconnect", "delete"]
    assert not adapter._lifecycles


@pytest.mark.asyncio
async def test_already_idle_session_is_not_awaited(monkeypatch):
    monkeypatch.setattr(sdk_compat, "_SETTLE_TIMEOUT", 5)
    adapter, _, calls = make_adapter(idle_on_abort=None)
    handle = await adapter.open_session("token", model="fixed", fusion_tier=None, reasoning_effort=None,
                                        system=None, history=[])
    loop = asyncio.get_running_loop()
    started = loop.time()
    await adapter.drop_session(handle, abort=True)
    assert loop.time() - started < 1
    assert names(calls) == ["disconnect", "delete"]


@pytest.mark.asyncio
async def test_idle_before_abort_is_recognised(monkeypatch):
    monkeypatch.setattr(sdk_compat, "_SETTLE_TIMEOUT", 5)
    adapter, wire, calls = make_adapter(idle_on_abort=None)
    handle = await open_busy(adapter)
    wire.emit(handle[0], {"type": "session.idle", "data": {}})  # turn ended before cancel
    await asyncio.wait_for(adapter.drop_session(handle, abort=True), 1)
    assert names(calls) == ["disconnect", "delete"]


@pytest.mark.asyncio
async def test_idle_timeout_logs_and_continues(monkeypatch, caplog):
    monkeypatch.setattr(sdk_compat, "_SETTLE_TIMEOUT", 0.05)
    adapter, _, calls = make_adapter(idle_on_abort="child")  # sub-agent idle doesn't settle
    handle = await open_busy(adapter)
    with caplog.at_level(logging.WARNING, logger=sdk_compat.__name__):
        await asyncio.wait_for(adapter.drop_session(handle, abort=True), 2)
    assert names(calls) == ["abort", "disconnect", "delete"]
    assert "did not reach idle" in caplog.text


@pytest.mark.asyncio
async def test_rejected_abort_is_logged_and_not_awaited(monkeypatch, caplog):
    monkeypatch.setattr(sdk_compat, "_SETTLE_TIMEOUT", 5)
    adapter, _, calls = make_adapter(abort_result=False, idle_on_abort=None)
    handle = await open_busy(adapter)
    with caplog.at_level(logging.WARNING, logger=sdk_compat.__name__):
        await asyncio.wait_for(adapter.drop_session(handle, abort=True), 1)
    assert names(calls) == ["abort", "disconnect", "delete"]
    assert "abort refused by runtime" in caplog.text and "(refused)" in caplog.text


@pytest.mark.asyncio
async def test_session_options_reach_create_session():
    from copilot import AutopilotOptions

    adapter, _, calls = make_adapter()
    await adapter.open_session("token", model="fusion", fusion_tier=None, reasoning_effort=None,
                               system=None, history=[])
    create = calls[0][1]
    assert create["state"] == {"infinite_sessions": {"enabled": False}}
    assert create["execution"] == {"autopilot": AutopilotOptions(continuation_enabled=False)}


@pytest.mark.asyncio
async def test_context_events_logged_and_counted(caplog):
    adapter, wire, _ = make_adapter()
    sid, _ = await adapter.open_session("token", model="fusion", fusion_tier=None, reasoning_effort=None,
                                        system=None, history=[])
    seen = []
    adapter._callbacks[sid] = seen.append
    rows = [
        {"type": "session.compaction_start", "data": {}},
        {"type": "session.compaction_complete",
         "data": {"switchTargetModel": "model-b", "targetPromptTokenLimit": 64000}},
        {"type": "session.truncation", "data": {}},
        {"type": "session.context_cleared", "data": {}},
        {"type": "session.compaction_start", "agentId": "sub", "data": {}},
        {"type": "session.compaction_start", "data": {}},
    ]
    with caplog.at_level(logging.INFO, logger=sdk_compat.__name__):
        for row in rows:
            wire.emit(sid, row)
    assert adapter.context_events(sid) == {
        "session.compaction_start": 2, "session.compaction_complete": 1,
        "session.truncation": 1, "session.context_cleared": 1,
    }
    assert "switch_target_model=model-b target_prompt_token_limit=64000" in caplog.text
    assert seen == rows  # forwarded unchanged; logging only
