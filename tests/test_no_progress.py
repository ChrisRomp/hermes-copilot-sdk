"""Silence, liveness pings and the turn cap (docs/DESIGN.md#progress-and-timeouts).

Silence is not a stall: a Fusion judge, a long prefill or a runtime compaction
can send nothing for minutes. During silence the runtime is pinged (one probe per
runtime at a time); a responsive runtime keeps the turn going up to the cap, and
only a runtime that stops answering, or whose process or transport is gone,
fails a turn early.

The no-progress case is a live trace (gemini-4-carbon, reasoning_effort=high, a
1.7K-char review prompt): the runtime emitted only user.message, system.message,
assistant.turn_start and session.tool_baseline, then nothing. Hermes classified a
retryable 504 as transient and resent the identical request 3x per cycle for 5
auto-recovery cycles (~40 minutes), so that ending stays terminal.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from copilot_sdk import sdk_compat
from copilot_sdk.errors import CopilotError, TurnTimeout, classify, map_error
from copilot_sdk.limits import TurnLimits

BOOKKEEPING = ("user.message", "system.message", "assistant.turn_start", "session.tool_baseline")


@pytest.fixture
def fast_pings(monkeypatch):
    monkeypatch.setattr(sdk_compat, "_PING_FLOOR", 0.01)
    monkeypatch.setattr(sdk_compat, "_PING_EVERY", 0.03)
    monkeypatch.setattr(sdk_compat, "_PING_TIMEOUT", 0.03)


class Proc:
    def __init__(self, alive=True):
        self.alive = alive

    def poll(self):
        return None if self.alive else 1


class Wire:
    """Plays ``(delay, type, extra)`` rows after the send; answers pings per ``pong``.

    ``pong``: True answers, None never answers, an exception class raises.
    """

    def __init__(self, rows=(), pong=True, pong_delay=0.0):
        self.rows = rows
        self.pong = pong
        self.pong_delay = pong_delay
        self.notification_handler = None
        self._transport_closed = False
        self.pings = 0
        self.outstanding = self.most_outstanding = 0
        self.player = None

    def set_notification_handler(self, handler):
        self.notification_handler = handler

    async def request(self, method, params):
        if method == "ping":
            assert params == {"message": "hermes-liveness"}
            self.pings += 1
            self.outstanding += 1
            self.most_outstanding = max(self.most_outstanding, self.outstanding)
            try:
                await asyncio.sleep(self.pong_delay)
                if self.pong is None:
                    await asyncio.Event().wait()
                if self.pong is not True:
                    raise self.pong("transport closed")
                return {"message": "pong"}
            finally:
                self.outstanding -= 1
        assert method == "session.sendMessages"
        sid, turn = params["sessionId"], params["clientTurnId"]

        def send(kind, **extra):
            data = {"clientTurnId": turn} if kind == "user.message" else {}
            self.notification_handler("session.event", {"sessionId": sid, "event": {"type": kind, "data": data, **extra}})

        async def play():
            for delay, kind, extra in self.rows:
                await asyncio.sleep(delay)
                send(kind, **extra)

        self.player = asyncio.create_task(play())
        return {}


def rows(*kinds, delay=0.0):
    return [(0.0, "user.message", {}), *((delay, kind, {}) for kind in kinds if kind != "user.message")]


def _run(wire, limits, *, alive=True):
    adapter = sdk_compat.SDKAdapter(SimpleNamespace(_cli_process=Proc(alive)), wire, Path("/isolated"))
    ticks, seen = [], []

    async def go():
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            return await adapter.advance(("sid", object()), prompt="review this", on_event=seen.append,
                                         limits=limits, on_progress=lambda: ticks.append(loop.time()))
        finally:
            go.elapsed = loop.time() - started
            if wire.player is not None:
                wire.player.cancel()

    return adapter, ticks, seen, go


# -- a model that never starts -----------------------------------------------------

def test_model_that_never_starts_on_a_responsive_runtime_is_terminal_at_the_cap(fast_pings):
    wire = Wire(rows(*BOOKKEEPING))
    adapter, ticks, seen, go = _run(wire, TurnLimits(idle=0.1, cap=0.4))
    with pytest.raises(CopilotError) as caught:
        asyncio.run(go())
    err = caught.value
    assert [e["type"] for e in seen] == list(BOOKKEEPING)
    assert go.elapsed >= 0.35  # well past the 0.1 s window: ping answers kept it waiting
    assert wire.pings >= 5 and len(ticks) >= 5  # each answer fed the outer guards
    assert err.status_code == 504 and err.code == "copilot_no_progress" and err.terminal
    assert "reasoning effort" in err.message
    assert map_error(err) is err
    verdict = classify(err, status_code=504)
    assert verdict == {"reason": "timeout", "retryable": False, "should_compress": False,
                       "should_rotate_credential": False, "should_fallback": True}
    assert not adapter._callbacks


def test_events_before_prompt_consumed_are_not_progress(fast_pings):
    # Late events from a previous turn (before our user.message lands) don't count.
    wire = Wire([(0.0, "assistant.message_delta", {}), (0.0, "user.message", {})])
    _, _, _, go = _run(wire, TurnLimits(idle=0.1, cap=0.2))
    with pytest.raises(CopilotError, match="no output"):
        asyncio.run(go())


def test_bookkeeping_is_liveness_not_progress():
    # Bookkeeping keeps the unresponsive-runtime window open but never counts as
    # model progress or feeds the outer guards.
    wire = Wire(rows(*["session.info"] * 12, delay=0.02))
    _, ticks, _, go = _run(wire, TurnLimits(idle=0.08, cap=0.2))
    with pytest.raises(CopilotError) as caught:
        asyncio.run(go())
    assert caught.value.code == "copilot_no_progress"
    assert len(ticks) == 1  # only the turn-start signal


# -- an unresponsive or dead runtime ---------------------------------------------

def test_unanswered_pings_fail_after_the_window_with_a_retryable_timeout(fast_pings):
    wire = Wire(rows("assistant.fusion_phase_started"), pong=None)
    adapter, _, _, go = _run(wire, TurnLimits(idle=0.15, cap=5.0))
    with pytest.raises(TurnTimeout, match="no runtime event or liveness answer for 0.15s"):
        asyncio.run(go())
    assert go.elapsed < 1.0
    assert wire.most_outstanding == 1  # a probe is never stacked on another
    err = map_error(TurnTimeout("no runtime event or liveness answer for 150s"))
    assert (err.status_code, err.code, err.terminal) == (504, "timeout", False)
    assert classify(err, status_code=504) is None
    assert not adapter._callbacks


def test_unresponsive_runtime_before_any_progress_is_not_no_progress(fast_pings):
    # The runtime, not the model, is the problem: keep the retryable timeout.
    wire = Wire(rows(*BOOKKEEPING), pong=None)
    _, _, _, go = _run(wire, TurnLimits(idle=0.1, cap=5.0))
    with pytest.raises(TurnTimeout, match="liveness answer"):
        asyncio.run(go())


def test_failed_ping_on_a_live_runtime_waits_out_the_window(fast_pings):
    wire = Wire(rows("assistant.fusion_phase_started"), pong=RuntimeError)
    _, _, _, go = _run(wire, TurnLimits(idle=0.15, cap=5.0))
    with pytest.raises(TurnTimeout, match="liveness answer for 0.15s"):
        asyncio.run(go())
    assert go.elapsed >= 0.14 and wire.pings >= 2


def test_dead_runtime_fails_at_the_first_failed_ping(fast_pings):
    wire = Wire(rows("assistant.fusion_phase_started"), pong=ConnectionError)
    adapter, _, _, go = _run(wire, TurnLimits(idle=5.0, cap=10.0), alive=False)
    with pytest.raises(ConnectionError, match="runtime exited"):
        asyncio.run(go())
    assert go.elapsed < 0.5 and wire.pings == 1
    err = map_error(ConnectionError("Copilot SDK runtime exited or its stdio connection closed"))
    assert (err.status_code, err.terminal) == (503, False)
    assert not adapter._callbacks


def test_quiet_without_pings_still_names_the_window():
    # The default ping interval is far longer than this tiny window: no probe goes out.
    wire = Wire(rows("assistant.fusion_phase_started"), pong=None)
    _, _, _, go = _run(wire, TurnLimits(idle=0.08, cap=5.0))
    with pytest.raises(TurnTimeout, match="no runtime event or liveness answer for 0.08s"):
        asyncio.run(go())
    assert wire.pings == 0


# -- a silent but responsive runtime ---------------------------------------------

def test_silent_responsive_runtime_keeps_waiting_and_feeds_outer_guards(fast_pings):
    # A Fusion judge or a runtime compaction: nothing at all for 4x the window.
    wire = Wire([(0.0, "user.message", {}), (0.01, "assistant.fusion_phase_started", {}),
                 (0.4, "assistant.turn_end", {}), (0.01, "session.idle", {})])
    adapter, ticks, _, go = _run(wire, TurnLimits(idle=0.1, cap=5.0))
    assert asyncio.run(go()) is True
    assert go.elapsed > 0.4
    pulses = len(ticks) - 1 - 3  # minus turn start and the three progress events
    assert pulses >= 5 and wire.pings >= 5  # outer guards and the stream keepalive were fed
    assert wire.most_outstanding == 1
    assert not adapter._callbacks


def test_ping_answers_never_outlast_the_cap(fast_pings):
    wire = Wire(rows("assistant.fusion_phase_started"))
    adapter, _, _, go = _run(wire, TurnLimits(idle=0.1, cap=0.3))
    with pytest.raises(TurnTimeout, match="0.3s turn limit"):
        asyncio.run(go())
    assert 0.25 < go.elapsed < 1.0
    assert not adapter._callbacks


def test_one_outstanding_probe_per_runtime(fast_pings):
    # Two silent turns on one runtime share its probe.
    wire = Wire(pong_delay=0.02)  # under the ping timeout
    adapter = sdk_compat.SDKAdapter(SimpleNamespace(_cli_process=Proc()), wire, Path("/isolated"))
    limits = TurnLimits(idle=0.2, cap=0.4)

    async def both():
        turns = [adapter.advance((sid, object()), prompt="x", on_event=lambda _: None, limits=limits)
                 for sid in ("a", "b")]
        return await asyncio.gather(*turns, return_exceptions=True)

    outcome = asyncio.run(both())
    assert all(isinstance(err, CopilotError) and err.code == "copilot_no_progress" for err in outcome)
    assert wire.most_outstanding == 1
    assert 2 <= wire.pings <= 0.4 / 0.03 + 2  # one probe per interval, not one per turn


# -- events -------------------------------------------------------------------------

def test_progress_events_push_the_window_back():
    # Staged Fusion: phase, usage and sub-agent events but no visible output, spaced
    # under the window, for 4x the window in total.
    quiet = [
        (0.04, "assistant.fusion_phase_started", {}), (0.04, "session.usage_info", {}),
        (0.04, "assistant.usage", {}), (0.04, "assistant.reasoning_delta", {"agentId": "judge"}),
        (0.04, "external_tool.completed", {}), (0.04, "subagent.started", {"agentId": "judge"}),
        (0.04, "assistant.fusion_phase_completed", {}), (0.04, "session.fusion_completed", {}),
        (0.04, "assistant.turn_end", {}), (0.04, "session.idle", {}),
    ]
    wire = Wire([(0.0, "user.message", {}), *quiet])
    adapter, ticks, _, go = _run(wire, TurnLimits(idle=0.1, cap=5.0))
    assert asyncio.run(go()) is True
    assert go.elapsed > 0.3  # well past one 0.1 s window
    assert len(ticks) == 1 + len(quiet)  # turn start + every progress event (session.idle included)
    assert not adapter._callbacks


def test_absolute_cap_ends_a_busy_turn():
    wire = Wire([(0.0, "user.message", {}), *[(0.02, "session.usage_info", {})] * 200])
    adapter, _, _, go = _run(wire, TurnLimits(idle=0.1, cap=0.3))
    with pytest.raises(TurnTimeout, match="0.3s turn limit"):
        asyncio.run(go())
    assert 0.25 < go.elapsed < 1.0
    assert not adapter._callbacks
    err = map_error(TurnTimeout("reached the 1200s turn limit"))
    assert (err.status_code, err.code, err.terminal) == (504, "timeout", False)
    assert "1200s turn limit" in err.message


def test_inner_timeout_is_not_relabelled_as_the_turn_window():
    class Slow(Wire):
        async def request(self, method, params):
            raise TimeoutError

    adapter = sdk_compat.SDKAdapter(SimpleNamespace(_cli_process=Proc()), Slow(), Path("/isolated"))
    with pytest.raises(TimeoutError) as caught:
        asyncio.run(adapter.advance(("sid", object()), prompt="x", on_event=lambda _: None,
                                    limits=TurnLimits(5.0, 10.0)))
    assert type(caught.value) is TimeoutError


def test_context_events_are_counted_not_acted_on():
    state = sdk_compat._Lifecycle()
    state.busy()
    for kind in ("session.compaction_start", "session.compaction_complete", "session.compaction_start"):
        state.observe("sid", {"type": kind, "data": {}})
    state.observe("sid", {"type": "session.compaction_start", "data": {}, "agentId": "judge"})
    assert state.counts == {"session.compaction_start": 2, "session.compaction_complete": 1}
    assert not state.idle
    state.observe("sid", {"type": "session.idle", "data": {}})
    assert state.idle and state.settled.is_set()
