"""Turn timing: inactivity window + absolute cap, aligned outer guards, stream
keepalive against Hermes's stale-stream detector, and the honest hand-back timeout
(docs/DESIGN.md#progress-and-timeouts)."""
import logging
import threading
from concurrent.futures import Future
from types import SimpleNamespace as NS

import httpx
import pytest
from agent.chat_completion_helpers import interruptible_streaming_api_call
from agent.error_classifier import classify_api_error
from run_agent import AIAgent

from copilot_sdk import facade as facade_mod
from copilot_sdk import limits as limits_mod
from copilot_sdk import stream as stream_mod
from copilot_sdk.errors import (CopilotError, TurnTimeout, classify, handback_failed, handback_timeout, map_error,
                                 no_progress)
from copilot_sdk.facade import LazyFacade, _Ticket
from copilot_sdk.limits import CAP_DEFAULT, IDLE_DEFAULT, OUTER_MARGIN, TurnLimits, turn_limits
from copilot_sdk.profile import profile
from test_facade import MODEL, fake, kwargs, message  # noqa: F401  (fixture)
from test_handback import COMPACTED_HEAD, ROTATED, USER, _paused_parallel, event, make_registry, results, run

TOOL = "read_note"


def _first_round():
    calls = [{"toolCallId": "c1", "name": TOOL, "arguments": {}}]
    return [event("assistant.message", toolRequests=calls, content=""),
            event("external_tool.requested", requestId="r1", toolCallId="c1", toolName=TOOL,
                  hasHandler=False, arguments={})]


# -- configuration ------------------------------------------------------------

def test_defaults_and_config():
    assert turn_limits({}) == TurnLimits(IDLE_DEFAULT, CAP_DEFAULT) == TurnLimits()
    assert (IDLE_DEFAULT, CAP_DEFAULT) == (150.0, 1200.0)
    block = {"copilot_sdk": {"turn_idle_timeout_seconds": 300, "turn_timeout_seconds": 2400.5}}
    assert turn_limits(block) == TurnLimits(300.0, 2400.5)


@pytest.mark.parametrize("bad", [0, -5, True, "300", float("nan"), float("inf"), [1]])
def test_invalid_config_falls_back_with_a_warning(bad, caplog):
    with caplog.at_level(logging.WARNING, logger=limits_mod.__name__):
        got = turn_limits({"copilot_sdk": {"turn_idle_timeout_seconds": bad, "turn_timeout_seconds": bad}})
    assert got == TurnLimits()
    assert "turn_idle_timeout_seconds" in caplog.text and "turn_timeout_seconds" in caplog.text


def test_profile_config_reaches_the_ticket(fake):
    import os
    from pathlib import Path
    path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    before = path.read_text(encoding="utf-8") if path.exists() else None
    path.write_text("copilot_sdk:\n  turn_idle_timeout_seconds: 400\n  turn_timeout_seconds: 3000\n",
                    encoding="utf-8")
    try:
        fake.events = [message("ok")]
        profile.create_client(api_key="one").chat.completions.create(**kwargs())
    finally:
        if before is None:
            path.unlink()
        else:
            path.write_text(before, encoding="utf-8")
    assert fake.limits == TurnLimits(400.0, 3000.0)


# -- outer guards never undercut the SDK's limits -----------------------------------

@pytest.mark.parametrize("timeout", [None, 1800.0, httpx.Timeout(1800.0, read=180.0), 300.0, 160.0])
@pytest.mark.parametrize("stream", [False, True])
def test_outer_budget_sits_beyond_the_sdk_limits(timeout, stream):
    facade = LazyFacade.__new__(LazyFacade)
    facade.timeout = None
    limits = TurnLimits(150.0, 1200.0)
    options = {"stream": stream} | ({} if timeout is None else {"timeout": timeout})
    idle, total = facade._budget(options, limits)
    assert idle == limits.idle + OUTER_MARGIN
    assert total == limits.cap + OUTER_MARGIN


def test_short_caller_timeout_still_applies():
    facade = LazyFacade.__new__(LazyFacade)
    facade.timeout = None
    limits = TurnLimits()
    # Auxiliary tasks pass a short float: a total for a plain request ...
    assert facade._budget({"timeout": 30.0}, limits) == (limits.idle + OUTER_MARGIN, 30.0)
    # ... and a per-read (inactivity) bound for a stream, as an HTTP client treats it.
    assert facade._budget({"timeout": httpx.Timeout(60.0, read=30.0), "stream": True}, limits) == (
        30.0, limits.cap + OUTER_MARGIN)


def test_ticket_window_moves_with_progress(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("copilot_sdk.facade.monotonic", lambda: clock[0])
    kept = []
    ticket = _Ticket("fixed", None, False, keepalive=lambda: kept.append(clock[0]))
    ticket.idle, ticket.total = 10.0, 25.0
    ticket.started = ticket.last_progress = 100.0
    clock[0] = 109.0
    ticket.progress()
    clock[0] = 118.0
    assert ticket.remaining() == pytest.approx(1.0)  # 9 s after the last progress
    ticket.progress()
    clock[0] = 124.0
    assert ticket.remaining() == pytest.approx(1.0)  # now bounded by the 25 s total
    assert kept == [109.0, 118.0]
    clock[0] = 125.5
    assert "25s request limit" in str(ticket.timed_out())
    ticket.total = 1000.0
    assert "no runtime progress for 10s" in str(ticket.timed_out())


def test_paced_progress_outlives_the_outer_window(fake):
    # Outer window (stream read timeout 0.2 s here) is reset by runtime progress,
    # so a quiet-but-busy turn longer than the window completes.
    fake.pace = 0.08
    fake.events = [event("session.usage_info", currentTokens=n) for n in range(8)] + [message("done")]
    stream = profile.create_client(api_key="one").chat.completions.create(
        **kwargs(), stream=True, timeout=httpx.Timeout(5.0, read=0.2))
    text = "".join(c.choices[0].delta.content or "" for c in stream if c.choices
                   if getattr(c.choices[0].delta, "content", None))
    assert text == "done"


# -- a finished response is never discarded by a late deadline check ----------

def _lapse(ticket, which):
    """Move the clock past the ticket's window without sleeping: the consumer paused."""
    if which == "idle":
        ticket.last_progress -= ticket.idle + 1.0
    else:
        ticket.started -= ticket.total + 1.0
    assert ticket.remaining() <= 0


def _settled_stream(fake, events):
    fake.events = events
    stream = profile.create_client(api_key="one").chat.completions.create(
        **kwargs(), stream=True, timeout=httpx.Timeout(5.0, read=0.5))
    stream.ticket.future.result(timeout=5)  # the runtime finished; Hermes hasn't read on
    return stream


def _text(chunks):
    return "".join(c.choices[0].delta.content or "" for c in chunks
                   if c.choices and getattr(c.choices[0].delta, "content", None))


@pytest.mark.parametrize("which", ["idle", "total"])
def test_stream_delivers_a_finished_response_after_a_consumer_pause(fake, which):
    # Only _DONE is left in the queue when the window lapses.
    stream = _settled_stream(fake, [event("assistant.message_delta", deltaContent="hel"),
                                    event("assistant.message_delta", deltaContent="lo"), message("hello")])
    chunks = []
    while stream.events.qsize() > 1:
        chunks.append(next(stream))
    _lapse(stream.ticket, which)
    chunks += list(stream)
    assert _text(chunks) == "hello"
    assert chunks[-2].choices[0].finish_reason == "stop"
    assert chunks[-1].usage is not None


@pytest.mark.parametrize("which", ["idle", "total"])
def test_stream_delivers_queued_deltas_after_a_consumer_pause(fake, which):
    stream = _settled_stream(fake, [event("assistant.message_delta", deltaContent="hel"),
                                    event("assistant.message_delta", deltaContent="lo"), message("hello")])
    _lapse(stream.ticket, which)
    chunks = list(stream)
    assert _text(chunks) == "hello"
    assert chunks[-2].choices[0].finish_reason == "stop"


def test_stream_finishes_when_the_done_marker_is_not_queued_yet(fake):
    # The future can report done before its callback queues _DONE.
    stream = _settled_stream(fake, [message("hello")])
    while stream.events.qsize():
        stream.events.get_nowait()
    _lapse(stream.ticket, "idle")
    chunks = list(stream)
    assert chunks[-2].choices[0].finish_reason == "stop"


def test_stream_still_times_out_when_nothing_arrived():
    ticket = _Ticket("fixed", None, False)
    ticket.future, ticket.idle = Future(), 0.0
    failed = []
    client = NS(_submit=lambda options, **_: ticket, _settle=lambda *a: None,
                _cancel_ticket=lambda *a, **k: None,
                _failed=lambda t, exc: failed.append(exc) or CopilotError("timed out", 504, "timeout"))
    stream = stream_mod.Stream(client, {})
    with pytest.raises(CopilotError):
        next(stream)
    assert isinstance(failed[0], TurnTimeout)


def _done_ticket(result=None, exc=None):
    ticket = _Ticket("fixed", None, False)
    ticket.future, ticket.idle = Future(), 0.0  # the window has already lapsed
    ticket.future.set_exception(exc) if exc else ticket.future.set_result(result)
    return ticket


def test_wait_returns_a_result_that_settled_as_the_window_lapsed():
    assert LazyFacade._wait(_done_ticket("answer")) == "answer"
    with pytest.raises(ValueError, match="own error"):
        LazyFacade._wait(_done_ticket(exc=ValueError("own error")))
    pending = _done_ticket("unused")
    pending.future = Future()
    with pytest.raises(TurnTimeout):
        LazyFacade._wait(pending)


class _SettledElsewhere(Future):
    """Completes on another thread as it is wrapped, like the runtime's loop
    finishing a turn: the copy to the caller's loop is still one hop away."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def add_done_callback(self, fn):
        super().add_done_callback(fn)
        if not self.done():
            worker = threading.Thread(target=self.set_result, args=(self.value,))
            worker.start()
            worker.join()


@pytest.mark.asyncio
async def test_async_returns_a_result_that_settled_as_the_window_lapsed(monkeypatch):
    response = NS(choices=[NS(finish_reason="stop")])
    ticket = _Ticket("fixed", None, False)
    ticket.future, ticket.idle = _SettledElsewhere(response), 0.0
    facade = LazyFacade.__new__(LazyFacade)
    monkeypatch.setattr(facade, "_submit", lambda options: ticket, raising=False)
    monkeypatch.setattr(facade, "_settle", lambda *a: None, raising=False)
    # The lapsed window must not win the hop of a result that already exists.
    assert await facade._async({}) is response


# -- honest hand-back timeout --------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("after_reply", [
    # What the runtime really emits after handle_pending_tool_call, then silence
    # (judge/repair still thinking, or a real stall).
    ["external_tool.completed", "tool.execution_complete"],
    ["tool.execution_complete", "assistant.fusion_phase_started"],
    # Nothing at all after the reply: the SDK's no-progress stall. On a tool
    # round it is still the hand-back timeout, never copilot_no_progress.
    [],
], ids=["completed", "fusion", "silent"])
async def test_handback_stall_is_a_terminal_timeout_not_lost_state(after_reply):
    second = [event(kind, toolCallId="c1", success=True) for kind in after_reply]
    reg, wire = make_registry(_first_round(), second)
    paused = await run(reg, tools=(TOOL,))
    assert paused.choices[0].finish_reason == "tool_calls"
    ticket = _Ticket("fixed", None, True, limits=TurnLimits(0.05, 5.0))
    with pytest.raises(CopilotError) as caught:
        await run(reg, [USER, *results(paused)], tools=(TOOL,), ticket=ticket)
    err = caught.value
    assert (err.code, err.status_code, err.terminal) == ("copilot_handback_timeout", 504, True)
    assert "no runtime event or liveness answer for 0.05s" in err.message
    assert "No tool is run again" in err.message and "state" not in err.message.lower()
    assert classify(err, status_code=504) == {"reason": "timeout", "retryable": False, "should_compress": False,
                                              "should_rotate_credential": False, "should_fallback": True}
    verdict = classify_api_error(err, provider=profile.name, model="fixed")
    assert verdict.reason.value == "timeout" and not verdict.retryable
    # Fail closed: the paused SDK turn was aborted (cancellation contract), nothing replayed.
    assert any(name == "abort" for name, _ in wire.calls)
    assert not reg.sessions.get("sid") or not reg.sessions["sid"].pending


async def _timed_out_handback(*extra_rounds):
    second = [event("external_tool.completed", toolCallId="c1"), event("tool.execution_complete", toolCallId="c1")]
    reg, wire = make_registry(_first_round(), second, *extra_rounds)
    paused = await run(reg, tools=(TOOL,))
    incoming = [USER, *results(paused)]
    with pytest.raises(CopilotError) as caught:
        await run(reg, incoming, tools=(TOOL,), ticket=_Ticket("fixed", None, True, limits=TurnLimits(0.05, 5.0)))
    assert caught.value.code == "copilot_handback_timeout"
    return reg, wire, incoming


@pytest.mark.asyncio
async def test_new_user_turn_after_handback_timeout_runs_normally():
    final = [event("assistant.message", content="fresh answer"), event("session.idle")]
    reg, wire, incoming = await _timed_out_handback(final)
    response = await run(reg, [*incoming, {"role": "user", "content": "next"}], tools=(TOOL,))
    assert response.choices[0].message.content == "fresh answer"


# A continuation rebuilt in a fresh session (compaction or token refresh during
# the pause) has no live replies and an empty ledger; its timeout is still the
# hand-back timeout, not lost state, and nothing is handed back or re-dispatched.
_REBUILDS = {"compacted": {"head": COMPACTED_HEAD},
             "rotated": {"head": [USER], "cred": ROTATED}}


@pytest.mark.asyncio
@pytest.mark.parametrize("rebuild", list(_REBUILDS))
@pytest.mark.parametrize("after", [[], [event("assistant.fusion_phase_started", model="m", role="judge")]],
                         ids=["silent", "progress_then_silence"])
async def test_rebuilt_continuation_timeout_is_a_handback_timeout(rebuild, after):
    from dataclasses import replace

    from test_handback import CONFIG, CRED
    reg, wire, tools, (assistant, *replies) = await _paused_parallel(after)
    spec = _REBUILDS[rebuild]
    cred = spec.get("cred", CRED)
    config = replace(CONFIG, fingerprint=cred.fingerprint)
    incoming = [*spec["head"], assistant, *replies]
    ticket = _Ticket("fixed", None, True, limits=TurnLimits(0.05, 5.0))
    with pytest.raises(CopilotError) as caught:
        await run(reg, incoming, config=config, cred=cred, tools=tools, ticket=ticket)
    err = caught.value
    assert (err.code, err.status_code, err.terminal) == ("copilot_handback_timeout", 504, True)
    assert "0.05s" in err.message and "state" not in err.message.lower()
    creates = [p for n, p in wire.calls if n == "create"]
    assert len(creates) == 2 and not wire.replies  # rebuilt; nothing handed back or re-dispatched
    assert ("abort", creates[-1]["session_id"]) in wire.calls  # the rebuilt turn was cancelled
    # The facade keeps the code (it no longer rewrites it to lost state).
    facade = LazyFacade.__new__(LazyFacade)
    facade._binding = None
    assert facade._failed(_Ticket("fixed", None, True), err).code == "copilot_handback_timeout"
    # No live state is left, so the same request again is handled like any
    # stateless provider: rebuilt from the executed results, tools not re-run.
    wire.rounds.append([])  # the rebuilt send stalls again
    with pytest.raises(CopilotError) as again:
        await run(reg, incoming, config=config, cred=cred, tools=tools, ticket=ticket)
    assert again.value.code == "copilot_handback_timeout"
    assert len([n for n, _ in wire.calls if n == "create"]) == 3 and not wire.replies


# -- Hermes v0.23.2's non-streaming "unmask probe" --------------------------------
#
# A stream that fails with a 5xx before any delta is re-sent once, non-streaming,
# and a 4xx from that probe replaces the original error. The facade remembers the
# 5xx with its request (facade._ECHO_SECONDS) and answers the probe without
# contacting the runtime.

@pytest.fixture
def echoes(monkeypatch):
    monkeypatch.setattr(facade_mod, "_echoes", {}, raising=False)
    return facade_mod._echoes


def _hermes_agent():
    return AIAgent(provider="copilot-sdk", model="fixed", api_key="one", base_url="copilot-sdk://runtime",
                   api_mode="chat_completions", enabled_toolsets=[], skip_memory=True, quiet_mode=True)


@pytest.mark.parametrize("trigger", ["sdk_deadline", "outer_guard", "silent", "rebuilt"])
def test_unmask_probe_after_handback_timeout_gets_the_same_timeout(fake, monkeypatch, caplog, echoes, trigger):
    # sdk_deadline: the SDK's own no-progress window ends the hand-back round
    # (the live shape). outer_guard: the SDK deadline never fires and the
    # stream's outer window does; the registry then only sees a cancellation.
    # silent: nothing at all after the reply (the SDK's no-progress stall).
    # rebuilt: Hermes compacted the head during the pause, so the results go
    # to a rebuilt session as history and that continuation times out.
    from test_handback import schema

    second = [event("external_tool.completed", toolCallId="c1"), event("tool.execution_complete", toolCallId="c1")]
    if trigger in ("silent", "rebuilt"):
        second = []
    registry, wire = make_registry(_first_round(), second)
    for method in ("open_session", "advance", "drop_session", "save_session", "attached_sessions", "prune"):
        monkeypatch.setattr(fake, method, getattr(registry.adapter, method), raising=False)
    agent = _hermes_agent()
    options = kwargs()
    options.update(tools=[{"type": "function", "function": schema(TOOL)}],
                   extra_body={"_copilot_sdk": {"session_id": "unmask-" + trigger}})
    try:
        paused = interruptible_streaming_api_call(agent, options).choices[0]
        call, = paused.message.tool_calls
        assistant = {"role": "assistant", "tool_calls": [{"id": call.id, "type": "function", "function": {
            "name": call.function.name, "arguments": call.function.arguments}}]}
        head = options["messages"]
        if trigger == "rebuilt":
            head = [head[0], *COMPACTED_HEAD]
        options["messages"] = [*head, assistant, {"role": "tool", "tool_call_id": call.id, "content": "ok"}]
        if trigger != "outer_guard":
            monkeypatch.setattr(facade_mod, "turn_limits", lambda: TurnLimits(0.1, 5.0))
        else:
            monkeypatch.setattr(facade_mod, "turn_limits", lambda: TurnLimits(30.0, 60.0))
            monkeypatch.setattr(LazyFacade, "_budget", lambda self, options, limits: (0.3, 10.0))
        with caplog.at_level(logging.INFO), pytest.raises(Exception) as caught:
            interruptible_streaming_api_call(agent, options)
    finally:
        agent.close()
    err = caught.value
    assert (getattr(err, "code", None), getattr(err, "status_code", None)) == ("copilot_handback_timeout", 504)
    assert "nothing resent" in caplog.text  # the probe ran and was answered from the echo
    rebuilt = trigger == "rebuilt"
    assert [m for m, _ in wire.calls].count("create") == 1 + rebuilt  # no rebuild for the probe
    assert len(wire.replies) == (0 if rebuilt else 1)  # the tool result went to the runtime at most once


def test_unmask_probe_after_retryable_prompt_timeout_is_not_a_second_model_call(fake, monkeypatch, caplog, echoes):
    # A prompt round that times out is the retryable 504. The probe would run
    # the whole turn again, non-streaming and outside Hermes's retry budget.
    fake.delay = 5.0
    monkeypatch.setattr(LazyFacade, "_budget", lambda self, options, limits: (0.3, 10.0))
    agent = AIAgent(provider="copilot-sdk", model=MODEL, api_key="one", base_url="copilot-sdk://runtime",
                    api_mode="chat_completions", enabled_toolsets=[], skip_memory=True, quiet_mode=True)
    try:
        with caplog.at_level(logging.INFO), pytest.raises(Exception) as caught:
            interruptible_streaming_api_call(agent, kwargs())
    finally:
        agent.close()
    err = caught.value
    assert (getattr(err, "code", None), getattr(err, "status_code", None)) == ("timeout", 504)
    assert "nothing resent" in caplog.text
    assert len(fake.calls) == 1
    # Hermes's own (streaming) retry of the same request runs normally.
    fake.delay, fake.events = 0, [message("ok")]
    stream = profile.create_client(api_key="one").chat.completions.create(**kwargs(), stream=True)
    assert "".join(getattr(c.choices[0].delta, "content", None) or "" for c in stream if c.choices) == "ok"
    assert len(fake.calls) == 2


def _failed_ticket(echoes, error, *, streaming=True, request=("m", "", [USER], None, [], True), exc=None):
    ticket = _Ticket("m", ("home", "sid"), False, request=request, echo_key=("home", "sid"), streaming=streaming)
    facade_mod._remember(ticket, exc or RuntimeError("x"), error)
    return ticket


def test_echo_rules(echoes, monkeypatch):
    take = facade_mod._take_echo
    key, request = ("home", "sid"), ("m", "", [USER], None, [], True)
    other = ("other", "", [USER], None, [], True)
    # Terminal 5xx: every identical re-issue, streaming or not, until expiry.
    _failed_ticket(echoes, handback_timeout("no runtime progress for 2s"))
    for streaming in (False, True, False):
        err = take(key, request, streaming)
        assert (err.code, err.status_code, err.terminal) == ("copilot_handback_timeout", 504, True)
    assert take(key, other, False) is None  # a fallback model is a new request ...
    assert take(key, request, False) is None  # ... and supersedes the failure
    _failed_ticket(echoes, handback_timeout("x"))
    monkeypatch.setattr(facade_mod, "_ECHO_SECONDS", 0.0)
    assert take(key, request, False) is None and not echoes
    monkeypatch.setattr(facade_mod, "_ECHO_SECONDS", 120.0)
    # Retryable 5xx after a stream: only the next non-streaming identical re-issue.
    retryable = map_error(TurnTimeout("no runtime progress for 150s"))
    _failed_ticket(echoes, retryable)
    assert take(key, request, False).code == "timeout"
    assert take(key, request, False) is None
    _failed_ticket(echoes, retryable)
    assert take(key, request, True) is None  # Hermes's own streaming retry runs ...
    assert take(key, request, False) is None  # ... and clears it
    # Session-less calls share one key per profile: an unrelated one leaves it.
    loose = ("home", None)
    ticket = _Ticket("m", None, False, request=request, echo_key=loose, streaming=True)
    facade_mod._remember(ticket, RuntimeError("x"), retryable)
    assert take(loose, other, False) is None
    assert take(loose, request, False).code == "timeout"
    assert not echoes
    # Not remembered: a retryable failure of a non-streaming request (Hermes's
    # retries would be echoed), any 4xx, and a user interrupt.
    _failed_ticket(echoes, retryable, streaming=False)
    _failed_ticket(echoes, handback_failed("x"))
    _failed_ticket(echoes, map_error(InterruptedError("stop")), exc=InterruptedError("stop"))
    assert not echoes


@pytest.mark.asyncio
async def test_prompt_turn_stall_after_progress_stays_retryable():
    reg, _ = make_registry([event("assistant.reasoning_delta", deltaContent="x")])
    ticket = _Ticket("fixed", None, False, limits=TurnLimits(0.05, 5.0))
    with pytest.raises(CopilotError) as caught:
        await run(reg, tools=(TOOL,), ticket=ticket)
    err = caught.value
    assert (err.code, err.status_code, err.terminal) == ("timeout", 504, False)
    assert classify(err, status_code=504) is None  # Hermes default: retryable timeout


def test_facade_continuation_timeout_maps_to_handback_timeout():
    facade = LazyFacade.__new__(LazyFacade)
    facade._binding = None
    continuation = _Ticket("fixed", None, True)
    err = facade._failed(continuation, TurnTimeout("no runtime progress for 210s"))
    assert (err.code, err.status_code, err.terminal) == ("copilot_handback_timeout", 504, True)
    assert "210s" in err.message
    # Other failures on a continuation keep their own class: a retry rebuilds
    # from the executed results (registry.recovery), so none is lost state.
    err = facade._failed(continuation, RuntimeError("boom"))
    assert (err.code, err.status_code, err.terminal) == ("service_unavailable", 503, False)
    # A prompt turn keeps the retryable timeout, now naming the limit.
    err = facade._failed(_Ticket("fixed", None, False), TurnTimeout("reached the 1260s request limit"))
    assert (err.code, err.terminal) == ("timeout", False) and "1260s request limit" in err.message
    assert map_error(handback_timeout("x")).code == "copilot_handback_timeout"
    # The mapped forms reach _failed too: a no-progress stall and a mapped 504.
    for exc in (no_progress(0.05), map_error(TurnTimeout("no runtime progress for 7s"))):
        err = facade._failed(continuation, exc)
        assert (err.code, err.status_code, err.terminal) == ("copilot_handback_timeout", 504, True)
    assert "no runtime progress for 7s" in err.message
    # A prompt turn's no-progress stall is unchanged.
    assert facade._failed(_Ticket("fixed", None, False), no_progress(3)).code == "copilot_no_progress"


# -- keepalive vs. Hermes v0.23.2's stale-stream detector --------------------------

def _staged_fusion_events(quiet_events):
    # Staged Fusion: phases and usage, no visible text until the commit.
    rows = [event("session.fusion_resolved", pattern="cascade", fusionId="route",
                  phasePlan=[{"kind": "judge", "scope": "review"}])]
    for n in range(quiet_events):
        rows.append(event("assistant.fusion_phase_started", model="m", role="judge", conversationScope="review")
                    if n % 2 else event("session.usage_info", currentTokens=n))
    rows += [message("final answer", messageId="a", fusion={"commitId": "c", "fusionId": "route",
                                                             "conversationScope": "root"}),
             event("session.fusion_completed", outcome="completed", fusionId="route", commitId="c")]
    return rows


def _hermes_stream(fake, monkeypatch, caplog, *, keepalive_every):
    monkeypatch.setenv("HERMES_STREAM_STALE_TIMEOUT", "0.6")
    monkeypatch.setattr(stream_mod, "_KEEPALIVE_EVERY", keepalive_every)
    fake.pace = 0.1
    fake.events = _staged_fusion_events(18)  # ~1.9 s of quiet, 3x Hermes's stale timeout
    received = []
    agent = AIAgent(provider="copilot-sdk", model="fusion", api_key="one", base_url="copilot-sdk://runtime",
                    api_mode="chat_completions", enabled_toolsets=[], skip_memory=True,
                    quiet_mode=True, stream_delta_callback=received.append)
    try:
        with caplog.at_level(logging.DEBUG):
            response = interruptible_streaming_api_call(agent, kwargs("fusion"))
    finally:
        agent.close()
    return response, received


def test_keepalive_feeds_hermes_stale_timer_without_visible_text(fake, monkeypatch, caplog):
    response, received = _hermes_stream(fake, monkeypatch, caplog, keepalive_every=0.2)
    assert "Stream stale" not in caplog.text
    assert len(fake.calls) == 1  # no stale kill, so no Hermes retry
    choice = response.choices[0]
    assert choice.message.content == "".join(received) == "final answer"
    assert not choice.message.reasoning_content
    assert not choice.message.tool_calls
    assert choice.finish_reason == "stop"


def test_without_keepalive_hermes_kills_the_same_turn(fake, monkeypatch, caplog):
    # Negative control: the stale detector really is armed in this harness.
    try:
        _hermes_stream(fake, monkeypatch, caplog, keepalive_every=float("inf"))
    except Exception:
        pass
    assert "Stream stale" in caplog.text
