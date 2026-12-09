"""OpenAI-shaped, stateful Copilot SDK turns."""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from concurrent.futures import Future
import logging
from dataclasses import dataclass, field
from threading import Event, Lock
from time import monotonic

from . import runtime
from .auth import CredentialBinding, SessionCredential
from .catalog import get_models, is_fusion_model, is_fusion_tier_model, normalize_model_id
from .errors import (TIMEOUT_CODES, CopilotError, TurnTimeout, denied, handback_failed, handback_timeout,
                     image_unsupported, invalid, map_error, overflow, restart_required, session_held,
                     timeout_detail)
from .hermes_status import status_sink
from .limits import OUTER_MARGIN, TurnLimits, turn_limits
from .reconcile import blobs, canonical, identifier, json_text
from .redact import redact
from .registry import Config, for_adapter, interrupted
from .stream import Stream
from .turn import Turn

log = logging.getLogger(__name__)

# Hermes v0.23.2 re-sends a request whose stream failed with a 5xx before any
# delta once, non-streaming, to "unmask" a clearer error, and lets a 4xx from
# that probe replace the original (one probe per 60 s; its retry loop may
# resend too). Both of this facade's paths run the same runtime turn, so the
# probe can only run the turn again: after a hand-back timeout it would rebuild
# and rerun a stalled turn, and after a retryable prompt timeout it is a
# duplicate model call outside Hermes's retry budget. (Neither re-runs a tool.)
# So a 5xx is remembered with its request: a terminal one is echoed to every
# identical re-issue for this long; a retryable one, after a stream, only to
# the next identical non-streaming re-issue (the probe), so that Hermes's own
# retries still run.
_ECHO_SECONDS = 120.0
_echoes = {}
_echo_lock = Lock()


def _take_echo(key, request, streaming):
    """The remembered error for an identical re-issue of a failed request, else None."""
    with _echo_lock:
        entry = _echoes.pop(key, None)
        if entry is None or monotonic() - entry[3] >= _ECHO_SECONDS:
            return None
        if entry[0] != request:
            if key[1] is None:
                _echoes[key] = entry  # session-less calls share the key: an unrelated one supersedes nothing
            return None  # a new request on the session (new messages, another model) supersedes it
        _, error, terminal, _ = entry
        if terminal:
            _echoes[key] = entry
        elif streaming:
            return None  # Hermes's own retry of a retryable failure: let it run
    log.info("Copilot SDK: identical re-issue of a request that failed with %s %s; reporting the same "
             "failure, nothing resent", error.status_code, error.code)
    return CopilotError(error.message, error.status_code, error.code, terminal=error.terminal,
                        credential_rejected=getattr(error, "credential_rejected", False))


def _remember(ticket, exc, error):
    if (ticket is None or ticket.request is None or error.status_code < 500
            or isinstance(exc, InterruptedError) or not (error.terminal or ticket.streaming)):
        return
    now = monotonic()
    with _echo_lock:
        for key in [k for k, entry in _echoes.items() if now - entry[3] >= _ECHO_SECONDS]:
            del _echoes[key]  # don't hold old transcripts for sessions that never came back
        _echoes[ticket.echo_key] = (ticket.request, error, error.terminal, now)


def _request(options):
    if (options.get("response_format") is not None
            or options.get("n", 1) not in (None, 1) or options.get("logprobs")
            or options.get("tool_choice") not in (None, "auto", "none")):
        raise invalid("Copilot SDK requires one unstructured response and auto/none tool choice")
    for key in ("max_tokens", "max_completion_tokens", "temperature", "top_p", "seed", "stop"):
        if options.get(key) is not None:
            log.debug("Copilot SDK ignores %s", key)
    # Image bytes for this request only, by digest; canonical rows hold digests.
    history, system, media = [], [], {}
    for row in options.get("messages") or ():
        if not isinstance(row, Mapping):
            raise invalid("Copilot SDK requires message objects")
        row = canonical(row, media)
        if row["role"] in ("system", "developer"):
            if history:
                raise invalid("Copilot SDK requires system messages before history")
            system.append(row["content"])
        else:
            history.append(row)
    if not history:
        raise invalid("Copilot SDK requires conversation messages")
    model = options.get("model")
    if not isinstance(model, str) or not model:
        raise invalid("A Copilot SDK model is required")
    extra = options.get("extra_body") or {}
    effort = options.get("reasoning_effort") or extra.get("reasoning_effort")
    metadata = extra.get("_copilot_sdk") or {}
    sid = metadata.get("session_id")
    if sid is not None:
        identifier(sid)
    tools = []
    for row in (() if options.get("tool_choice") == "none" else options.get("tools") or ()):
        fn = row.get("function") or {}
        if row.get("type") != "function" or not isinstance(fn.get("parameters", {}), dict):
            raise invalid("Copilot SDK requires function tools with JSON schemas")
        tools.append(dict(name=identifier(fn.get("name")), description=fn.get("description") or "",
                          parameters=fn.get("parameters", {"type": "object", "properties": {}})))
    if len({t["name"] for t in tools}) != len(tools):
        raise invalid("Copilot SDK requires unique tool names")
    # Session-less (auxiliary) calls expose no tools, so they can never start
    # a tool round. Historical tool calls and results in their input (e.g. the
    # compressor's typed turns) are imported as read-only history instead.
    if not sid and tools:
        raise handback_failed("tool rounds require a Hermes session ID")
    if not sid and history[-1]["role"] != "user":
        raise invalid("Copilot SDK auxiliary requests must end with a user message")
    return (normalize_model_id(model), "\n\n".join(system), history, effort, sid, tools, metadata.get("owner_tid"),
            media)


@dataclass(eq=False)
class _Ticket:
    model: str
    key: tuple | None
    continuation: bool
    owner_tid: int | None = None
    cancelled: Event = field(default_factory=Event)
    future: Future | None = None
    credential: SessionCredential | None = field(default=None, repr=False)
    emit: Callable[[str, str], None] | None = None
    emit_status: Callable[[str], None] | None = None
    status_sink: Callable[[str], None] | None = None
    status_rows: list[str] = field(default_factory=list)
    # Outer guard (docs/DESIGN.md#progress-and-timeouts): an inactivity window
    # reset by the same runtime progress the SDK deadline sees, plus a total.
    limits: TurnLimits = field(default_factory=TurnLimits)
    idle: float = float("inf")
    total: float = float("inf")
    started: float = field(default_factory=monotonic)
    last_progress: float = field(default_factory=monotonic)
    keepalive: Callable[[], None] | None = None
    # What an identical re-issue must match to get this ticket's 5xx back.
    request: tuple | None = field(default=None, repr=False)
    echo_key: tuple | None = None
    streaming: bool = False

    def progress(self):
        """Runtime progress (event-loop thread): push back the outer window."""
        self.last_progress = monotonic()
        if self.keepalive is not None:
            self.keepalive()

    def remaining(self):
        return min(self.last_progress + self.idle, self.started + self.total) - monotonic()

    def timed_out(self):
        if monotonic() >= self.started + self.total:
            return TurnTimeout(f"reached the {self.total:g}s request limit")
        return TurnTimeout(f"no runtime progress for {self.idle:g}s")

    def publish_status(self, row):
        sink = self.status_sink
        if sink and not interrupted(self):
            sink(row)

    def flush_status(self):
        for row in self.status_rows:
            self.publish_status(row)


class _SyncCompletions:
    def __init__(self, client):
        self.client = client

    def create(self, **kwargs):
        return self.client._sync(kwargs)


class _AsyncCompletions(_SyncCompletions):
    async def create(self, **kwargs):
        return await self.client._async(kwargs)


class _AutoCompletions(_SyncCompletions):
    def create(self, **kwargs):
        # v0.23.2's auxiliary client uses the same profile hook for both modes
        # and keeps this client as-is via HERMES_SKIP_ASYNC_WRAP.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self.client._sync(kwargs)
        return self.client._async(kwargs)


class _Chat:
    def __init__(self, client, asynchronous):
        endpoint = _AutoCompletions if asynchronous is None else (_AsyncCompletions if asynchronous else _SyncCompletions)
        self.completions = endpoint(client)


class _NoResponses:
    """The facade speaks only Chat Completions. A route pinned to another wire
    (e.g. ``api_mode: codex_responses`` copied from another provider) gets a
    terminal, actionable error instead of retrying an AttributeError."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def unsupported(*_args, **_kwargs):
            raise invalid("copilot-sdk serves only api_mode chat_completions; remove api_mode "
                          "(and base_url) from this route's config so Hermes derives it")
        return unsupported


class LazyFacade:
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, api_key=None, *, asynchronous=None, **kwargs):
        self.api_key = api_key
        # Construction must not raise: Hermes would fall back to a plain
        # HTTP client. Snapshot the selected row for peer-token adoption.
        try:
            self._binding = CredentialBinding(api_key)
        except Exception:
            self._binding = None
        self.base_url = "copilot-sdk://runtime"
        self.timeout = kwargs.get("timeout")
        self._asynchronous = asynchronous
        self.chat = _Chat(self, asynchronous)
        self.responses = _NoResponses()
        self._lock = Lock()
        self._active = None
        self._paused = None

    def close(self):
        # The shared runtime outlives individual facades.
        pass

    def cancel(self):
        self._cancel_ticket()

    def _cancel_ticket(self, ticket=None, *, active_only=False):
        with self._lock:
            current = self._active or (None if active_only else self._paused)
            if current is None or (ticket is not None and ticket is not current) or current.cancelled.is_set():
                return
            ticket = current
            ticket.cancelled.set()
            if ticket.future is not None:
                ticket.future.cancel()
            self._paused = None
        self._invalidate(ticket.key, ticket=ticket)

    @staticmethod
    def _invalidate(key, *, ticket=None):
        if key is not None:
            runtime.manager.submit_existing(lambda adapter: for_adapter(adapter).invalidate(key, ticket=ticket))

    def _budget(self, options, limits):
        """(inactivity window, total) for the outer wait; never inside the SDK's own limits.

        The SDK cancels a turn when the runtime stops answering for
        ``limits.idle`` (progress events and liveness-ping answers both feed
        this guard) or at ``limits.cap``; the outer guard sits ``OUTER_MARGIN`` beyond both so
        that abort-and-settle finishes and the SDK's specific error wins. A
        caller timeout shorter than the SDK's inactivity window (auxiliary
        tasks) still applies: as a total for a plain request, and per read
        (inactivity) for a stream, as an HTTP client would treat it.
        """
        idle, total = limits.idle + OUTER_MARGIN, limits.cap + OUTER_MARGIN
        timeout = options.get("timeout", self.timeout)
        timeout = timeout if isinstance(timeout, (int, float)) else getattr(timeout, "read", None)
        if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and 0 < timeout < limits.idle:
            if options.get("stream"):
                idle = float(timeout)
            else:
                total = float(timeout)
        return idle, total

    def _submit(self, options, *, emit=None, emit_status=None, keepalive=None):
        from .runtime import _hermes_home

        model, system, history, effort, sid, tools, owner_tid, media = _request(options)
        home = str(_hermes_home().resolve())
        key = (home, sid) if sid else None
        if runtime.manager.start_refused(home):
            # Hot reload over an older or different copy that still holds this
            # Hermes home's sessions: never a second runtime beside it. (Every
            # runtime start is gated in RuntimeManager, at submit and again at
            # the actual first start; this refuses before a ticket exists.)
            log.warning("Copilot SDK: an older or different copy of the plugin still holds this profile's "
                        "sessions; restart the gateway to finish upgrading the plugin")
            raise restart_required()
        request = (model, system, history, effort, tools, options.get("parallel_tool_calls", True) is not False)
        streaming = bool(options.get("stream"))
        if (echo := _take_echo(key or (home, None), request, streaming)) is not None:
            raise echo
        ticket = _Ticket(model, key, history[-1]["role"] == "tool", owner_tid, emit=emit, keepalive=keepalive,
                         request=request, echo_key=key or (home, None), streaming=streaming)
        # Read while Hermes's profile scope is bound (as for the credential).
        ticket.limits = turn_limits()
        ticket.idle, ticket.total = self._budget(options, ticket.limits)
        ticket.status_sink = status_sink(model, sid)
        if ticket.status_sink:
            ticket.emit_status = emit_status or ticket.status_rows.append
        with self._lock:
            if self._active is not None:
                raise handback_failed("this client already has an active request")
            self._active = ticket
            self._paused = None
        try:
            if self._binding is None:
                raise CopilotError("Could not read the profile's Copilot SDK credentials", 401,
                                   "copilot_auth_required", terminal=True)
            # Resolve while Hermes' profile/secret scope is still bound.
            credential = self._binding.resolve()
            ticket.credential = credential
        except BaseException:
            self._invalidate(key)
            self._settle(ticket)
            raise
        token = credential.token

        async def operation(adapter):
            catalog = await get_models(adapter, token)
            entry = catalog.entries.get(model)
            if entry is None or entry.hidden or entry.unavailable_reason:
                if key and await for_adapter(adapter).reject(key, credential.fingerprint, history):
                    # The session's pause was kept (held, or its deletion
                    # unconfirmed): the hold, not the denial, decides.
                    raise session_held()
                tier = is_fusion_tier_model(model)
                label = "Fusion tier" if tier else "Model"
                reason = (entry.unavailable_reason if entry
                          else f"'{redact(model, 80)}' is not in the Copilot model catalog "
                               "(run `hermes model` to list available models)")
                raise denied(f"{label} not available for this Copilot account" + (f": {reason}" if reason else ""),
                             tier=tier)
            if media and entry.supports_vision is False:
                # Hermes sends images only when told the model sees them, so this
                # is a user override. Its recovery strips images and remembers.
                raise image_unsupported(model)
            if entry.context_length:
                from agent.model_metadata import estimate_messages_tokens_rough
                if estimate_messages_tokens_rough(options["messages"]) > entry.context_length:
                    if key and await for_adapter(adapter).reject(key, credential.fingerprint, history):
                        raise session_held()
                    raise overflow()
            if effort is not None and is_fusion_model(model):
                log.debug("Copilot SDK ignores reasoning_effort for Fusion routing models")
                effort_to_send = None
            else:
                effort_to_send = effort if effort in entry.reasoning_efforts else None
            if key:
                names = ({mid: row.get('name') or row.get('displayName') for mid, row in catalog.models.items()}
                         if ticket.emit_status else None)
                config = Config(credential.fingerprint, (entry.runtime_model, entry.fusion_tier), system,
                                json_text(tools), effort_to_send, options.get("parallel_tool_calls", True) is not False)
                return await for_adapter(adapter).run(key, config, history, credential=credential,
                                                      tools=tools, ticket=ticket, display_names=names, media=media)
            turn = Turn(awaiting_route=entry.runtime_model == "fusion")
            if ticket.emit is not None:
                turn.emit = ticket.emit
            try:
                await adapter.turn(token, model=entry.runtime_model, fusion_tier=entry.fusion_tier,
                                   system=system, history=history[:-1], prompt=history[-1]["content"],
                                   attachments=blobs(history[-1].get("images", ()), media), media=media,
                                   reasoning_effort=effort_to_send, on_event=turn.observe,
                                   credential=credential, limits=ticket.limits, on_progress=ticket.progress)
            except Exception as exc:
                raise map_error(exc, turn.error) from None
            return turn.finish(model, idle=True)[0]

        try:
            with self._lock:
                if ticket.cancelled.is_set():
                    raise InterruptedError("Copilot SDK request cancelled")
                ticket.future = runtime.manager.submit(operation)
        except BaseException:
            self._settle(ticket)
            raise
        return ticket

    def _settle(self, ticket, response=None):
        with self._lock:
            if ticket is not None and self._active is ticket:
                ticket.status_sink = None
                self._active = None
                if response and response.choices[0].finish_reason == "tool_calls" and not ticket.cancelled.is_set():
                    self._paused = ticket

    def _failed(self, ticket, exc):
        if ticket and ticket.future and not ticket.future.done():
            ticket.cancelled.set()
            ticket.future.cancel()
        error = map_error(exc)
        if ticket and ticket.credential is not None and self._binding is not None and error.status_code == 401:
            rejected = self._binding.rejected(ticket.credential, error)
            if rejected is not error:
                self._invalidate(ticket.key, ticket=ticket)
                error = rejected
        if ticket and ticket.continuation and error.code in TIMEOUT_CODES:
            # A timed-out tool round (terminal; a fallback model rebuilds from
            # its results). Other errors keep their class: a retry rebuilds.
            error = handback_timeout(timeout_detail(exc))
        _remember(ticket, exc, error)
        return error

    @staticmethod
    def _wait(ticket):
        """Block until the turn settles, the outer window lapses, or the total is spent."""
        assert ticket.future is not None
        while (wait := ticket.remaining()) > 0:
            try:
                return ticket.future.result(timeout=wait)
            except TimeoutError:
                if ticket.future.done():
                    raise  # the operation's own TimeoutError
        if ticket.future.done():
            return ticket.future.result()  # settled as the window lapsed: the result stands
        raise ticket.timed_out()

    def _sync(self, options):
        if options.get("stream"):
            try:
                return Stream(self, options)
            except Exception as exc:
                raise self._failed(None, exc) from None
        ticket = response = None
        try:
            ticket = self._submit(options)
            response = self._wait(ticket)
            if ticket.cancelled.is_set():
                raise InterruptedError("Copilot SDK request cancelled")
            ticket.flush_status()
            return response
        except Exception as exc:
            raise self._failed(ticket, exc) from None
        finally:
            self._settle(ticket, response)

    async def _async(self, options):
        if options.get("stream"):
            raise invalid("Copilot SDK streaming uses the synchronous Hermes transport")
        ticket = response = None
        try:
            ticket = self._submit(options)
            assert ticket.future is not None
            wrapped = asyncio.wrap_future(ticket.future)
            while not wrapped.done():
                if ticket.future.done():
                    wait = None  # settled: only the hop to this loop is left, never a timeout
                elif (wait := ticket.remaining()) <= 0:
                    raise ticket.timed_out()
                await asyncio.wait({wrapped}, timeout=wait)
            response = wrapped.result()
            if ticket.cancelled.is_set():
                raise asyncio.CancelledError
            ticket.flush_status()
            return response
        except asyncio.CancelledError:
            if ticket:
                ticket.cancelled.set()
                if ticket.future is not None:
                    ticket.future.cancel()
                self._invalidate(ticket.key, ticket=ticket)
            raise
        except Exception as exc:
            raise self._failed(ticket, exc) from None
        finally:
            self._settle(ticket, response)
