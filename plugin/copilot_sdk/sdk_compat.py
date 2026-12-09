"""Copilot Python SDK 2.0.9 compatibility boundary (no SDK import at load time)."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import subprocess
from typing import Any, Callable
from uuid import uuid4

from .auth import SessionCredential
from .catalog import is_fusion_model
from .errors import (DeletedCancelled, HeldCancelled, SessionDeleted, SessionHeld, TurnTimeout, handback_failed,
                     handback_rejected, no_progress)
from .limits import TurnLimits
from .reconcile import blobs, tool_image_note, tool_reply
from .redact import describe, redact

log = logging.getLogger(__name__)
_RPC_TIMEOUT = 30
_CLEANUP_TIMEOUT = 4
# Newest historical user images imported on rebuild, whatever the catalog's
# max_prompt_images says: the runtime doesn't enforce it (docs/DESIGN.md).
# Matches Hermes's own vision.replay_recent_images default.
_HISTORY_IMAGES = 3
# Bound on waiting for root session.idle after an abort (docs/DESIGN.md#cancellation-contract).
_SETTLE_TIMEOUT = 10
# Runtime-side context changes: logged and counted only, never acted on.
_CONTEXT_EVENTS = frozenset({
    "session.compaction_start", "session.compaction_summarized", "session.compaction_complete",
    "session.truncation", "session.context_cleared",
})
# Liveness during silence (docs/DESIGN.md#progress-and-timeouts). Silence is
# not a stall: a Fusion judge, a long prefill or a runtime compaction can send
# nothing for minutes and the runtime has no guaranteed heartbeat. After this
# much quiet the runtime gets a ping (one outstanding per runtime, at most one
# per interval); an answer shows it's responsive, not that the model is working.
_PING_EVERY = 20.0
_PING_TIMEOUT = 10.0
# Never probe more often than this, however small the configured window.
_PING_FLOOR = 1.0
_CONTEXT_FIELDS = (("switchTargetModel", "switch_target_model"),
                   ("targetPromptTokenLimit", "target_prompt_token_limit"))
_EventCallback = Callable[[dict[str, Any]], None]
# Session bookkeeping the runtime emits before the model produces anything.
_NOT_PROGRESS = frozenset({
    "user.message", "system.message", "assistant.turn_start", "session.tool_baseline",
    "session.usage_checkpoint", "pending_messages.modified", "session.info",
})


def _create_client(base: Path, env: dict[str, str]) -> Any:
    from copilot import CopilotClient, RuntimeConnection

    return CopilotClient(
        mode="empty",
        runtime=RuntimeConnection.for_spawned_stdio(
            base_directory=str(base), working_directory=str(base), env=env,
        ),
        github={"use_logged_in_user": False},
    )


def _require_token(token: str) -> None:
    if not isinstance(token, str) or not token.strip():
        raise ValueError("A Copilot GitHub token is required")


def _token_provider(credential: SessionCredential, session_id: str) -> Callable[..., dict[str, Any]]:
    def provide(args: dict[str, Any]) -> dict[str, Any]:
        reason = args["reason"]
        if (args["host"] not in {"github.com", "https://github.com"}
                or args.get("session_id") != session_id
                or getattr(reason, "value", reason) != "initial"):
            return {"kind": "cancelled"}
        ttl = credential.remaining_seconds()
        if ttl is None or ttl <= 3600:
            return {"kind": "cancelled"}
        return {"kind": "token", "accessToken": credential.token, "tokenType": "Bearer", "expiresIn": ttl}

    return provide


def _history_events(history: list[dict[str, Any]], media: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    events = []
    open_calls = set()
    # Only user.message accepts attachments on import. Keep the newest
    # _HISTORY_IMAGES images; older ones become a text note.
    limit = _HISTORY_IMAGES
    budget = sum(len(m.get("images", ())) for m in history if m.get("role") == "user")
    for message in history:
        role, content = message.get("role"), message.get("content")
        if role == "tool":
            cid = message["tool_call_id"]
            if cid not in open_calls:
                raise handback_failed("history contains an unmatched tool result")
            open_calls.remove(cid)
            reply = tool_reply(content)
            if images := message.get("images", ()):
                # importConversation has no tool-result attachments: the live
                # session saw these pixels, a rebuilt one gets a note.
                note = tool_image_note(images)
                reply["result"] = f"{reply['result']}\n{note}" if reply["result"] else note
            result = ({"success": False, "error": {"message": reply["error"]}, "result": {"content": reply["result"]}}
                      if "error" in reply else {"success": True, "result": {"content": reply["result"]}})
            events.append({"type": "tool.execution_complete", "data": {"toolCallId": cid, **result}})
            continue
        if open_calls:
            raise handback_failed("history contains an incomplete tool batch")
        data: dict[str, Any] = {"content": content}
        if role == "assistant":
            data["messageId"] = str(uuid4())
        if images := (message.get("images", ()) if role == "user" else ()):
            # budget counts this and later rows' images; skip the oldest overflow.
            skip = max(0, min(len(images), budget - limit))
            budget -= len(images)
            if skip:
                note = "[Earlier image omitted]" if skip == 1 else f"[{skip} earlier images omitted]"
                data["content"] = f"{content}\n{note}" if content else note
            if kept := images[skip:]:
                data["attachments"] = blobs(kept, media or {})
        events.append({"type": f"{role}.message", "data": data})
        for call in message.get("tool_calls", ()):
            cid = call["id"]
            if cid in open_calls:
                raise handback_failed("history contains duplicate tool call IDs")
            open_calls.add(cid)
            fn = call["function"]
            args = json.loads(fn["arguments"])
            data.setdefault("toolRequests", []).append({"name": fn["name"], "toolCallId": cid, "arguments": args})
            events.append({"type": "tool.execution_start", "data": {"toolName": fn["name"], "toolCallId": cid,
                                                                        "arguments": args}})
    if open_calls:
        raise handback_failed("history contains an incomplete tool batch")
    return events


def _tool_options(tools):
    from copilot import Tool
    from copilot._generated import rpc
    from copilot._generated.session_events import PermissionRequestCustomTool

    names = frozenset(tool["name"] for tool in tools)

    def permission(req, _invocation):
        if (isinstance(req, PermissionRequestCustomTool) and req.tool_name in names
                and not req.managed_approval_required):
            return rpc.PermissionDecisionApproveOnce()
        return rpc.PermissionDecisionReject()

    # Hermes executes every tool. A bare name in available_tools also matches a
    # runtime built-in or MCP tool of the same name (the GitHub MCP server's
    # web_search shadowed Hermes's), so qualify every entry as custom:<name>.
    return ({"definitions": [Tool(t["name"], t["description"], parameters=t["parameters"], handler=None)
                              for t in tools], "available_tools": [f"custom:{n}" for n in sorted(names)]},
            {"on_request": permission})


# Runtime extras kept off so the model only sees Hermes's tools; docs/TOOL-SCOPE.md
# lists what each option covers and what cannot be disabled.
BUILTIN_MCP_SERVERS = ("github-mcp-server",)


def _session_options():
    """Session hygiene (docs/DESIGN.md#session-options); not compaction or iteration guarantees."""
    from copilot import AutopilotOptions

    return {
        "state": {"infinite_sessions": {"enabled": False}},
        "execution": {"autopilot": AutopilotOptions(continuation_enabled=False)},
    }


class _Lifecycle:
    """Root idle state and context-event counters for one session, tracked from creation."""

    __slots__ = ("idle", "settled", "counts")

    def __init__(self):
        self.idle = True
        self.settled = asyncio.Event()
        self.settled.set()
        self.counts: dict[str, int] = {}

    def busy(self) -> None:
        self.idle = False
        self.settled.clear()

    def observe(self, session_id: str, event: dict[str, Any]) -> None:
        if event.get("agentId"):
            return
        kind = event.get("type")
        if kind == "session.idle":
            self.idle = True
            self.settled.set()
        elif kind in _CONTEXT_EVENTS:
            self.counts[kind] = self.counts.get(kind, 0) + 1
            data = event.get("data") or {}
            extra = "".join(f" {name}={redact(data[wire], 80)}" for wire, name in _CONTEXT_FIELDS
                            if data.get(wire) is not None)
            log.info("Copilot SDK runtime context event %s (#%d) on session %s%s",
                     kind, self.counts[kind], session_id, extra)


def _scope_options():
    return {
        "mcp": {"servers": {}, "disabled_servers": list(BUILTIN_MCP_SERVERS)},
        "skills": {"enabled": False, "included_builtin_skills": []},
        "agents": {"included_builtin_agents": [], "local_discovery_only": True},
    }


class SDKAdapter:
    """One started SDK connection. All use is confined to the runtime loop."""

    def __init__(self, client: Any, wire: Any, base: Path):
        self._client = client
        self._wire = wire
        self._base = base
        self._child = client._cli_process
        self._callbacks: dict[str, _EventCallback] = {}
        self._session_fingerprints: dict[str, tuple] = {}
        self._lifecycles: dict[str, _Lifecycle] = {}
        # Liveness probe shared by every turn on this runtime.
        self._ping: asyncio.Task | None = None
        self._pinged_at = float("-inf")
        self._answered_at = float("-inf")

        # The typed event decoder drops some wire fields. Preserve the SDK's
        # dispatch (including its own completion waiters), then fan out raw events.
        original = wire.notification_handler

        def dispatch(method: str, params: dict[str, Any]) -> None:
            try:
                if original is not None:
                    original(method, params)
            finally:
                if method == "session.event":
                    sid = params["sessionId"]
                    if (state := self._lifecycles.get(sid)) is not None:
                        try:
                            state.observe(sid, params["event"])
                        except Exception as exc:
                            log.debug("Copilot SDK lifecycle observer failed (%s)", describe(exc))
                    if callback := self._callbacks.get(sid):
                        callback(params["event"])

        wire.set_notification_handler(dispatch)

    @classmethod
    async def start(cls, base: Path, env: dict[str, str], timeout: float) -> SDKAdapter:
        client = None
        try:
            async with asyncio.timeout(timeout):
                # SDK's constructor may download/verify a runtime; it doesn't spawn.
                client = await asyncio.to_thread(_create_client, base, env)
                await client.start()
                return cls(client, await client._started_client(), base)
        except BaseException:
            if client is not None:
                try:
                    await cls._stop_client(client, client._cli_process, graceful=False, timeout=_CLEANUP_TIMEOUT)
                except Exception as exc:
                    log.warning("Failed to clean up unsuccessful Copilot SDK startup (%s)", type(exc).__name__)
                    log.debug("Copilot SDK startup cleanup failure: %s", describe(exc, 500))
            raise

    @property
    def alive(self) -> bool:
        return self._child is not None and self._child.poll() is None and not self._wire._transport_closed

    @staticmethod
    async def _stop_client(client: Any, child: Any, *, graceful: bool, timeout: float) -> None:
        try:
            if graceful:
                try:
                    await asyncio.wait_for(client.stop(), timeout)
                    if child is None or child.poll() is not None:
                        return
                except Exception:
                    pass
            await asyncio.wait_for(client.force_stop(), timeout)
        finally:
            # Retain the original Popen; the SDK may clear its own reference
            # during a partially completed stop. Never signal a bare PID.
            if child is not None and child.poll() is None:
                try:
                    child.kill()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.to_thread(child.wait, timeout=timeout)
                except subprocess.TimeoutExpired:
                    raise RuntimeError("Copilot SDK child did not exit after kill") from None

    async def stop(self, *, graceful: bool, timeout: float) -> None:
        if graceful and (registry := getattr(self, "registry", None)) is not None:
            await registry.close()
        if self._ping is not None:
            self._ping.cancel()
        await self._stop_client(self._client, self._child, graceful=graceful, timeout=timeout)

    async def account_quota(self, token: str) -> dict[str, Any]:
        from copilot._generated.rpc import AccountGetQuotaRequest

        _require_token(token)
        params = AccountGetQuotaRequest(git_hub_token=token).to_dict()
        # Keep the decoded wire response: the 2.0.9 typed result discards
        # tokenBasedBilling and overageEntitlement and rejects partial rows.
        async with asyncio.timeout(4.0):
            return await self._wire.request("account.getQuota", params)

    async def list_models(self, token: str) -> dict[str, Any]:
        _require_token(token)
        # This is the client-scoped RPC, not an authenticated session method.
        # SDK 2.0.9 explicitly documents gitHubToken for selecting its account.
        try:
            async with asyncio.timeout(_RPC_TIMEOUT):
                response = await self._wire.request("models.list", {"gitHubToken": token})
        except Exception as exc:
            if token in str(exc):
                # map_error classifies on these words; keep them, drop the rest.
                raise RuntimeError(redact(str(exc).replace(token, "[redacted]"), 500)) from None
            raise
        if not isinstance(response, dict):
            raise RuntimeError("Copilot SDK returned an invalid model catalog")
        return response

    def _session_config(self, session_id: str, credential: SessionCredential, *, model: str,
                        fusion_tier: str | None, reasoning_effort: str | None, system: str | None,
                        tools=(), parallel=None) -> dict[str, Any]:
        """The session configuration shared by create and resume: a resumed
        session gets exactly what its creation had (auth bound to its ID,
        Hermes's handler-less tools, scope and hygiene options)."""
        github_auth = ({"token": credential.token} if credential.expires_at_ms is None else
                       {"token_provider": _token_provider(credential, session_id)})
        tool_config, permissions = _tool_options(tools)
        inference = {}
        if reasoning_effort is not None:
            if is_fusion_model(model) or fusion_tier is not None:
                log.debug("Copilot SDK ignores reasoning_effort for Fusion routing models")
            else:
                inference["reasoning_effort"] = reasoning_effort
        if parallel is not None:
            inference["allow_multiple_tool_calls"] = parallel
        return dict(
            model=model, enable_config_discovery=False,
            config_directory=str(self._base), working_directory=str(self._base),
            github={**github_auth, "fetch_managed_settings": False,
                    "telemetry_enabled": False, "interactive_user": False},
            tools=tool_config, permissions=permissions, events={"streaming": True},
            **_scope_options(), **_session_options(),
            system_message={"mode": "replace", "content": system} if system is not None else None,
            inference=inference or None,
        )

    async def resume_session(
        self, session_id: str, *, credential: SessionCredential, model: str, fusion_tier: str | None,
        reasoning_effort: str | None, system: str | None, tools=(), parallel=None,
    ) -> tuple[str, Any]:
        """Reattach a paused session that a previous runtime generation left in
        this home (docs/DESIGN.md#resume-after-a-runtime-loss). The session
        keeps its pending external tool calls; the caller reconciles them
        (pending_requests) before handing results back. The Fusion tier is
        not set again: the session keeps its persisted one.

        Every failure says what became of the persisted session, and only a
        confirmed deletion ends the pause: SessionDeleted (DeletedCancelled
        for a cancellation) once the runtime confirmed it; SessionHeld
        (HeldCancelled) when it was left in place, because another runtime
        process holds it (reported by the first check or by the failed
        attach's deletion guard) or its deletion wasn't confirmed (the guard
        or the delete failed, was refused or was cancelled, or a cancellation
        came before anything was tried). Any other exception (the first check
        failed) or a cancellation without a runtime touched nothing."""
        _require_token(credential.token)
        if session_id in self._lifecycles:
            raise RuntimeError("the session is already attached to this runtime")
        session = None
        options = self._session_config(session_id, credential, model=model, fusion_tier=fusion_tier,
                                       reasoning_effort=reasoning_effort, system=system, tools=tools,
                                       parallel=parallel)
        try:
            async with asyncio.timeout(_RPC_TIMEOUT):
                held = await self.in_use([session_id])
        except asyncio.CancelledError as exc:
            raise HeldCancelled("cancelled before the session was checked; left in place") from exc
        if held:
            raise SessionHeld("another runtime process holds the session")
        lifecycle = self._lifecycles[session_id] = _Lifecycle()
        # A paused turn: an abort must wait for its idle.
        lifecycle.busy()
        try:
            async with asyncio.timeout(_RPC_TIMEOUT):
                session = await self._client.resume_session(
                    session_id, continue_pending_work=True, allow_transcript_recovery=False, **options)
            if getattr(session, "transcript_recovery", None) is not None:
                # The runtime repaired a damaged transcript by dropping lines:
                # the pause it holds may not be the one Hermes answered.
                raise RuntimeError("the runtime recovered a damaged transcript")
            self._session_fingerprints[session_id] = credential.fingerprint
            return session_id, session
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            try:
                dropped = await self.drop_session((session_id, session), abort=session is not None, confirm=True)
            except asyncio.CancelledError as again:
                # Cancelled inside the deletion guard: nothing confirms the
                # session is gone, so the caller keeps the pause as it is.
                raise HeldCancelled("cancelled before the session's deletion was confirmed") from (
                    exc if cancelled else again)
            if dropped is False:
                # Left in place (held elsewhere, or the deletion unconfirmed):
                # the caller keeps the pause as it is (never rebuilds beside it).
                if cancelled:
                    raise HeldCancelled("cancelled; the session was left in place") from exc
                if isinstance(exc, Exception):
                    raise SessionHeld("the session was left in place") from exc
            elif dropped:
                if cancelled:
                    raise DeletedCancelled("cancelled; the session was deleted") from exc
                if isinstance(exc, Exception):
                    raise SessionDeleted("the session could not be resumed and was deleted") from exc
            raise

    async def pending_requests(self, handle) -> list[dict[str, Any]]:
        """The session's external tool calls still waiting for a result (wire rows)."""
        session_id, _ = handle
        async with asyncio.timeout(_RPC_TIMEOUT):
            response = await self._wire.request("session.tools.listPendingRequests", {"sessionId": session_id})
        items = response.get("items") if isinstance(response, dict) else None
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise RuntimeError("Copilot SDK returned an invalid pending request list")
        return items

    async def save_session(self, session_id: str) -> bool:
        """Flush the session's buffered events to disk, so a paused turn survives
        a runtime kill (docs/DESIGN.md#resume-after-a-runtime-loss). Never
        raises: an unflushed pause still falls back to a rebuild."""
        from copilot._generated.rpc import SessionsSaveRequest

        params = SessionsSaveRequest(session_id=session_id, force=True).to_dict()
        try:
            async with asyncio.timeout(_CLEANUP_TIMEOUT):
                await self._wire.request("sessions.save", params)
        except Exception as exc:
            log.info("Copilot SDK could not flush paused session %s (%s)", session_id, type(exc).__name__)
            log.debug("Copilot SDK session flush failure: %s", describe(exc, 500))
            return False
        return True

    async def in_use(self, session_ids: list[str]) -> list[str]:
        """The given sessions that another running runtime process holds."""
        from copilot._generated.rpc import SessionsCheckInUseRequest

        params = SessionsCheckInUseRequest(session_ids=list(session_ids)).to_dict()
        response = await self._wire.request("sessions.checkInUse", params)
        held = response.get("inUse") if isinstance(response, dict) else None
        if not isinstance(held, list):
            raise RuntimeError("Copilot SDK returned an invalid in-use list")
        return [sid for sid in held if sid in session_ids]

    async def prune(self, *, older_than_days: int, exclude: list[str], dry_run: bool) -> list[str]:
        """Delete (or with *dry_run* list) this home's sessions untouched for
        *older_than_days*, never one in *exclude* or a named one."""
        from copilot._generated.rpc import SessionsPruneOldRequest

        params = SessionsPruneOldRequest(older_than_days=older_than_days, dry_run=dry_run,
                                         exclude_session_ids=list(exclude), include_named=False).to_dict()
        async with asyncio.timeout(_RPC_TIMEOUT):
            response = await self._wire.request("sessions.pruneOld", params)
        rows = response.get("candidates" if dry_run else "deleted") if isinstance(response, dict) else None
        if not isinstance(rows, list):
            raise RuntimeError("Copilot SDK returned an invalid prune result")
        return [row if isinstance(row, str) else str((row or {}).get("sessionId")) for row in rows]

    async def open_session(
        self, token: str, *, model: str, fusion_tier: str | None,
        reasoning_effort: str | None, system: str | None,
        history: list[dict[str, Any]], credential: SessionCredential | None = None,
        tools=(), parallel=None, media: dict[str, Any] | None = None,
    ) -> tuple[str, Any]:
        _require_token(token)
        events = _history_events(history, media)
        session_id = str(uuid4())
        credential = credential or SessionCredential(token, "explicit")
        if credential.token != token:
            raise ValueError("Copilot session credential does not match the selected token")
        session = None
        options = self._session_config(session_id, credential, model=model, fusion_tier=fusion_tier,
                                       reasoning_effort=reasoning_effort, system=system, tools=tools,
                                       parallel=parallel)
        self._lifecycles[session_id] = _Lifecycle()
        try:
            async with asyncio.timeout(_RPC_TIMEOUT):
                session = await self._client.create_session(session_id=session_id, **options)
                if events:
                    await self._wire.request("session.history.importConversation", {
                        "sessionId": session_id, "events": events,
                    })
                if fusion_tier is not None:
                    await session.set_fusion_tier(fusion_tier)
            self._session_fingerprints[session_id] = credential.fingerprint
            return session_id, session
        except BaseException:
            await self.drop_session((session_id, session), abort=False, created=True)
            raise

    def _probe(self, every: float, timeout: float) -> asyncio.Task:
        """The runtime's liveness ping: one outstanding at a time, at most one per ``every``."""
        loop = asyncio.get_running_loop()
        if self._ping is None or (self._ping.done() and loop.time() - self._pinged_at >= every):
            self._pinged_at = loop.time()
            self._ping = loop.create_task(self._ping_once(timeout))
        return self._ping

    async def _ping_once(self, timeout: float) -> bool:
        # The wire, not client.ping(): that would start a stopped client.
        try:
            await asyncio.wait_for(self._wire.request("ping", {"message": "hermes-liveness"}), timeout)
        except Exception as exc:
            log.info("Copilot SDK runtime did not answer a liveness ping (%s)", describe(exc))
            return False
        self._answered_at = asyncio.get_running_loop().time()
        return True

    async def advance(self, handle, *, prompt=None, replies=None, on_event, ready=lambda: False, attachments=None,
                      limits: TurnLimits | None = None, on_progress: Callable[[], None] | None = None):
        """Drive until idle/error or a complete live tool batch; None prompt starts an empty send.

        Silence alone never ends a turn. After quiet the runtime is pinged; the
        turn fails early only when nothing (event or ping answer) has come from
        the runtime for ``limits.idle`` or its process or transport is gone.
        ``limits.cap`` bounds the whole turn (docs/DESIGN.md#progress-and-timeouts).
        ``on_progress`` runs on each progress event and each ping answer.
        """
        from copilot._generated import rpc

        session_id, session = handle
        limits = limits or TurnLimits()
        callback_error: Exception | None = None
        finished = asyncio.Event()
        turn_id = str(uuid4())
        consumed = replies is not None or prompt is None
        idle = False
        progressed = False
        gone = False
        loop = asyncio.get_running_loop()
        cap_at = loop.time() + limits.cap
        heard = fed = loop.time()  # last word from the runtime; last outer-guard feed
        every = max(_PING_FLOOR, min(_PING_EVERY, limits.idle / 3))
        armed: asyncio.Timeout | None = None
        watcher: asyncio.Task | None = None

        def window() -> float:
            return min(heard + limits.idle, cap_at)

        def hear(at: float) -> None:
            nonlocal heard
            if at > heard:
                heard = at
                if armed is not None and not armed.expired():
                    armed.reschedule(window())

        def feed() -> None:
            nonlocal fed
            fed = loop.time()
            if on_progress is not None:
                on_progress()

        async def liveness() -> None:
            # During silence, a responsive runtime keeps the turn (and the
            # outer guards and stream keepalive) going up to the cap.
            nonlocal gone
            while True:
                await asyncio.sleep(max(0.0, max(fed, self._pinged_at) + every - loop.time()))
                if loop.time() - fed < every:
                    continue
                if await asyncio.shield(self._probe(every, min(_PING_TIMEOUT, every))):
                    hear(self._answered_at)
                    feed()
                elif not self.alive:
                    gone = True
                    finished.set()
                    return

        def deliver(event: dict[str, Any]) -> None:
            nonlocal callback_error, consumed, idle, progressed
            hear(loop.time())
            if callback_error is None and not event.get("checkpoint"):
                try:
                    kind = event.get("type")
                    if consumed and kind not in _NOT_PROGRESS:
                        # Any runtime activity, sub-agents included (Fusion
                        # phases, usage, deltas, tool events), is progress.
                        progressed = True
                        feed()
                    data = event.get("data") or {}
                    if kind == "user.message" and data.get("clientTurnId") == turn_id:
                        consumed = True
                    if not event.get("agentId") and consumed and kind == "session.idle":
                        idle = True
                    on_event(event)
                    if idle or (not event.get("agentId") and kind == "session.error") or (consumed and ready()):
                        finished.set()
                except Exception as exc:
                    callback_error = exc
                    finished.set()

        try:
            self._callbacks[session_id] = deliver
            if (state := self._lifecycles.get(session_id)) is not None:
                # Busy from before the send, so a later abort waits for its idle.
                state.busy()
            # Don't assume session.idle arrives when the transport dies: the
            # manager independently races this operation against the watchdog.
            async with asyncio.timeout_at(window()) as armed:
                # Session setup is done; outer guards measure from here too.
                feed()
                watcher = loop.create_task(liveness())
                if replies is None:
                    item = {"prompt": prompt, **({"attachments": attachments} if attachments else {})}
                    await self._wire.request("session.sendMessages", {
                        "sessionId": session_id, "messages": [] if prompt is None else [item],
                        "clientTurnId": turn_id,
                    })
                else:
                    for rid, payload in replies:
                        # Top-level HandlePendingToolCallRequest.error is for
                        # unhandled host exceptions and hides the text from the
                        # LLM. Structured ExternalToolTextResultForLlm preserves
                        # both failure status and LLM-visible output, and skips
                        # duplicate SDK spillover after Hermes's own budget pass.
                        ext = {"textResultForLlm": payload["result"],
                               "resultType": "failure" if "error" in payload else "success",
                               "skipLargeOutputProcessing": True}
                        if "error" in payload:
                            ext["error"] = payload["error"]
                        if payload.get("binary"):
                            # Tool-result images (live-verified on GPT and Claude models).
                            ext["binaryResultsForLlm"] = payload["binary"]
                        reply = await session.rpc.tools.handle_pending_tool_call(
                            rpc.HandlePendingToolCallRequest.from_dict({
                                "requestId": rid,
                                "result": ext,
                            }))
                        if not reply.success:
                            raise handback_rejected()
                await finished.wait()
                if gone:
                    raise ConnectionError("Copilot SDK runtime exited or its stdio connection closed")
        except TimeoutError:
            if armed is None or not armed.expired():
                raise  # an inner operation's own timeout, not this turn's window
            if (armed.when() or 0.0) < cap_at:
                # The runtime itself went quiet: no event and no ping answer.
                raise TurnTimeout(f"no runtime event or liveness answer for {limits.idle:g}s") from None
            if not progressed:
                # A responsive runtime, but nothing but bookkeeping for the whole
                # turn: a model that never starts (seen with gemini at high
                # reasoning effort) does the same on an identical resend.
                raise no_progress(limits.cap) from None
            raise TurnTimeout(f"reached the {limits.cap:g}s turn limit") from None
        finally:
            armed = None
            if watcher is not None:
                watcher.cancel()
            self._callbacks.pop(session_id, None)
        if callback_error is not None:
            raise callback_error
        return idle

    async def drop_session(self, handle, *, abort, created=False, confirm=False):
        """Abort (bounded), disconnect and delete a session. Returns True once
        the runtime confirmed the deletion, None without a live runtime
        (nothing could be deleted; the caller keeps the ID for the next one),
        and False when the session was left in place: a persisted session
        this runtime hasn't attached (not one it just *created*) is deleted
        only when sessions.checkInUse shows no other runtime process holds
        it, and is left in place unless the runtime then confirms its
        deletion (a refused, failed or timed-out delete). An attached one's
        failed delete is logged and still returns True, unless *confirm*."""
        session_id, session = handle
        self._callbacks.pop(session_id, None)
        self._session_fingerprints.pop(session_id, None)
        # The lifecycle observer stays installed until the abort has settled.
        state = self._lifecycles.get(session_id)
        try:
            if self.alive and session is not None:
                if abort:
                    await self._abort_and_settle(session_id, session, state)
                await self._clean(session.disconnect, "disconnect")
        finally:
            self._lifecycles.pop(session_id, None)
        if not self.alive:
            return None
        if session is None and not created:
            return await self._unheld(session_id) and await self._delete(session_id, persisted=True)
        deleted = await self._delete(session_id, quiet=session is None)
        return deleted or not confirm

    async def _delete(self, session_id: str, *, quiet: bool = False, persisted: bool = False) -> bool:
        """Delete a session; whether the runtime confirmed it (the SDK raises
        unless the runtime reports success)."""
        try:
            await asyncio.wait_for(self._client.delete_session(session_id), _CLEANUP_TIMEOUT)
        except Exception as exc:
            if persisted:
                log.info("Copilot SDK could not delete session %s (%s); left in place",
                         session_id, type(exc).__name__)
            elif not quiet:
                log.warning("Copilot SDK session delete failed (%s)", type(exc).__name__)
            log.debug("Copilot SDK session delete failure: %s", describe(exc, 500))
            return False
        return True

    async def _unheld(self, session_id: str) -> bool:
        """Whether no other runtime process holds the session (a failed check counts as held)."""
        try:
            async with asyncio.timeout(_CLEANUP_TIMEOUT):
                held = await self.in_use([session_id])
        except Exception as exc:
            log.info("Copilot SDK could not check whether session %s is in use (%s); left in place",
                     session_id, type(exc).__name__)
            log.debug("Copilot SDK in-use check failure: %s", describe(exc, 500))
            return False
        if held:
            log.info("Copilot SDK: another runtime process holds session %s; left in place", session_id)
            return False
        return True

    async def _abort_and_settle(self, session_id: str, session: Any, state: _Lifecycle | None) -> bool:
        """Abort, then wait (bounded) for root session.idle. Returns whether settlement was observed."""
        from copilot.rpc import AbortRequest

        if state is not None and state.idle:
            # Aborting an idle session emits no new idle; there is nothing to unwind.
            return True
        try:
            result = await asyncio.wait_for(session.rpc.abort(AbortRequest()), _CLEANUP_TIMEOUT)
        except Exception as exc:
            log.warning("Copilot SDK session abort failed (%s); session %s treated as unsettled",
                        type(exc).__name__, session_id)
            log.debug("Copilot SDK abort failure for session %s: %s", session_id, describe(exc, 500))
            return False
        if not getattr(result, "success", False):
            # The runtime's reason is upstream text: a short redacted excerpt at
            # warning, a longer (still redacted) one at debug.
            reason = getattr(result, "error", None)
            log.warning("Copilot SDK abort refused by runtime for session %s (%s); treated as unsettled",
                        session_id, redact(reason, 120) if reason else "no reason given")
            if reason:
                log.debug("Copilot SDK abort refusal for session %s: %s", session_id, redact(reason, 500))
            return False
        if state is None:
            return False
        try:
            started = asyncio.get_running_loop().time()
            await asyncio.wait_for(state.settled.wait(), _SETTLE_TIMEOUT)
        except TimeoutError:
            log.warning("Copilot SDK session %s did not reach idle within %ss after abort; continuing",
                        session_id, _SETTLE_TIMEOUT)
            return False
        log.info("Copilot SDK session %s settled (root idle) %.2fs after abort",
                 session_id, asyncio.get_running_loop().time() - started)
        return True

    def context_events(self, session_id: str) -> dict[str, int]:
        """Per-session counts of runtime context events (observability only)."""
        state = self._lifecycles.get(session_id)
        return dict(state.counts) if state else {}

    def attached_sessions(self) -> list[str]:
        """Sessions this runtime has open for the plugin (registry or auxiliary)."""
        return list(self._lifecycles)

    async def turn(self, token, *, prompt, on_event, attachments=None, limits=None, on_progress=None, **options):
        """Ephemeral caller (auxiliary models); images ride as current-turn blobs."""
        handle = await self.open_session(token, **options)
        succeeded = False
        try:
            await self.advance(handle, prompt=prompt, on_event=on_event, attachments=attachments,
                               limits=limits, on_progress=on_progress)
            succeeded = True
        finally:
            await self.drop_session(handle, abort=not succeeded)

    @staticmethod
    async def _clean(call: Callable[..., Any], step: str, *, quiet: bool = False) -> None:
        try:
            await asyncio.wait_for(call(), _CLEANUP_TIMEOUT)
        except Exception as exc:
            if not quiet:
                log.warning("Copilot SDK session %s failed (%s)", step, type(exc).__name__)
            log.debug("Copilot SDK session %s failure: %s", step, describe(exc, 500))
