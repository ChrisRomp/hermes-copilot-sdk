"""Sanitized OpenAI-shaped failures and Hermes recovery hints."""
import asyncio
import re
from collections.abc import Mapping

import httpx
from openai import APIStatusError

from .redact import describe, redact


class CopilotError(APIStatusError):
    def __init__(self, message, status, code, *, terminal=False, credential_rejected=False, detail=None):
        self.terminal = terminal
        self.credential_rejected = credential_rejected
        # Short, already-redacted reason for a timeout (see timeout_detail).
        self.detail = detail
        body = {"type": "invalid_request_error" if status < 500 else "server_error",
                "message": message, "code": code}
        super().__init__(message, body=body, response=httpx.Response(
            status, request=httpx.Request("POST", "copilot-sdk://runtime/chat/completions"),
        ))


def invalid(message):
    return CopilotError(message, 400, "unsupported_request", terminal=True)


# Image failures keep Hermes's own recovery: its classifier matches "image too
# large" (shrink and retry) and its pre-classification pass matches "does not
# support image input" (strip, retry, remember) and "failed to decode image"
# (strip this attempt). classify() leaves these codes to Hermes.
IMAGE_CODES = frozenset({"image_too_large", "copilot_image_unsupported", "copilot_image_corrupt"})


def image_too_large(message):
    return CopilotError(message, 400, "image_too_large", terminal=True)


def image_corrupt(reason):
    return CopilotError(f"Copilot SDK failed to decode image: {reason}", 400, "copilot_image_corrupt", terminal=True)


def image_unsupported(model):
    return CopilotError(f"{redact(model, 80)} does not support image input (Copilot model catalog)", 400,
                        "copilot_image_unsupported", terminal=True)


def handback_failed(reason):
    return CopilotError(f"Copilot tool hand-back stopped: {reason}. Start a new turn; tools were not replayed.",
                        400, "copilot_tool_state_lost", terminal=True)


def pause_waiting():
    # Terminal: the identical request is not a new turn while its pause is
    # live, and resending it again changes nothing (docs/DESIGN.md#tool-hand-back).
    return CopilotError(
        "Copilot tool hand-back stopped: this request repeats one whose tool calls are still waiting on "
        "Hermes's results, so it was not sent again. Hand back those results or start a new turn.",
        400, "copilot_tool_pause_waiting", terminal=True)


def restart_required():
    # Retryable: a hot reload loaded this copy of the plugin beside an older or
    # different copy that still holds this Hermes home's sessions. Copies never
    # share a session and a second runtime never starts beside one: a gateway
    # restart finishes the upgrade (docs/DESIGN.md#upgrades-restart-the-gateway).
    return CopilotError(
        "The Copilot SDK plugin was updated while the gateway was running, and the previous copy still holds "
        "this profile's sessions, so this request was not sent. Restart the gateway to finish upgrading; "
        "waiting turns continue after the restart.",
        503, "copilot_restart_required")


class SessionHeld(RuntimeError):
    """A paused session was left in place: ``sessions.checkInUse`` reports
    another runtime process holds it, or its deletion wasn't confirmed (the
    check failed, or the runtime refused the delete or didn't answer it)."""


class HeldCancelled(asyncio.CancelledError):
    """A cancellation that left a paused session in place: cancelled before
    the session attached, and its deletion wasn't confirmed (never tried,
    held elsewhere, failed, or itself cancelled). Still a cancellation; the
    pause is kept."""


class SessionDeleted(RuntimeError):
    """A resume failed before the session attached, and the runtime then
    confirmed the paused session's deletion: the pause is gone (the cause is
    the resume failure)."""


class DeletedCancelled(asyncio.CancelledError):
    """A cancellation before the session attached, after which the runtime
    confirmed the paused session's deletion: the pause is gone."""


def session_held():
    # Retryable: another copy of the plugin in this process (a hot reload), or
    # another runtime process, holds this session's paused turn, or the
    # runtime hasn't yet confirmed deleting a paused turn this session left.
    # No replacement is opened or sent beside it. The paused turn may already
    # have been refused, aborted or disconnected (an abandoned hand-back), so
    # the message promises nothing about it.
    return CopilotError(
        "This session's paused turn is still held (by another copy of the Copilot SDK plugin or its runtime, "
        "or because its cleanup isn't confirmed yet), so no replacement was started for this request. This is "
        "temporary: retry shortly. If the plugin was just updated, restart the gateway to finish upgrading. "
        "To start over instead, /new opens a fresh conversation.",
        503, "copilot_session_held")


class PendingRejected(CopilotError):
    """The runtime answered a pending tool result with ``success: false``."""


def handback_rejected():
    error = handback_failed("SDK rejected a pending result")
    return PendingRejected(error.message, 400, "copilot_tool_state_lost", terminal=True)


class TurnTimeout(TimeoutError):
    """A turn ran out of time; ``str()`` says which limit (unresponsive runtime or absolute cap)."""


def handback_timeout(detail):
    # Terminal (not retried as-is, which would stall the same way), but a
    # configured fallback model takes over: its request rebuilds a session
    # with the executed results as history (registry.recovery).
    return CopilotError(
        f"The Copilot SDK turn timed out during a tool round ({detail}) and was cancelled. No tool is run "
        "again: a fallback model or a new turn continues from the executed results. For long turns, raise "
        "copilot_sdk.turn_timeout_seconds.",
        504, "copilot_handback_timeout", terminal=True, detail=detail)


def session_limit(limit):
    # Retryable (classify leaves it to Hermes's 503 backoff): a slot frees as
    # soon as a pause is handed back or cancelled, or a turn finishes.
    return CopilotError(
        f"All {limit} Copilot SDK sessions are running a turn or waiting on Hermes's tool results, so no "
        "new session can open yet. Retry shortly; waiting tool pauses are never dropped to make room.",
        503, "copilot_session_limit")


def no_progress(seconds):
    return CopilotError(
        f"The model produced no output (no reasoning, text or tool call) within {seconds:.0f}s, so "
        "resending the same request is unlikely to help. Lower the reasoning effort or pick another model.",
        504, "copilot_no_progress", terminal=True, detail=f"no runtime progress for {seconds:g}s")


# Codes that mean "this turn ran out of time"; on a tool round they become handback_timeout.
TIMEOUT_CODES = frozenset({"timeout", "copilot_no_progress"})


def timeout_detail(exc):
    """A stable, redacted description of a timeout for handback_timeout's message.

    Plugin timeouts (TurnTimeout, no_progress, a mapped 504) name the limit; any
    other TimeoutError keeps only its class and redacted text, never raw upstream text.
    """
    if isinstance(exc, CopilotError):
        return exc.detail or "timed out"
    text = str(exc)
    if isinstance(exc, TurnTimeout) and text:
        return redact(text, 80)
    if isinstance(exc, TimeoutError) and text:
        return f"timed out; {describe(exc, 80)}"
    return "timed out"


def denied(message, *, tier=False):
    return CopilotError(message, 403, "copilot_fusion_tier" if tier else "copilot_account_policy", terminal=True)


def overflow():
    return CopilotError("The request exceeds the model's context window", 400, "context_length_exceeded")


# Where a record keeps its text and category. session.error uses message and
# errorType; Fusion failures (fusion_completed, fusion_phase_failed) use
# errorMessage and failureReason/reason.
_MESSAGE_KEYS = ("message", "errorMessage")
_KIND_KEYS = ("errorType", "type", "failureReason", "reason")


def _error_fields(*records, depth=3):
    # An event envelope ({"type", "data"}) or an error body ({"error"}) is
    # unwrapped, so the classifier sees the same fields however it's passed.
    for record in records:
        if isinstance(record, Mapping):
            yield record
            if depth:
                yield from _error_fields(record.get("data"), record.get("error"), depth=depth - 1)


def map_error(exc=None, event=None):
    if isinstance(exc, CopilotError):
        return exc
    records = tuple(_error_fields(event, getattr(exc, "data", None), getattr(exc, "body", None)))
    kinds = {str(row[key]).lower() for row in records for key in _KIND_KEYS if row.get(key)}
    codes = {str(row.get("errorCode", row.get("code", ""))).lower() for row in records}
    codes.add(str(getattr(exc, "code", "")).lower())
    message = " ".join([str(exc or ""), *(str(row[key]) for row in records for key in _MESSAGE_KEYS
                                          if row.get(key))]).lower()
    # Policy and tier refusals win over incidental transport/overflow words.
    if ("tier" in kinds or any("tier" in code for code in codes)
            or any(x in message for x in ("fusion tier", "fusiontier", "auto tier"))):
        return denied("The requested Fusion tier is not available for this Copilot account", tier=True)
    if ("policy" in kinds or any("policy" in code for code in codes)
            or codes & {"model_not_available", "model_not_found", "model_disabled"}
            or any(x in message for x in ("not enabled", "not available for", "policy", "model not found", "unknown model"))):
        return denied("The requested model is not available for this Copilot account")
    # SDK 2.0.9's typed query overflow can carry a budget message rather than an error code.
    if codes & {"context_length_exceeded", "prompt_too_long", "context_window_exceeded"} or any(
        x in message for x in ("prompt budget", "context_length_exceeded", "context window exceeded")
    ):
        return overflow()
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if not isinstance(status, int):
        status = next((row[key] for row in records for key in ("statusCode", "status_code", "status")
                       if type(row.get(key)) is int), None)
    if not isinstance(status, int):
        match = re.search(r"\b(400|401|402|403|404|429|5\d\d)\b", message)
        status = int(match[1]) if match else None
    if status == 402 or kinds & {"quota", "billing"} or codes & {"insufficient_quota", "quota_exceeded"}:
        return CopilotError("Copilot billing or quota limit reached", 402, "insufficient_quota", terminal=True)
    if status == 429 or "rate_limit" in kinds or "rate_limit_exceeded" in codes:
        return CopilotError("Copilot rate limit reached", 429, "rate_limit_exceeded", terminal=True)
    if status in (403, 404):
        return denied("Copilot denied access to the requested model or tier")
    if "authentication" in kinds or "no_account" in codes or status == 401:
        return CopilotError("Copilot authentication failed; check your GitHub sign-in", 401,
                            "invalid_api_key", terminal=True, credential_rejected=status == 401)
    if isinstance(exc, TimeoutError):
        detail = redact(exc, 80) if isinstance(exc, TurnTimeout) else ""
        return CopilotError(f"Copilot SDK request timed out{f' ({detail})' if detail else ''}", 504, "timeout",
                            detail=detail or "timed out")
    if status == 400:
        return invalid("Copilot SDK rejected the request")
    return CopilotError("Copilot SDK runtime or inference failed", 503, "service_unavailable")


def classify(error, **kwargs):
    status = kwargs.get("status_code")
    code = getattr(error, "code", None) or kwargs.get("error_code")
    if code in IMAGE_CODES:
        return None
    if code in {"copilot_no_progress", "copilot_handback_timeout"}:
        # Terminal: an identical resend stalls the same way. Keep the timeout
        # reason (honest copy) and let a configured fallback model try; on a
        # tool round it rebuilds from the executed results (no tool re-runs).
        return {"reason": "timeout", "retryable": False, "should_compress": False,
                "should_rotate_credential": False, "should_fallback": True}
    policy = code in {"copilot_account_policy", "copilot_fusion_tier"}
    if policy or status in {401, 402, 403, 429} or isinstance(error, CopilotError) and error.terminal:
        # v0.23.2 recovery dispatches on reason alone, ignoring the rotation
        # flag. Use its non-rotating terminal reasons, retaining HTTP/code.
        # auth_permanent is terminal (no pool rotation) and renders sign-in
        # guidance instead of "rejected this request as malformed".
        auth = status == 401 or code in {"copilot_auth_required", "invalid_api_key"}
        return {"reason": "provider_policy_blocked" if policy else "auth_permanent" if auth else "format_error",
                "retryable": False, "should_compress": False,
                "should_rotate_credential": False, "should_fallback": False}

    return None
