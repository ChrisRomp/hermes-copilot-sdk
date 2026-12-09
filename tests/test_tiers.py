"""Offline tests for metadata-driven Fusion selection and transactional activation."""
from dataclasses import replace
from unittest.mock import Mock

import pytest
from agent import conversation_loop, fallback_cooldown, turn_api_error
from agent.error_classifier import FailoverReason, classify_api_error
from copilot import JsonRpcError
from providers import register_provider

from copilot_sdk import auth, runtime
from copilot_sdk.catalog import invalidate_catalog_cache, normalize_catalog
from copilot_sdk.errors import CopilotError, map_error
from copilot_sdk.facade import _Ticket
from copilot_sdk.profile import profile
from copilot_sdk.registry import Config, Registry


RAW = {
    "models": [{"id": "fixed"}],
    "auto": {"defaultTier": "balance-id", "tiers": [
        {"id": "balance-id", "fusionTier": "standard", "displayName": "Standard", "status": {"enabled": True}},
        {"id": "router-id", "fusionTier": "high", "displayName": "Deep Review", "status": {"enabled": True}},
        {"id": "blocked-id", "fusionTier": "max", "status": {"enabled": True}, "policy": {"state": "disabled"}},
        {"id": "hidden-id", "fusionTier": "internal", "status": {"enabled": True, "pickerVisible": False}},
        {"id": "legacy-id", "status": {"enabled": True}},
    ]},
}


def test_metadata_picker_rows(monkeypatch):
    from copilot_sdk import profile as module
    from hermes_cli import auth_model_picker, config, model_setup
    catalog = normalize_catalog(RAW)
    selectable = ["fixed", "fusion", "fusion-standard", "fusion-high"]
    assert catalog.selectable_ids() == selectable
    assert (catalog.entries["fusion"].runtime_model, catalog.entries["fusion"].fusion_tier) == ("fusion", "standard")
    assert not any("router-id" in key or "legacy-id" in key for key in catalog.entries)
    picker = Mock(return_value="fusion/high")
    persist = Mock()
    monkeypatch.setattr(module, "_load_catalog", lambda *a, **kw: catalog)
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"model": {"provider": profile.name}})
    monkeypatch.setattr(auth, "interactive", lambda: False)
    monkeypatch.setattr(auth, "catalog_key", lambda: "offline")
    monkeypatch.setattr(auth_model_picker, "_prompt_model_selection", picker)
    monkeypatch.setattr(model_setup, "persist_model_selection", persist)
    assert profile.picker_catalog is not None and profile.model_setup_flow is not None
    visible = ["fusion", "fusion-high", "fixed"]
    assert profile.picker_catalog(False) == visible
    profile.model_setup_flow({}, "fusion/high", None)
    assert picker.call_args.kwargs["current_model"] == "fusion-high"
    assert picker.call_args.args == (visible,)
    assert picker.call_args.kwargs["unavailable_models"] == ["fusion-max"]
    assert "policy" in picker.call_args.kwargs["notes"]["fusion-max"]
    assert picker.call_args.kwargs["notes"]["fusion-high"] == "Fusion · Deep Review"
    assert "Standard" in picker.call_args.kwargs["notes"]["fusion"]
    persist.assert_called_once_with("fusion-high", profile.name, base_url=profile.base_url, api_mode="chat_completions")


@pytest.mark.parametrize("default", ["balance-id", "router-id"])
def test_picker_does_not_change_native_routes(default):
    models = [{"id": "z-fixed"}, {"id": "auto"}, {"id": "a-fixed"}]
    tiers = [{**row, "policy": {"state": "enabled"}} for row in reversed(RAW["auto"]["tiers"])]
    catalog = normalize_catalog({"models": models, "auto": {"defaultTier": default, "tiers": tiers}})
    standard = ["fusion-standard"] if default != "balance-id" else []
    assert catalog.picker_ids() == ["fusion", *standard, "fusion-high", "fusion-max", "z-fixed", "a-fixed"]
    assert {"auto", "fusion-standard"} <= set(catalog.selectable_ids())
    assert [catalog.fusion_label(model) for model in ("fusion", "fusion-standard", "fusion-high", "fusion-max")] == [
        "Fusion", "Fusion · Standard", "Fusion · Deep Review", "Fusion · Max",
    ]
    assert all(catalog.fusion_label(model) is None for model in ("auto", "z-fixed", "missing"))
    actual = {key: (entry.runtime_model, entry.fusion_tier) for key, entry in catalog.entries.items()}
    assert actual["auto"] == ("auto", None)
    assert actual["fusion"] == ("fusion", "standard" if default == "balance-id" else "high")
    assert actual["fusion-standard"] == ("fusion", "standard")


def test_explicit_ids_come_only_from_sdk_tiers():
    models = [*RAW["models"], {"id": "fusion/high"}, {"id": "fusion-unknown"}]
    catalog = normalize_catalog({**RAW, "models": models})
    assert "fusion/high" not in catalog.entries and "fusion-unknown" not in catalog.entries
    assert catalog.entry("fusion/high") is catalog.entries["fusion-high"]
    blocked = catalog.entry("fusion/max")
    hidden = catalog.entry("fusion/internal")
    assert blocked is not None and blocked.unavailable_reason == "Disabled by Copilot account policy"
    assert hidden is not None and hidden.hidden
    assert catalog.context_length("fusion/max") is None


def user(text):
    return {"role": "user", "content": text}


def event(kind, **data):
    return {"type": kind, "data": data}


SINGLE = event("session.fusion_resolved", pattern="single", phasePlan=[])
ANSWER = [SINGLE, event("assistant.message", content="answer")]
ARGS = dict(toolCallId="sdk-call", arguments={})
PAUSE = [SINGLE, event("assistant.message", toolRequests=[dict(ARGS, name="probe")]),
         event("external_tool.requested", **ARGS, requestId="sdk-request", toolName="probe", hasHandler=False)]
POLICY = [event("session.error", errorType="query", errorCode="fusion_tier_disabled", message="private detail")]
CRED = auth.SessionCredential("offline", "same-account")
STANDARD = Config(CRED.fingerprint, ("fusion", "standard"), "system", "tools", None, True)
HIGH = replace(STANDARD, model=("fusion", "high"))


class SDK:
    alive = True

    def __init__(self, *rounds):
        self.rounds = list(rounds)
        self.opened = []
        self.advanced = []
        self.dropped = []

    async def open_session(self, token, *, model, fusion_tier, **kwargs):
        handle = (len(self.opened), model, fusion_tier)
        self.opened.append(handle)
        return handle

    async def advance(self, handle, *, on_event, prompt, replies, **kwargs):
        self.advanced.append((handle, prompt, replies))
        events = self.rounds.pop(0)
        if isinstance(events, BaseException):
            raise events
        for row in events:
            on_event(row)
        return events != PAUSE and events != POLICY

    async def drop_session(self, handle, *, abort, confirm=False):
        self.dropped.append((handle, abort))
        return True  # the runtime confirmed the deletion

    async def save_session(self, session_id):
        return True

    def attached_sessions(self):
        return []

    async def prune(self, **kwargs):
        return []

    async def list_models(self, token):
        return RAW

    async def stop(self, **kwargs):
        self.alive = False


def run(registry, config, history):
    tier = config.model[1]
    return registry.run("chat", config, history, credential=CRED, tools=[{"name": "probe"}],
                        ticket=_Ticket(f"fusion-{tier}", None, history[-1]["role"] == "tool"))


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["success", "denied", "cancel"])
async def test_change_stays_pending_through_handback_and_commits_or_rolls_back(ending):
    sdk = SDK(ANSWER, PAUSE, ANSWER if ending == "success" else POLICY, *([ANSWER] * (ending != "success")), ANSWER)
    registry = Registry(sdk)
    await run(registry, STANDARD, [user("initial")])
    previous = registry.sessions["chat"]
    attempted = [*previous.known, user("try high")]
    pause = await run(registry, HIGH, attempted)
    candidate = registry.sessions["chat"]
    assert pause.model == "fusion-high" and pause.choices[0].finish_reason == "tool_calls"
    assert candidate.previous is previous and sdk.dropped == []
    call, = pause.choices[0].message.tool_calls
    continuation = [*candidate.known, {"role": "tool", "tool_call_id": call.id, "content": "ok"}]
    if ending == "success":
        final = await run(registry, HIGH, continuation)
        assert final.model == "fusion-high" and final.choices[0].message.content == "answer"
        assert registry.sessions["chat"] is candidate and candidate.previous is None
        assert sdk.advanced[-1] == (sdk.opened[1], None, [("sdk-request", {"result": "ok"})])
        assert sdk.opened == [(0, "fusion", "standard"), (1, "fusion", "high")]
    else:
        if ending == "cancel":
            await registry.invalidate("chat", ticket=candidate.ticket)
            sdk.rounds.pop(0)
        else:
            with pytest.raises(CopilotError, match="not available") as caught:
                await run(registry, HIGH, continuation)
            assert caught.value.terminal and caught.value.code == "copilot_fusion_tier"
        assert registry.sessions["chat"] is previous
        assert sdk.dropped == [(sdk.opened[1], True)]
        fresh = await run(registry, STANDARD, [*previous.known, user("continue standard")])
        assert fresh.model == "fusion-standard"
        assert sdk.advanced[-1][0] == sdk.opened[0]
        # The pause is gone, so re-sending the attempt is a new turn, as with
        # any stateless provider (no lasting retry fence).
        again = await run(registry, HIGH, attempted)
        assert again.model == "fusion-high" and sdk.advanced[-1][1:] == ("try high", None)
    await registry.close()
    assert sorted(handle for handle, _ in sdk.dropped) == sdk.opened


def test_catalog_denial_does_not_advance_or_drop_confirmed_handle(monkeypatch, tmp_path):
    sdk = SDK(ANSWER, ANSWER)

    async def start(*args):
        return sdk

    monkeypatch.setattr(runtime.SDKAdapter, "start", start)
    manager = runtime.RuntimeManager(tmp_path / "runtime")
    monkeypatch.setattr(runtime, "manager", manager)
    monkeypatch.setattr(auth, "headless_allowed", lambda config=None: True)
    invalidate_catalog_cache()
    client = profile.create_client(api_key="offline-denial")

    def send(model, messages):
        return client.chat.completions.create(model=model, messages=messages,
                                              extra_body={"_copilot_sdk": {"session_id": "chat"}})

    try:
        history = [user("first")]
        first = send("fusion/standard", history)
        assert first.model == "fusion-standard"
        history += [{"role": "assistant", "content": first.choices[0].message.content}, user("second")]
        with pytest.raises(CopilotError, match="not available.*account policy") as caught:
            send("fusion/max", history)
        assert caught.value.code == "copilot_fusion_tier"
        assert len(sdk.advanced) == 1 and sdk.dropped == []
        assert send("fusion-standard", history).model == "fusion-standard"
        assert sdk.opened == [(0, "fusion", "standard")]
    finally:
        manager.close()
        invalidate_catalog_cache()


@pytest.mark.parametrize("failure, reason", [
    (JsonRpcError(-32000, "Rejected [private]", {"errorCode": "fusion_tier_disabled"}), FailoverReason.provider_policy_blocked),
    (JsonRpcError(-32000, "Rejected [private]", {"error": {"code": "model_not_available"}}), FailoverReason.provider_policy_blocked),
    (JsonRpcError(-32000, "Backend unavailable [private]"), FailoverReason.overloaded),
])
def test_pinned_hermes_fallback_spy(monkeypatch, failure, reason):
    register_provider(profile)
    error = map_error(failure)
    assert "private" not in str(error)
    verdict = classify_api_error(error, provider=profile.name, model="fusion-high")
    assert verdict.reason is reason
    fallback = reason is FailoverReason.overloaded
    assert verdict.retryable == fallback
    if not fallback:
        assert not verdict.should_fallback
    assert not verdict.should_rotate_credential
    agent = Mock()
    agent._has_pending_fallback.return_value = True
    agent._try_recover_primary_transport.return_value = False
    agent._try_activate_fallback.return_value = True
    agent._summarize_api_error.return_value = str(error)
    monkeypatch.setattr(conversation_loop, "_credential_refresh_profile", lambda _: None)
    monkeypatch.setattr(conversation_loop, "_arm_fallback_restart", lambda *args: "")
    monkeypatch.setattr(fallback_cooldown, "_mark_entitlement_rejected_model", lambda *args: None)
    monkeypatch.setattr(turn_api_error, "settle_delivered_partial", lambda *args: "")

    settled = turn_api_error.settle_unrecovered_error(
        agent, api_error=error, classified=verdict, _retry=Mock(primary_recovery_attempted=True),
        status_code=error.status_code, error_msg=str(error), is_context_length_error=False,
        is_rate_limited=False, _is_zai_coding_overload=False, _provider=profile.name,
        _base=profile.base_url, _model="fusion-high", messages=[], api_messages=[], api_kwargs={},
        active_system_prompt="", conversation_history=[], approx_tokens=0, retry_count=1,
        max_retries=1, compression_attempts=0, api_call_count=1,
    )
    assert settled.action == ("break" if fallback else "return")
    if fallback:
        agent._try_activate_fallback.assert_called_once_with(reason=reason, reset_at=None)
    else:
        assert settled.result is not None
        assert settled.result["failure_retryable"] is False
        assert "policy on your account" in settled.result["final_response"]
        agent._try_activate_fallback.assert_not_called()
