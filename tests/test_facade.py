import asyncio
import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest
from agent.auxiliary_client import _to_async_client
from agent.error_classifier import classify_api_error
from agent.transports.chat_completions import ChatCompletionsTransport
from agent.usage_pricing import estimate_usage_cost, normalize_usage
from providers import register_provider

from copilot_sdk import auth, runtime
from copilot_sdk.auth import SessionCredential
from copilot_sdk.catalog import invalidate_catalog_cache, normalize_catalog
from copilot_sdk.errors import CopilotError
from copilot_sdk.profile import profile

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MODEL = "fixed"


def replay_usage(case):
    fixture = json.loads((FIXTURES / "usage.json").read_text())["cases"][case]
    for row in fixture["calls"]:
        data = dict(row, copilotUsage={"totalNanoAiu": row["totalNanoAiu"]})
        yield {"type": "assistant.usage", "data": data}
    for row in fixture["aggregates"]:
        yield {"type": row["type"], "data": {**row, "commitId": "fake-commit"}}


class FakeRuntime:
    alive = True

    def __init__(self):
        self.calls = []
        self.events = []
        self.delay = 0
        self.pace = 0
        self.limits = None
        self.catalog_tokens = []

    async def list_models(self, token):
        self.catalog_tokens.append(token)
        return {"models": [{"id": MODEL, "supportedReasoningEfforts": ["low"],
                            "capabilities": {"limits": {"max_context_window_tokens": 128_000},
                                             "supports": {"vision": True}}},
                           {"id": "blocked", "policy": {"state": "disabled"}}],
                "auto": {"defaultTier": "balance", "tiers": [
                    {"id": "balance", "fusionTier": "standard", "status": {"enabled": True}},
                    {"id": "high", "fusionTier": "high", "status": {"enabled": False}},
                ]}}

    async def turn(self, token, *, on_event, limits=None, on_progress=None, **kwargs):
        # Like SDKAdapter.advance: progress (turn start, then each event) before delivery.
        self.calls.append(kwargs)
        self.limits = limits
        if on_progress is not None:
            on_progress()
        await asyncio.sleep(self.delay)
        for event in self.events:
            if self.pace:
                await asyncio.sleep(self.pace)
            if on_progress is not None:
                on_progress()
            on_event(event)

    async def save_session(self, session_id):
        return True

    def attached_sessions(self):
        return []

    async def prune(self, **kwargs):
        return []

    async def stop(self, **kwargs):
        self.alive = False


@pytest.fixture
def fake(monkeypatch, tmp_path):
    register_provider(profile)
    invalidate_catalog_cache()
    # Fixture keys with no sign-in stand in for an opted-in headless token.
    monkeypatch.setattr(auth, "headless_allowed", lambda config=None: True)
    adapter = FakeRuntime()
    async def start(*args):
        return adapter
    monkeypatch.setattr(runtime.SDKAdapter, "start", start)
    manager = runtime.RuntimeManager(tmp_path / "runtime")
    monkeypatch.setattr(runtime, "manager", manager)
    yield adapter
    manager.close()
    invalidate_catalog_cache()


def kwargs(model=MODEL):
    return ChatCompletionsTransport().build_kwargs(model, [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Old question"},
        {"role": "assistant", "content": "Old answer"},
        {"role": "user", "content": "New question"},
    ], provider_profile=profile, reasoning_config={"enabled": True, "effort": "low"})


def message(text, **fields):
    return {"type": "assistant.message", "data": {"content": text, **fields}}


def test_pinned_transport_and_provider_cost(fake):
    events = list(replay_usage("high-complex"))
    for row in events:
        if row["type"] == "session.fusion_completed":
            row["data"].update(fusionId="route", outcome="completed")
    fake.events = [{"type": "session.fusion_resolved", "data": {"pattern": "cascade", "fusionId": "route"}},
                   message("draft", fusion={"pattern": "cascade", "conversationScope": "phase"}),
                   *events, events[0], message("answer", messageId="answer", fusion={
                       "commitId": "fake-commit", "fusionId": "route", "conversationScope": "root"}),
                   message("review", fusion={"commitId": "fake-commit", "conversationScope": "review"})]
    response = profile.create_client(api_key="one").chat.completions.create(**kwargs("fusion"))
    normalized = ChatCompletionsTransport().normalize_response(response)
    assert normalized.content == "answer"
    assert normalized.finish_reason == "stop"
    canon_usage = normalize_usage(response.usage)
    charge = estimate_usage_cost("fusion", canon_usage, provider=profile.name)
    assert (charge.status, charge.source, charge.amount_usd) == ("actual", "provider_cost_api", Decimal("0.054901525"))
    assert fake.calls == [dict(model="fusion", fusion_tier="standard", prompt="New question", system="Be concise.",
                               history=[{"role": "user", "content": "Old question"},
                                        {"role": "assistant", "content": "Old answer"}], reasoning_effort=None,
                               attachments=[], media={},
                               credential=SessionCredential("one", "explicit"))]


def test_staged_usage_clamps_multiphase_cache_to_root_context(fake):
    # Three Cascade phases each reading/writing a ~76K prompt sum to 229K cache
    # writes, which must not inflate CanonicalUsage.total_prompt_tokens past the
    # 200K Fusion context window when root_tokens is ~76K.
    fake.events = [
        {"type": "session.fusion_resolved", "data": {"pattern": "cascade", "fusionId": "r1"}},
        {"type": "assistant.fusion_phase_started", "data": {"conversationScope": "root", "model": "m1", "role": "solver"}},
        {"type": "session.usage_info", "data": {"currentTokens": 76476}},
        {"type": "assistant.usage", "data": {
            "accounting": {"sourceSessionId": "s", "usageId": "u1"},
            "inputTokens": 76476, "outputTokens": 50, "cacheReadTokens": 0, "cacheWriteTokens": 76476,
            "aiCreditsStatus": "complete", "copilotUsage": {"totalNanoAiu": 1_000_000_000},
            "fusion": {"conversationScope": "root"},
        }},
        {"type": "assistant.fusion_phase_started", "data": {"conversationScope": "review", "model": "m2", "role": "judge"}},
        {"type": "assistant.usage", "data": {
            "accounting": {"sourceSessionId": "s", "usageId": "u2"},
            "inputTokens": 76476, "outputTokens": 40, "cacheReadTokens": 0, "cacheWriteTokens": 76476,
            "aiCreditsStatus": "complete", "copilotUsage": {"totalNanoAiu": 1_000_000_000},
            "fusion": {"conversationScope": "review"},
        }},
        {"type": "assistant.fusion_phase_completed", "data": {"conversationScope": "review"}},
        {"type": "assistant.fusion_phase_started", "data": {"conversationScope": "root", "model": "m1", "role": "solver"}},
        {"type": "session.usage_info", "data": {"currentTokens": 76476}},
        {"type": "assistant.usage", "data": {
            "accounting": {"sourceSessionId": "s", "usageId": "u3"},
            "inputTokens": 76476, "outputTokens": 41, "cacheReadTokens": 0, "cacheWriteTokens": 76476,
            "aiCreditsStatus": "complete", "copilotUsage": {"totalNanoAiu": 1_000_000_000},
            "fusion": {"conversationScope": "root"},
        }},
        message("answer", messageId="ans", fusion={"commitId": "c1", "fusionId": "r1", "conversationScope": "root"}),
        {"type": "session.fusion_completed", "data": {"fusionId": "r1", "commitId": "c1", "outcome": "completed"}},
    ]
    response = profile.create_client(api_key="one").chat.completions.create(**kwargs("fusion"))
    canon = normalize_usage(response.usage)
    assert canon.prompt_tokens == 76476
    assert (canon.input_tokens, canon.cache_read_tokens, canon.cache_write_tokens) == (0, 0, 76476)
    assert response.usage.copilot_usage["inference_cache_write_tokens"] == 229428
    charge = estimate_usage_cost("fusion", canon, provider=profile.name)
    assert (charge.status, charge.amount_usd) == ("actual", Decimal("0.03"))


def test_async_aux_and_incomplete(fake):
    async def run():
        events = list(replay_usage("standard-simple"))
        events[0]["data"]["aiCreditsStatus"] = "partial"
        fake.events = [*events, message("answer")]
        client, model = _to_async_client(profile.create_client(api_key="one"), MODEL)
        response = await client.chat.completions.create(**kwargs(model))
        result = profile.get_usage_cost(model, response.usage)
        assert result.amount_usd is None and result.status == "unknown"
    asyncio.run(run())
    assert fake.calls[0]["reasoning_effort"] == "low"


FUSION_IDS = ["auto", "fusion", *(f"fusion{sep}{tier}" for sep in ("-", "/")
                                   for tier in ("standard", "high", "max", "future"))]


@pytest.mark.parametrize("model", FUSION_IDS)
def test_fusion_ignores_global_effort_even_if_advertised(fake, monkeypatch, caplog, model):
    async def list_models(token):
        return {
            "models": [{"id": "auto", "supportedReasoningEfforts": ["low"]}],
            "auto": {"defaultTier": "standard", "tiers": [
                {"id": tier, "fusionTier": tier, "status": {"enabled": True},
                 "supportedReasoningEfforts": ["low"]}
                for tier in ("standard", "high", "max", "future")
            ]},
        }

    monkeypatch.setattr(fake, "list_models", list_models)
    fake.events = ([] if model == "auto" else [
        {"type": "session.fusion_resolved", "data": {"pattern": "single", "fusionId": "route"}},
    ]) + [message("answer")]
    with caplog.at_level("DEBUG", logger="copilot_sdk.facade"):
        response = profile.create_client(api_key="one").chat.completions.create(**kwargs(model))
    assert response.model == model.replace("fusion/", "fusion-", 1)
    assert fake.calls[0]["reasoning_effort"] is None
    assert "ignores reasoning_effort for Fusion" in caplog.text


def test_setup_offers_cached_fixed_efforts_but_no_fusion_control(fake, monkeypatch):
    from agent.models_dev import get_model_capabilities
    from copilot_sdk import auth
    from hermes_cli.main_provider_setup import _main_model_reasoning_efforts

    fake.events = [message("answer")]
    profile.create_client(api_key="one").chat.completions.create(**kwargs())
    monkeypatch.setattr(auth, "catalog_key", lambda: "one")
    assert _main_model_reasoning_efforts(MODEL, profile.name) == ["low"]

    def unexpected_catalog_lookup():
        pytest.fail("Fusion must not consult the credential-scoped catalog for effort levels")

    monkeypatch.setattr(auth, "catalog_key", unexpected_catalog_lookup)
    assert profile.setup_reasoning_efforts is not None
    for model in FUSION_IDS:
        assert profile.setup_reasoning_efforts(model) == ()
        assert _main_model_reasoning_efforts(model, profile.name) is None
        meta = get_model_capabilities(profile.name, model)
        assert meta is not None and meta.supports_reasoning is False


@pytest.mark.parametrize("model", ["blocked", "fusion-high", "fusion/high", "unknown"])
def test_no_retry_or_fallback_for_model_policy(fake, model, monkeypatch):
    with pytest.raises(CopilotError) as error:
        profile.create_client(api_key="one").chat.completions.create(**kwargs(model))
    if model == "unknown":
        assert "'unknown' is not in the Copilot model catalog" in str(error.value)
    elif model == "blocked":
        assert "Disabled by Copilot account policy" in str(error.value)
    # Exercise the pinned classifier with the plugin hook (no account needed).
    verdict = classify_api_error(error.value, provider=profile.name, model=model)
    assert (verdict.retryable, verdict.should_fallback, verdict.should_rotate_credential) == (False, False, False)
    assert not fake.calls
    from agent import turn_api_error
    from agent import conversation_loop
    from agent import fallback_cooldown

    agent = Mock()
    agent._has_pending_fallback.return_value = True
    monkeypatch.setattr(conversation_loop, "_credential_refresh_profile", lambda _: None)
    monkeypatch.setattr(fallback_cooldown, "_mark_entitlement_rejected_model", lambda *args: None)
    monkeypatch.setattr(turn_api_error, "settle_delivered_partial", lambda *args: "")
    monkeypatch.setattr(turn_api_error, "nonretryable_client_error_result", lambda *args, **kw: {"failed": True})
    terminal = turn_api_error.settle_unrecovered_error(
        agent, api_error=error.value, classified=verdict, _retry=Mock(), status_code=403,
        error_msg=str(error.value), is_context_length_error=False, is_rate_limited=False,
        _is_zai_coding_overload=False, _provider=profile.name, _base=profile.base_url, _model=model,
        messages=[], api_messages=[], api_kwargs={}, active_system_prompt="", conversation_history=[],
        approx_tokens=0, retry_count=0, max_retries=3, compression_attempts=0, api_call_count=1,
    )
    assert terminal.action == "return"
    agent._try_activate_fallback.assert_not_called()


@pytest.mark.parametrize("option", [{"response_format": {}}, {"n": 2}, {"tool_choice": "required"}])
def test_invalid_before_runtime(monkeypatch, option):
    submit = Mock(side_effect=AssertionError("runtime must not start"))
    monkeypatch.setattr(runtime.manager, "submit", submit)
    with pytest.raises(CopilotError) as error:
        profile.create_client().chat.completions.create(**kwargs(), **option)
    assert error.value.status_code == 400
    submit.assert_not_called()


def test_timeout_and_typed_overflow(fake):
    client = profile.create_client(api_key="one")
    fake.events = [{"type": "session.error", "data": {"errorType": "query", "message": "Exceeded prompt budget"}}]
    with pytest.raises(CopilotError) as error:
        client.chat.completions.create(**kwargs())
    assert error.value.code == "context_length_exceeded"
    assert classify_api_error(error.value, provider=profile.name, model=MODEL).should_compress
    fake.delay = 10
    with pytest.raises(CopilotError) as error:
        client.chat.completions.create(**kwargs(), timeout=0.03)
    assert error.value.status_code == 504


@pytest.mark.parametrize("kept", [True, False])
@pytest.mark.parametrize("refusal", ["catalog", "overflow"])
def test_a_refusal_that_keeps_a_held_pause_is_session_held(fake, monkeypatch, refusal, kept):
    """A catalog denial or context overflow closes the session's pause first.
    If the pause is kept (its session held, or its deletion unconfirmed), the
    request fails with the retryable session_held, not the refusal."""
    from copilot_sdk import facade

    rejected = []

    class Registry:
        async def reject(self, key, fingerprint, history):
            rejected.append(key[1])
            return kept

    monkeypatch.setattr(facade, "for_adapter", lambda adapter: Registry())
    options = kwargs("unknown" if refusal == "catalog" else MODEL)
    if refusal == "overflow":
        options["messages"][-1] = {"role": "user", "content": "x " * 600_000}
    options["extra_body"] = {**(options.get("extra_body") or {}), "_copilot_sdk": {"session_id": "session-1"}}
    with pytest.raises(CopilotError) as error:
        profile.create_client(api_key="one").chat.completions.create(**options)
    assert rejected == ["session-1"] and not fake.calls
    if kept:
        assert (error.value.status_code, error.value.code, error.value.terminal) == (503, "copilot_session_held", False)
        assert "retry" in str(error.value) and "/new" in str(error.value)
    else:
        assert error.value.code == ("copilot_account_policy" if refusal == "catalog" else "context_length_exceeded")


def test_catalog_is_per_credential_and_retains_metadata(fake):
    fake.events = [message("ok")]
    for token in ("one", "one", "two"):
        profile.create_client(api_key=token).chat.completions.create(**kwargs())
    assert fake.catalog_tokens == ["one", "two"]
    assert profile.live_context_length(MODEL, api_key="one") == 128_000
    catalog = normalize_catalog(asyncio.run(fake.list_models("sample")))
    assert catalog.selectable_ids() == [MODEL, "fusion", "fusion-standard"]
    assert catalog.entries[MODEL].supports_vision


def test_interactive_model_setup_signs_in_then_filters_policy(fake, monkeypatch):
    from copilot_sdk import auth
    from hermes_cli import auth_model_picker, model_setup

    login = Mock()
    monkeypatch.setattr(auth, "interactive", lambda: True)
    monkeypatch.setattr(auth, "rows", lambda: [])
    monkeypatch.setattr(auth, "login_cli", login)

    def key():
        login.assert_called_once_with()
        return "new-catalog-token"

    monkeypatch.setattr(auth, "catalog_key", key)
    picker = Mock(return_value="blocked")  # manual entries can bypass disabled rendering
    persist = Mock()
    monkeypatch.setattr(auth_model_picker, "_prompt_model_selection", picker)
    monkeypatch.setattr(model_setup, "persist_model_selection", persist)
    setup = profile.model_setup_flow
    assert setup is not None and setup({}, "", None) is None
    assert picker.call_args.args == (["fusion", MODEL],)
    assert "blocked" in picker.call_args.kwargs["unavailable_models"]
    assert fake.catalog_tokens == ["new-catalog-token"]
    persist.assert_not_called()


# Redacted shape of Hermes's typed compression-summary request: real roles for
# the compacted turns between the summarizer system prompt and the pointer.
SUMMARY_REQUEST = [
    {"role": "system", "content": "Create a structured checkpoint summary."},
    {"role": "user", "content": "[conversation start]"},
    {"role": "assistant", "content": "Checking.", "tool_calls": [
        {"id": "call_a", "type": "function", "function": {"name": "terminal", "arguments": "{\"command\": \"true\"}"}},
        {"id": "call_b", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"x\"}"}}]},
    {"role": "tool", "tool_call_id": "call_a", "content": "{\"output\": \"\", \"exit_code\": 0}"},
    {"role": "tool", "tool_call_id": "call_b", "content": "[no result]"},
    {"role": "assistant", "content": "[conversation end]"},
    {"role": "user", "content": "[The turns to summarize are the messages above this one, in their original roles.]"},
]


def test_sessionless_aux_accepts_historical_tool_rounds(fake):
    from copilot_sdk.sdk_compat import _history_events

    fake.events = [message("summary")]
    response = profile.create_client(api_key="one").chat.completions.create(model=MODEL, messages=SUMMARY_REQUEST)
    assert response.choices[0].message.content == "summary"
    call = fake.calls[-1]
    assert call["prompt"].startswith("[The turns to summarize")
    assert [m["role"] for m in call["history"]] == ["user", "assistant", "tool", "tool", "assistant"]
    assert "tools" not in call  # the ephemeral aux turn exposes no tools
    kinds = [e["type"] for e in _history_events(call["history"])]
    assert kinds.count("tool.execution_start") == kinds.count("tool.execution_complete") == 2


@pytest.mark.parametrize("change", ["tools", "tool_tail"])
def test_sessionless_new_tool_round_still_needs_a_session(fake, change):
    options = dict(model=MODEL, messages=SUMMARY_REQUEST)
    if change == "tools":
        options["tools"] = [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}]
    else:
        options["messages"] = SUMMARY_REQUEST[:5]
    with pytest.raises(CopilotError):
        profile.create_client(api_key="one").chat.completions.create(**options)
    assert not fake.calls


def test_metadata_context_length_falls_back_for_fusion_without_catalog(monkeypatch):
    import sys

    from copilot_sdk import profile as profile_module

    def no_load(*args, **kwargs):
        raise AssertionError("metadata-only lookup must not load the catalog")

    monkeypatch.setattr(profile_module, "_load_catalog", no_load)
    before = {name for name in sys.modules if name == "copilot" or name.startswith("copilot.")}
    profile = profile_module.profile
    for model in ("fusion", "fusion-high", "fusion-max"):
        assert profile.live_context_length(model) == 200_000
        assert profile.live_context_length(model, base_url="copilot-sdk://runtime") == 200_000
    assert profile.live_context_length("some-unknown-model") is None
    assert profile.live_context_length("auto") is None
    assert profile.live_context_length("fusion-max", base_url="https://elsewhere") is None
    after = {name for name in sys.modules if name == "copilot" or name.startswith("copilot.")}
    assert after == before
