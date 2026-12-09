"""Legacy Fusion routes on the v0.23.2 dev harness (no gateway or SDK process)."""
import json
from contextlib import closing
from dataclasses import asdict
from uuid import uuid4

import pytest

LEGACY = "fusion/high"
CANONICAL = "fusion-high"
PROVIDER = "copilot-sdk"
REPLY = "FUSION-ENTRYPOINT-OK"


class FixtureSDK:
    alive = True

    def __init__(self):
        self.opened = []
        self.prompts = []

    async def list_models(self, token):
        return {
            "models": [{"id": "fixed"}],
            "auto": {"defaultTier": "balance", "tiers": [
                {"id": "balance", "fusionTier": "standard", "status": {"enabled": True}},
                {"id": "review", "fusionTier": "high", "status": {"enabled": True}},
            ]},
        }

    async def open_session(self, token, *, model, fusion_tier, history, **kwargs):
        self.opened.append((model, fusion_tier, history))
        return "fixture-handle"

    async def advance(self, handle, *, on_event, prompt, **kwargs):
        assert handle == "fixture-handle"
        self.prompts.append(prompt)
        on_event({"type": "session.fusion_resolved", "data": {"pattern": "single", "phasePlan": []}})
        on_event({"type": "assistant.message", "data": {"content": REPLY}})
        return True

    async def drop_session(self, handle, *, abort):
        pass

    async def stop(self, **kwargs):
        if (registry := getattr(self, "registry", None)) is not None:
            await registry.close()
        self.alive = False


@pytest.fixture
def sdk(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    from providers import register_provider
    from hermes_cli.auth_plugin_providers import sync_plugin_provider_registry
    from copilot_sdk import auth, runtime
    from copilot_sdk.catalog import invalidate_catalog_cache
    from copilot_sdk.profile import profile

    monkeypatch.setenv(auth.HEADLESS_ENV, f"fixture-{uuid4().hex}")  # write_config opts in
    register_provider(profile)
    sync_plugin_provider_registry()
    adapter = FixtureSDK()

    async def start(*args):
        return adapter

    manager = runtime.RuntimeManager(tmp_path / "sdk-runtime")
    monkeypatch.setattr(runtime.SDKAdapter, "start", start)
    monkeypatch.setattr(runtime, "manager", manager)
    try:
        yield adapter
    finally:
        manager.close()
        invalidate_catalog_cache()


def write_config(home, default):
    (home / "config.yaml").write_text(
        f"model: {{provider: {PROVIDER}, default: {default}}}\n"
        "fallback_providers: []\nfallback_model: null\n"
        "agent: {api_max_retries: 1, auto_recovery_cycles: 0, environment_probe: false}\n"
        "compression: {enabled: false}\n"
        "memory: {memory_enabled: false, user_profile_enabled: false}\n"
        "auxiliary: {title_generation: {enabled: false}}\n"
        "copilot_sdk: {allow_headless_token: true}\n",
        encoding="utf-8",
    )


def assert_turn(sdk, model, *, provider, api_key, base_url, api_mode, db=None,
                session_id=None, history=None):
    from run_agent import AIAgent

    assert (provider, base_url, api_mode) == (PROVIDER, "copilot-sdk://runtime", "chat_completions")
    with closing(AIAgent(
        provider=provider, requested_provider=provider, model=model, api_key=api_key,
        base_url=base_url, api_mode=api_mode, platform="cli", session_db=db,
        session_id=session_id, enabled_toolsets=[], fallback_model=[], max_iterations=1,
        run_budget_seconds=15, skip_context_files=True, skip_memory=True,
        skip_background_review=True, quiet_mode=True,
    )) as agent:
        # Assert before the SDK facade: its independent alias support could otherwise hide
        # a regression in the pinned core's provider-profile normalization hook.
        assert (agent.model, agent.provider) == (CANONICAL, PROVIDER)
        assert not agent.tools and not agent._fallback_chain
        result = agent.run_conversation("Entry path probe", conversation_history=history)
        assert result.get("completed") and not result.get("failed"), result
        assert result["final_response"] == REPLY
        if session_id is not None:
            assert agent.session_id == session_id

    opened, = sdk.opened
    assert opened[:2] == ("fusion", "high")
    assert sdk.prompts == ["Entry path probe"]
    return opened[2]


def test_slash_model_with_explicit_provider(sdk, tmp_path):
    from hermes_cli.model_switch import parse_model_switch_args, switch_model

    write_config(tmp_path, "fixed")
    request = parse_model_switch_args(f"{LEGACY} --provider {PROVIDER}")
    result = switch_model(request.model_input, "openrouter", "other-model",
                          explicit_provider=request.explicit_provider)
    assert result.success, result.error_message
    assert (result.new_model, result.target_provider) == (CANONICAL, PROVIDER)
    assert_turn(sdk, result.new_model, provider=result.target_provider, api_key=result.api_key,
                base_url=result.base_url, api_mode=result.api_mode)


@pytest.mark.parametrize("flags,default", [
    pytest.param(["-m", LEGACY], "fixed", id="cli-m"),
    pytest.param([], LEGACY, id="config-default"),
])
def test_startup_model(sdk, tmp_path, flags, default):
    from hermes_cli._parser import build_top_level_parser
    from hermes_cli.config import load_config, split_model_config_default
    from hermes_cli.model_switch import resolve_startup_model_route
    from hermes_cli.runtime_provider import resolve_runtime_provider

    write_config(tmp_path, default)
    # The pinned chat command dispatches through a gateway. Exercise its actual
    # argument parser and startup/runtime resolvers, then run the core agent locally.
    parser, _, _ = build_top_level_parser()
    args = parser.parse_args(["chat", *flags])
    config = load_config()
    configured_model, _ = split_model_config_default(config["model"]["default"])
    model = args.model or configured_model
    provider = config["model"]["provider"]
    pick = resolve_startup_model_route(model, current_provider=provider, alias_config=config)
    if pick is not None:
        model, provider = pick.model, pick.provider
    assert model == LEGACY
    route = resolve_runtime_provider(requested=provider, target_model=model)
    assert_turn(sdk, model, **{key: route[key] for key in ("provider", "api_key", "base_url", "api_mode")})


def test_resume_old_session(sdk, tmp_path):
    from gateway.session_policy import build_policy, restore_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli.config import load_config
    from hermes_state import SessionDB
    from hermes_state_local import POLICY_PREFIX, local_receipt

    write_config(tmp_path, "fixed")  # Must recover the frozen pick, not today's default.
    sid = "19990101_000000_abcdef"
    path = tmp_path / "state.db"
    policy = build_policy({"cwd": str(tmp_path), "model": LEGACY, "toolsets": []},
                          load_config(), private_secrets={}, profile_terminal=False)
    previous = [("user", "Before the rename"), ("assistant", "Old fixture reply")]
    with closing(SessionDB(path)) as db:
        db.create_session(sid, "cli", model=LEGACY)
        db._write_sql("INSERT INTO state_meta (key, value) VALUES (?, ?)",
                      (POLICY_PREFIX + sid, json.dumps({"policy": asdict(policy)})))
        for role, content in previous:
            db.append_message(sid, role, content)
        db.end_session(sid, "cli_exit")

    with closing(SessionDB(path)) as db:
        restored = restore_policy(local_receipt(db, sid)["policy"])
        config, model = restored.effective()
        assert model == LEGACY  # Immutable launch metadata need not be rewritten.
        route, _ = route_runtime(restored, config, model, None, fallback=False)
        db.reopen_session(sid)
        history = db.get_messages_as_conversation(sid, repair_alternation=True)
        replay = assert_turn(sdk, model, db=db, session_id=sid, history=history,
                             **{key: route[key] for key in ("provider", "api_key", "base_url", "api_mode")})
        assert [(row["role"], row["content"]) for row in replay if row["role"] != "system"] == previous
        assert db.get_messages_as_conversation(sid)[-1]["content"] == REPLY
