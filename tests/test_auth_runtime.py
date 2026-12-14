import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from agent.agent_runtime_helpers import recover_with_credential_pool
from agent.credential_pool import load_pool
from agent.error_classifier import classify_api_error
from hermes_cli.auth import clear_provider_auth
from hermes_cli.auth_plugin_providers import sync_plugin_provider_registry
from hermes_cli.runtime_provider import resolve_runtime_provider
from providers import register_provider

from copilot_sdk import auth, device
from copilot_sdk.errors import CopilotError, map_error
from copilot_sdk.facade import LazyFacade
from copilot_sdk.profile import profile
from copilot_sdk.stream import Stream


@pytest.fixture
def registered_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv(auth.CLIENT_ENV, "test-client-id")
    register_provider(profile)
    sync_plugin_provider_registry()
    return tmp_path


@pytest.fixture
def home(registered_home):
    plugin = registered_home / "plugins" / auth.NAME
    plugin.mkdir(parents=True)
    repo = Path(__file__).resolve().parents[1]
    for name in ("plugin.yaml", "__init__.py", "copilot_sdk"):
        (plugin / name).symlink_to(repo / "plugin" / name)
    sync_plugin_provider_registry()
    return registered_home


def seed(user, token, remaining: int | None = 7200, login="octocat"):
    now = int(time.time())
    auth.save_device_login(dict(user_id=user, login=login, client_id="test-client-id",
                                access_token=token, refresh_token=f"refresh-{user}" if remaining is not None else None,
                                expires_at=now + remaining if remaining is not None else None,
                                refresh_expires_at=now + 50000 if remaining is not None else None))


DEV_ENV = "COPILOT_SDK_DEV_TOKEN"  # removed dev input; production must ignore it


def headless(home, allowed: bool, extra=""):
    (home / "config.yaml").write_text(
        f"copilot_sdk:\n  allow_headless_token: {'true' if allowed else 'false'}\n{extra}")


def test_pinned_runtime_prefers_pool_and_does_not_seed_fallback(home, monkeypatch):
    (home / "config.yaml").write_text(
        "copilot_sdk:\n  allow_headless_token: true\n"
        "model:\n  provider: copilot-sdk\n  base_url: copilot-sdk://runtime\n  default: fixed\n"
    )
    monkeypatch.setenv(auth.HEADLESS_ENV, "headless-example")
    assert resolve_runtime_provider(requested=auth.NAME)["api_key"] == "headless-example"
    assert not auth.rows()
    seed(42, "ghu_one")
    selected = resolve_runtime_provider(requested=auth.NAME)
    assert selected["provider"] == auth.NAME
    assert selected["api_key"] == "ghu_one"
    assert selected["credential_pool"].provider == auth.NAME
    assert [row.id for row in auth.rows()] == ["github-42"]


def test_headless_requires_opt_in_and_dev_token_is_ignored(home, monkeypatch):
    monkeypatch.setenv(auth.HEADLESS_ENV, "ignored")
    monkeypatch.setenv(DEV_ENV, "dev-ignored")
    monkeypatch.setenv("GH_TOKEN", "also-ignored")
    monkeypatch.setenv("GITHUB_TOKEN", "also-ignored")
    with pytest.raises(Exception, match="allow_headless_token is not true"):
        resolve_runtime_provider(requested=auth.NAME)
    assert auth.account_status() == {"logged_in": False, "error": auth.HEADLESS_OFF}
    monkeypatch.delenv(auth.HEADLESS_ENV)
    headless(home, True)
    # Opted in, but the only other variable set is the removed dev input.
    with pytest.raises(Exception, match="hermes auth add copilot-sdk"):
        resolve_runtime_provider(requested=auth.NAME)
    assert auth.catalog_key() == "" and auth.quota_credential(None) == (None, None)
    monkeypatch.delenv(auth.CLIENT_ENV)
    monkeypatch.setattr(auth, "DEFAULT_CLIENT_ID", auth.PLACEHOLDER_CLIENT_ID)
    with pytest.raises(Exception, match="not configured"):
        resolve_runtime_provider(requested=auth.NAME)
    monkeypatch.setenv(auth.HEADLESS_ENV, "headless-example")
    assert resolve_runtime_provider(requested=auth.NAME)["api_key"] == "headless-example"
    assert not auth.rows()


def test_shipped_plugin_has_no_dev_token_path():
    plugin = Path(__file__).resolve().parents[1] / "plugin"
    sources = {path: path.read_text(encoding="utf-8") for path in plugin.rglob("*") if path.suffix in {".py", ".yaml"}}
    assert sources and not [path for path, text in sources.items() if DEV_ENV in text or "dev_token" in text]


@pytest.mark.parametrize("prefix", ["ghu", "gho"])
def test_minimum_ttl_rotates_exact_row_and_adopts_peer(home, monkeypatch, prefix):
    token, rotated_token = f"{prefix}_one", f"{prefix}_rotated"
    seed(42, token, remaining=3800)
    seed(24, "ghu_two")
    original = auth.CredentialBinding(token)
    peer = auth.CredentialBinding(token)
    other = auth.CredentialBinding("ghu_two")
    prior_fingerprint = auth.SessionCredential(token, "github-42").fingerprint
    now = int(time.time())
    post = Mock(return_value=dict(access_token=rotated_token, refresh_token="refresh-rotated",
                                  expires_at=now + 7200, refresh_expires_at=now + 100000))
    monkeypatch.setattr(device, "refresh", post)
    assert original.resolve() == peer.resolve()
    rotated = original.resolve()
    assert rotated.account == "github-42" and rotated.token == rotated_token
    assert rotated.fingerprint != prior_fingerprint
    assert rotated.fingerprint != other.resolve().fingerprint
    post.assert_called_once_with("test-client-id", "refresh-42")
    saved = next(row for row in auth.rows() if row.id == "github-42")
    assert saved.refresh_token == "refresh-rotated"
    assert saved.extra["refresh_expires_at"] == now + 100000
    clear_provider_auth(auth.NAME)
    seed(42, "ghu_relogin")
    with pytest.raises(CopilotError, match="no longer usable"):
        original.resolve()


@pytest.mark.parametrize("stream", [False, True])
def test_oauth_401_requires_relogin_without_refresh_or_fallback(home, monkeypatch, stream):
    from copilot_sdk.runtime import manager
    token = "gho_nonexpiring"
    seed(42, token, remaining=None)
    headless(home, True)
    monkeypatch.setenv(auth.HEADLESS_ENV, "fallback-token")
    refresh = Mock(side_effect=AssertionError("non-expiring grant must not refresh"))
    monkeypatch.setattr(device, "refresh", refresh)
    route = resolve_runtime_provider(requested=auth.NAME)
    assert route["api_key"] == token
    credential, user_id = auth.quota_credential(token)
    assert credential is not None
    assert (credential.account, credential.token, credential.remaining_seconds(), user_id) == ("github-42", token, None, 42)

    future = Future()
    future.set_exception(map_error(event={"statusCode": 401}))
    submit = Mock(return_value=future)
    monkeypatch.setattr(manager, "submit", submit)
    client = LazyFacade(api_key=token, asynchronous=False)
    def call():
        result = client.chat.completions.create(model="fixed", messages=[{"role": "user", "content": "hi"}], stream=stream)
        if stream:
            assert isinstance(result, Stream)
            next(result)

    with pytest.raises(CopilotError, match="hermes auth add copilot-sdk") as caught:
        call()
    assert caught.value.status_code == 401 and caught.value.terminal
    assert auth.rows()[0].last_status == "dead"
    assert not auth.account_status()["logged_in"]
    assert auth.quota_credential(token) == (None, None)
    with pytest.raises(CopilotError, match="hermes auth add copilot-sdk"):
        call()
    submit.assert_called_once()
    refresh.assert_not_called()

    # Even a same-token re-login is a new grant and cannot revive an old facade.
    seed(42, token, remaining=None)
    assert auth.account_status()["logged_in"]
    assert auth.CredentialBinding(token).resolve().account == "github-42"
    with pytest.raises(CopilotError, match="no longer usable"):
        call()
    clear_provider_auth(auth.NAME)
    with pytest.raises(CopilotError, match="no longer present"):
        auth.CredentialBinding(token).resolve()


def test_catalog_401_retires_only_the_rejected_grant(home, monkeypatch):
    from copilot_sdk.runtime import manager
    token = "gho_nonexpiring"
    seed(42, token, remaining=None)
    seed(24, "ghu_other")
    original = auth.CredentialBinding(token)
    credential = original.resolve()
    missing_account = map_error(event={"errorType": "authentication", "errorCode": "no_account"})
    assert original.rejected(credential, missing_account) is missing_account
    assert original.resolve() == credential
    failure = map_error(event={"statusCode": 401})
    future = Future()
    future.set_exception(failure)
    submit = Mock(return_value=future)
    monkeypatch.setattr(manager, "submit", submit)
    assert profile.fetch_models(api_key=token) is None
    assert {row.id: row.last_status for row in auth.rows() if row.last_status == "dead"} == {"github-42": "dead"}
    assert profile.fetch_models(api_key=token) is None
    submit.assert_called_once()

    # A late rejection from the retired binding does not poison a new sign-in.
    seed(42, token, remaining=None)
    original.rejected(credential, failure)
    fresh = auth.CredentialBinding(token).resolve()
    assert (fresh.token, fresh.account) == (credential.token, credential.account)
    assert fresh.grant != credential.grant  # same row and token, but another sign-in


@pytest.mark.parametrize("kind,status", [("quota", 402), ("policy", 403), ("rate_limit", 429)])
def test_pinned_recovery_never_rotates(home, monkeypatch, kind, status):
    seed(42, "ghu_one")
    seed(24, "ghu_two")
    pool = load_pool(auth.NAME)
    rotate = Mock(side_effect=AssertionError("must not rotate Copilot accounts"))
    monkeypatch.setattr(pool, "mark_exhausted_and_rotate", rotate)
    error = map_error(event={"errorType": kind, "message": str(status)})
    verdict = classify_api_error(error, provider=auth.NAME, model="fixed")
    assert not verdict.should_rotate_credential and not verdict.retryable
    agent = SimpleNamespace(_credential_pool=pool, provider=auth.NAME, base_url=auth.BASE_URL,
                            model="fixed", api_key="ghu_one")
    assert recover_with_credential_pool(agent, status_code=status, has_retried_429=True,
                                       classified_reason=verdict.reason) == (False, True)
    rotate.assert_not_called()


@pytest.mark.parametrize("mode", ["native", "non_expiring", "refreshable", "fallback", "signed_out",
                                  "dead", "wrong_app", "expired", "headless_off", "dev_env"])
def test_core_credential_visibility(registered_home, monkeypatch, mode):
    from hermes_cli.auth import get_auth_status, write_credential_pool
    from hermes_cli.models_detect import provider_has_credentials
    from copilot_sdk.runtime import manager

    token = "gho_fixture" if mode == "non_expiring" else "ghu_fixture"
    if mode not in {"signed_out", "fallback", "headless_off", "dev_env"}:
        remaining = {"non_expiring": None, "refreshable": -30, "expired": -30}.get(mode, 7200)
        seed(42, token, remaining=remaining)
    if mode in {"fallback", "dead", "wrong_app", "expired", "headless_off"}:
        headless(registered_home, mode != "headless_off")
        monkeypatch.setenv(auth.HEADLESS_ENV, "explicit-fixture")
    if mode == "dev_env":
        headless(registered_home, True)
        monkeypatch.setenv(DEV_ENV, "explicit-fixture")
    if mode == "dead":
        row, = auth.rows()
        write_credential_pool(auth.NAME, [{**row.to_dict(), "last_status": "dead"}])
    if mode == "wrong_app":
        monkeypatch.setenv(auth.CLIENT_ENV, "other-client-id")
    if mode == "expired":
        row, = auth.rows()
        row.extra["refresh_expires_at"] = 0
        write_credential_pool(auth.NAME, [row.to_dict()])
    refresh = Mock(side_effect=AssertionError("status must not refresh a grant"))
    submit = Mock(side_effect=AssertionError("status must not start the SDK"))
    monkeypatch.setattr(device, "refresh", refresh)
    monkeypatch.setattr(manager, "submit", submit)
    store = registered_home / "auth.json"
    before = store.read_bytes() if auth.rows() else None

    visible = mode in {"native", "non_expiring", "refreshable", "fallback"}
    assert provider_has_credentials(auth.NAME) is visible
    if visible:
        status = get_auth_status(auth.NAME)
        assert status["logged_in"] is True
        assert status["key_source"] == (auth.HEADLESS_ENV if mode == "fallback" else "credential_pool:copilot-sdk")
        assert token not in repr(status) and "explicit-fixture" not in repr(status)
    else:
        assert profile.picker_catalog is not None
        assert profile.picker_catalog(True) == []
    if before is not None:
        assert store.read_bytes() == before
    else:
        assert not auth.rows()
    refresh.assert_not_called()
    submit.assert_not_called()


@pytest.mark.parametrize("mode", ["native", "fallback"])
def test_desktop_inventory_and_model_switch(registered_home, monkeypatch, mode):
    import asyncio
    import json

    from agent.model_metadata import get_model_context_length
    from hermes_cli.inventory import build_model_options_payload, load_picker_context
    from hermes_cli.model_switch import parse_model_switch_args, switch_model
    from hermes_cli.model_switch_providers import list_authenticated_providers
    from copilot_sdk.catalog import invalidate_catalog_cache
    from copilot_sdk.runtime import manager

    (registered_home / "config.yaml").write_text("model:\n  provider: openrouter\n  default: other-model\n"
                                                 "copilot_sdk:\n  allow_headless_token: true\n")
    token = "ghu_picker-fixture"
    if mode == "native":
        seed(42, token)
    else:
        monkeypatch.setenv(auth.HEADLESS_ENV, token)
    raw = json.loads((Path(__file__).resolve().parent / "fixtures/catalog.json").read_text())["wire_models_list"]
    fixed, = [m for m in raw["models"] if m["id"] == "gpt-5.6-luna"]
    raw["models"] += [{"id": "blocked", "policy": {"state": "disabled"}},
                      {"id": "hidden", "pickerVisible": False}]
    async def list_models(key):
        assert key == token
        return raw

    adapter = SimpleNamespace(list_models=list_models)

    def submit(operation):
        future = Future()
        future.set_result(asyncio.run(operation(adapter)))
        return future

    monkeypatch.setattr(manager, "submit", submit)
    invalidate_catalog_cache()
    counts = [row.request_count for row in auth.rows()]
    payload = build_model_options_payload(load_picker_context(), explicit_only=True, refresh=True)
    # Discovery is not a request: a counted pool pick rewrites auth.json, which
    # v1.0.x's catalog-cache fingerprint covers, emptying the cached row below.
    assert [row.request_count for row in auth.rows()] == counts
    assert token not in json.dumps(payload)
    row = next(row for row in payload["providers"] if row["slug"] == auth.NAME)
    expected = {"fusion", "fusion-high", "fusion-max", fixed["id"]}
    assert expected <= set(row["models"])
    assert row["models"][:3] == ["fusion", "fusion-high", "fusion-max"]
    assert not {"blocked", "hidden", "auto", "fusion-standard"} & set(row["models"])
    cached = next(row for row in list_authenticated_providers(for_picker=True, non_blocking_catalogs=True)
                  if row["slug"] == auth.NAME)
    assert set(cached["models"]) == set(row["models"])
    assert expected <= set(profile.fetch_models() or ())
    assert {"auto", "fusion-standard"} <= set(profile.fetch_models() or ())
    for model in ("auto", "fusion", "fusion-standard", "fusion-high", "fusion-max", fixed["id"]):
        request = parse_model_switch_args(f"{model} --provider {auth.NAME}")
        result = switch_model(request.model_input, "openrouter", "other-model",
                              explicit_provider=request.explicit_provider)
        assert result.success, result.error_message
        assert (result.new_model, result.target_provider) == (model, auth.NAME)
    limits = dict.fromkeys(("fusion", "fusion-high", "fusion-max"), 200_000)
    limits[fixed["id"]] = fixed["capabilities"]["limits"]["max_context_window_tokens"]
    for model, limit in limits.items():
        invalidate_catalog_cache()  # new process / picker not yet opened
        assert get_model_context_length(model, api_key=token, base_url=auth.BASE_URL, provider=auth.NAME) == limit
        assert profile.live_context_length(model, api_key=token, base_url=auth.BASE_URL) == limit
        if model.startswith("fusion-"):
            legacy = model.replace("fusion-", "fusion/", 1)
            assert profile.live_context_length(legacy, api_key=token, base_url=auth.BASE_URL) == limit


def test_ink_owner_model_options_warms_mismatched_disk_catalog(registered_home, monkeypatch):
    import asyncio
    from threading import Event

    from gateway.session_config import model_options
    from hermes_cli import models
    from copilot_sdk.runtime import manager

    (registered_home / "config.yaml").write_text(
        "model: {provider: openrouter, default: other-model}\n"
        "copilot_sdk: {oauth_client_id: test-client-id}\n"
    )
    token = "ghu_ink-fixture"
    seed(42, token)
    # Another process exported an env var that this signed-in SDK account does
    # not use. The pin hashes it anyway, even though the native grant is unchanged.
    with monkeypatch.context() as process:
        process.setenv(auth.HEADLESS_ENV, "ignored-fixture")
        old_fp = models._credential_fingerprint(auth.NAME)
        models._store_cache_entry(auth.NAME, models._cache_entry(old_fp, ["old-model"]))

    started, release, written = Event(), Event(), Event()
    store = models._store_cache_entry

    def observe_write(slug, entry):
        store(slug, entry)
        if slug == auth.NAME:
            written.set()

    async def list_models(key):
        assert key == token
        started.set()
        assert release.wait(5)
        return {"models": [{"id": "z-fixed"}, {"id": "auto"}, {"id": "a-fixed"}],
                "auto": {"defaultTier": "balance", "tiers": [
                    {"id": tier, "fusionTier": native, "status": {"enabled": True}}
                    for tier, native in (("max", "max"), ("high", "high"), ("balance", "standard"))
                ]}}

    def submit(operation):
        future = Future()
        future.set_result(asyncio.run(operation(SimpleNamespace(list_models=list_models))))
        return future

    monkeypatch.setattr(models, "_store_cache_entry", observe_write)
    monkeypatch.setattr(manager, "submit", submit)
    actor = SimpleNamespace(profile_id=str(registered_home), capabilities={"session:read"})
    connection = SimpleNamespace(actor=actor, authority=actor)
    ref = SimpleNamespace(session_id="")

    def ink_row():
        payload = asyncio.run(model_options(connection, ref, {"include_unconfigured": True}))
        return next(row for row in payload["providers"] if row["slug"] == auth.NAME)

    try:
        cold = ink_row()
        assert cold["models"] == [] and cold["authenticated"] is False
        assert started.wait(5)
    finally:
        release.set()
    assert written.wait(5)
    warm = ink_row()
    assert warm["authenticated"] is True
    assert warm["models"] == ["fusion", "fusion-high", "fusion-max", "z-fixed", "a-fixed"]


@pytest.mark.parametrize("allowed", [False, True])
def test_env_token_never_beats_native_row(home, monkeypatch, allowed):
    """Kanban/managed workers: core's .env credential refresh swaps the agent's
    key to the registry env var (a gho_ token for the old `copilot` provider).
    The profile's native row must still win instead of a 401 mismatch."""
    headless(home, allowed)
    env_token = "gho_env-for-classic-copilot"
    monkeypatch.setenv(auth.HEADLESS_ENV, env_token)
    seed(42, "ghu_native")
    credential = auth.CredentialBinding(env_token).resolve()
    assert (credential.account, credential.token) == ("github-42", "ghu_native")
    assert LazyFacade(api_key=env_token, asynchronous=False)._binding.resolve().token == "ghu_native"


def core_env_refresh(api_key, pool=None):
    """Hermes v0.23.2's per-turn .env adoption (`_try_refresh_env_client_credentials`)
    for an agent on this route; Kanban/managed workers have no pool."""
    from agent.client_lifecycle import ClientLifecycleMixin
    worker = SimpleNamespace(provider=auth.NAME, base_url=auth.BASE_URL, api_key=api_key,
                             _credential_pool=pool, _credential_pool_entry_id=None)
    resolved = ClientLifecycleMixin._resolve_env_credentials(worker)
    if resolved is None or not ClientLifecycleMixin._should_adopt_env_credentials(worker, *resolved):
        return api_key
    return resolved[0]


def test_core_env_refresh_cannot_bypass_headless_opt_in(home, monkeypatch):
    from hermes_cli.auth import PROVIDER_REGISTRY
    from copilot_sdk.runtime import manager

    submit = Mock(side_effect=AssertionError("a rejected key must not start the SDK"))
    monkeypatch.setattr(manager, "submit", submit)
    row = PROVIDER_REGISTRY[auth.NAME]
    assert (row.auth_type, tuple(row.api_key_env_vars)) == ("api_key", (auth.HEADLESS_ENV,))

    # The removed dev variable is not declared to core and is never read.
    monkeypatch.setenv(DEV_ENV, "dev-fixture")
    for allowed in (False, True):
        headless(home, allowed)
        assert core_env_refresh(None) is None
        with pytest.raises(Exception, match="hermes auth add copilot-sdk"):
            resolve_runtime_provider(requested=auth.NAME)
        with pytest.raises(CopilotError, match="hermes auth add copilot-sdk"):
            LazyFacade(api_key=None, asynchronous=False)._binding.resolve()

    headless(home, False)
    monkeypatch.setenv(auth.HEADLESS_ENV, "headless-fixture")
    with pytest.raises(Exception, match="allow_headless_token is not true"):
        resolve_runtime_provider(requested=auth.NAME)
    # Core still reads the declared variable itself and hands it to the plugin.
    adopted = core_env_refresh(None)
    assert adopted == "headless-fixture"
    for key, reason in ((adopted, auth.HEADLESS_OFF), (None, auth.HEADLESS_OFF),
                        ("explicit-config-key", auth.NOT_OPTED_IN)):
        with pytest.raises(CopilotError) as caught:
            LazyFacade(api_key=key, asynchronous=False)._binding.resolve()
        assert str(caught.value) == reason
        assert caught.value.status_code == 401 and caught.value.terminal
        assert classify_api_error(caught.value, provider=auth.NAME, model="fixed").reason.value == "auth_permanent"
        assert auth.quota_credential(key) == (None, None)
        assert profile.fetch_models(api_key=key) is None
        assert profile.live_context_length("fixed", api_key=key or "", base_url=auth.BASE_URL) is None
    assert auth.catalog_key() == "" and auth.account_status()["error"] == auth.HEADLESS_OFF
    submit.assert_not_called()

    headless(home, True)
    route = resolve_runtime_provider(requested=auth.NAME)
    assert (route["provider"], route["api_key"]) == (auth.NAME, "headless-fixture")
    assert core_env_refresh(route["api_key"]) == "headless-fixture"
    credential = LazyFacade(api_key=route["api_key"], asynchronous=False)._binding.resolve()
    assert (credential.account, credential.token) == ("explicit", "headless-fixture")
    assert auth.quota_credential(route["api_key"])[0].token == "headless-fixture"
    assert auth.catalog_key() == "headless-fixture"
    assert not auth.rows()


@pytest.mark.parametrize("allowed", [False, True])
def test_managed_worker_without_pool(home, monkeypatch, allowed):
    """The Kanban/managed-worker case (no credential pool on the agent): core
    adopts the .env token at the turn boundary. A native sign-in still wins;
    with no sign-in only the opted-in headless token works."""
    headless(home, allowed)
    monkeypatch.setenv(auth.HEADLESS_ENV, "gho_worker-env")
    seed(42, "ghu_native")
    route = resolve_runtime_provider(requested=auth.NAME)
    assert route["api_key"] == "ghu_native"
    adopted = core_env_refresh(route["api_key"])
    assert adopted == "gho_worker-env"
    assert LazyFacade(api_key=adopted, asynchronous=False)._binding.resolve().token == "ghu_native"

    clear_provider_auth(auth.NAME)
    binding = LazyFacade(api_key=core_env_refresh(None), asynchronous=False)._binding
    if allowed:
        assert binding.resolve() == auth.SessionCredential("gho_worker-env", "explicit")
    else:
        with pytest.raises(CopilotError, match="allow_headless_token is not true"):
            binding.resolve()


def dotenv(home, value, extra=""):
    """A real profile .env (not just a process env var), as Hermes core reads it."""
    (home / ".env").write_text(f"{auth.HEADLESS_ENV}={value}\n{extra}", encoding="utf-8")


FILE_KEYS = ["ghu_dotenv-fixture", "gho_dotenv-fixture", "plain-dotenv-fixture"]


@pytest.mark.parametrize("allowed", [False, True])
@pytest.mark.parametrize("shell", [None, "gho_shell-fixture"], ids=["file_only", "differing_shell"])
@pytest.mark.parametrize("file_key", FILE_KEYS)
def test_actual_dotenv_token_never_beats_native_row(home, monkeypatch, allowed, shell, file_key):
    """Core's .env-first refresh can hand the facade the file value instead of
    the (scoped) env value. With a native row, either one still binds it."""
    from copilot_sdk.runtime import manager
    monkeypatch.setattr(manager, "submit", Mock(side_effect=AssertionError("no SDK in this test")))
    headless(home, allowed)
    monkeypatch.delenv(auth.HEADLESS_ENV, raising=False)
    if shell:
        monkeypatch.setenv(auth.HEADLESS_ENV, shell)
    dotenv(home, file_key)
    seed(42, "ghu_native")
    adopted = core_env_refresh(None)
    assert adopted == file_key  # core prefers the profile .env over the shell
    assert auth.ambient_tokens() == {file_key, *([shell] if shell else [])}
    for key in (adopted, shell):
        if key:
            credential = LazyFacade(api_key=key, asynchronous=False)._binding.resolve()
            assert (credential.account, credential.token) == ("github-42", "ghu_native")
    # Precedence controls: a removed native key is still rejected, and the
    # native row's own token resolves as itself.
    with pytest.raises(CopilotError, match="no longer matches a local sign-in"):
        auth.CredentialBinding("ghu_removed-grant").resolve()
    assert auth.CredentialBinding("ghu_native").resolve().account == "github-42"


@pytest.mark.parametrize("file_key", FILE_KEYS)
def test_actual_dotenv_token_without_native_row_needs_opt_in(home, monkeypatch, file_key):
    from copilot_sdk.runtime import manager
    submit = Mock(side_effect=AssertionError("a rejected key must not start the SDK"))
    monkeypatch.setattr(manager, "submit", submit)
    monkeypatch.delenv(auth.HEADLESS_ENV, raising=False)
    headless(home, False)
    dotenv(home, file_key)
    adopted = core_env_refresh(None)
    assert adopted == file_key
    with pytest.raises(CopilotError) as caught:
        LazyFacade(api_key=adopted, asynchronous=False).chat.completions.create(
            model="fixed", messages=[{"role": "user", "content": "Hi"}])
    # A proven ambient key: the diagnostic names the setting, not a removed login.
    assert str(caught.value) == auth.HEADLESS_OFF and "copilot_sdk.allow_headless_token" in auth.HEADLESS_OFF
    assert caught.value.status_code == 401 and caught.value.terminal
    assert auth.account_status()["error"] == auth.HEADLESS_OFF
    submit.assert_not_called()
    headless(home, True)
    credential = LazyFacade(api_key=adopted, asynchronous=False)._binding.resolve()
    assert credential == auth.SessionCredential(file_key, "explicit")


def test_scoped_profile_sees_only_its_own_dotenv_token(home, tmp_path, monkeypatch):
    from agent.runtime_scope import bind_profile_scope
    monkeypatch.setenv(auth.HEADLESS_ENV, "gho_default-shell")
    dotenv(home, "ghu_default-file")
    seed(42, "ghu_default-native")
    served = tmp_path / "profiles" / "profile2"
    served.mkdir(parents=True)
    dotenv(served, "ghu_profile2-file", f"{auth.CLIENT_ENV}=test-client-id\n")
    headless(served, False)
    with bind_profile_scope(served):
        seed(7, "ghu_profile2-native")
        ambient = auth.ambient_tokens()
        assert "ghu_profile2-file" in ambient and "ghu_default-file" not in ambient
        assert core_env_refresh(None) == "ghu_profile2-file"
        credential = auth.CredentialBinding("ghu_profile2-file").resolve()
        assert (credential.account, credential.token) == ("github-7", "ghu_profile2-native")
        with pytest.raises(CopilotError, match="hermes auth add copilot-sdk"):
            auth.CredentialBinding("ghu_default-file").resolve()
    assert auth.ambient_tokens() == {"gho_default-shell", "ghu_default-file"}
    assert auth.CredentialBinding("ghu_default-file").resolve().token == "ghu_default-native"
    with pytest.raises(CopilotError, match="hermes auth add copilot-sdk"):
        auth.CredentialBinding("ghu_profile2-file").resolve()


def test_binding_made_before_sign_in_adopts_new_row(home, monkeypatch):
    """A long-lived process (gateway) built a facade before `auth add`:
    the new pool row is re-read on the next request, no restart needed."""
    monkeypatch.setenv(auth.HEADLESS_ENV, "gho_env-before-sign-in")
    for key in (None, "gho_env-before-sign-in"):
        clear_provider_auth(auth.NAME)
        binding = auth.CredentialBinding(key)
        seed(42, "ghu_after")
        assert binding.resolve().token == "ghu_after"


def test_stale_key_after_refresh_resolves_same_row(home, monkeypatch):
    """Core keeps an agent's api_key from when it was built: a resumed session
    can hand the facade a token its own row has since refreshed. The same
    sign-in must still resolve (to the current token); a re-sign-in or another
    account must not."""
    seed(42, "ghu_one", remaining=3800)
    seed(24, "ghu_two")
    now = int(time.time())
    tokens = iter([("ghu_rotated", 7200), ("ghu_rotated_again", 20000)])

    def refresh(*_):
        token, ttl = next(tokens)
        return dict(access_token=token, refresh_token="refresh-rotated", expires_at=now + ttl,
                    refresh_expires_at=now + 100000)

    post = Mock(side_effect=refresh)
    monkeypatch.setattr(device, "refresh", post)
    assert auth.CredentialBinding("ghu_one").resolve().token == "ghu_rotated"  # core persists via the hook
    monkeypatch.setattr(auth, "MIN_TTL", 8000)  # due again
    assert auth.CredentialBinding("ghu_rotated").resolve().token == "ghu_rotated_again"
    assert post.call_count == 2
    row = next(row for row in auth.rows() if row.id == "github-42")
    history = row.extra["prior_token_digests"]
    assert len(history) == 2 and all(tag.startswith(row.extra["grant_id"] + ":") for tag in history)
    assert not any("ghu_" in tag for tag in history)  # digests only, never a token
    monkeypatch.setattr(device, "refresh", Mock(side_effect=AssertionError("no refresh needed")))
    monkeypatch.setattr(auth, "MIN_TTL", 60)
    for stale in ("ghu_one", "ghu_rotated"):
        credential = auth.CredentialBinding(stale).resolve()
        assert (credential.account, credential.token) == ("github-42", "ghu_rotated_again")
        assert LazyFacade(stale)._binding.resolve().token == "ghu_rotated_again"
        assert auth.quota_credential(stale)[0].token == "ghu_rotated_again"
    assert auth.CredentialBinding("ghu_two").resolve().account == "github-24"
    with pytest.raises(CopilotError, match="no longer matches a local sign-in"):
        auth.CredentialBinding("ghu_never_issued").resolve()
    # A new sign-in on the same account is a new grant: the old tokens are not its own.
    binding = auth.CredentialBinding("ghu_one")
    clear_provider_auth(auth.NAME)
    seed(42, "ghu_relogin")
    with pytest.raises(CopilotError, match="no longer usable"):
        binding.resolve()
    with pytest.raises(CopilotError, match="no longer matches a local sign-in"):
        auth.CredentialBinding("ghu_one").resolve()
    assert auth.quota_credential("ghu_one") == (None, None)


@pytest.mark.asyncio
async def test_paused_batch_continues_only_under_its_own_grant(home, monkeypatch):
    """The credential carries the row's (client ID, grant_id). A refresh keeps
    it, so a paused batch continues; a same-user re-sign-in keeps the row ID
    but not the grant, so a fresh binding of it (by its key, or by the
    ambient-to-native rule) cannot continue the batch."""
    from dataclasses import replace
    from copilot_sdk.registry import _same_grant
    from test_handback import CONFIG, USER, _paused_parallel, run
    seed(42, "ghu_one")
    original = auth.CredentialBinding("ghu_one")
    first = original.resolve()
    row = next(row for row in auth.rows() if row.id == "github-42")
    assert first.grant == auth.grant_of(row) == ("test-client-id", row.extra["grant_id"])
    now = int(time.time())
    monkeypatch.setattr(device, "refresh", Mock(return_value=dict(
        access_token="ghu_refreshed", refresh_token="refresh-2", expires_at=now + 20000,
        refresh_expires_at=now + 100000)))
    monkeypatch.setattr(auth, "MIN_TTL", 8000)
    refreshed = original.resolve()
    monkeypatch.setattr(auth, "MIN_TTL", 60)
    assert refreshed.token == "ghu_refreshed" and refreshed.grant == first.grant
    assert _same_grant(first.fingerprint, refreshed.fingerprint)
    stale = auth.CredentialBinding("ghu_one").resolve()  # the grant-scoped digest lookup
    assert stale.token == "ghu_refreshed" and stale.fingerprint == refreshed.fingerprint
    assert auth.quota_credential("ghu_one")[0].grant == first.grant

    seed(42, "ghu_relogin")  # same user, same row ID, new grant_id
    with pytest.raises(CopilotError, match="no longer usable"):
        original.resolve()
    with pytest.raises(CopilotError, match="no longer matches a local sign-in"):
        auth.CredentialBinding("ghu_one").resolve()
    relogin = auth.CredentialBinding("ghu_relogin").resolve()
    rebound = auth.CredentialBinding(None).resolve()  # ambient key adopts the native row
    for again in (relogin, rebound):
        assert again.account == first.account == "github-42" and again.grant[0] == first.grant[0]
        assert again.grant != first.grant and not _same_grant(first.fingerprint, again.fingerprint)

    for cred, ok in ((refreshed, True), (relogin, False), (rebound, False)):
        reg, wire, tools, (assistant, *replies) = await _paused_parallel(
            [{"type": "assistant.message", "data": {"content": "done"}}, {"type": "session.idle", "data": {}}])
        reg.sessions["sid"].config = replace(CONFIG, fingerprint=first.fingerprint)
        reg.ttl = -1
        await reg.collect()
        reg.ttl = 1800
        assert reg.sessions["sid"].pending  # a waiting pause is never collected
        config = replace(CONFIG, fingerprint=cred.fingerprint)
        if ok:
            done = await run(reg, [USER, assistant, *replies], config=config, cred=cred, tools=tools)
            assert done.choices[0].message.content == "done"
        else:
            with pytest.raises(CopilotError, match="sign-in changed during a tool pause"):
                await run(reg, [USER, assistant, *replies], config=config, cred=cred, tools=tools)
        assert not wire.replies


def test_token_history_is_bounded_and_grant_scoped():
    old = [f"other-grant:{auth._digest('ghu_x')}", *(f"g:{auth._digest(f'ghu_{n}')}" for n in range(40))]
    entry = SimpleNamespace(access_token="ghu_current", extra={"grant_id": "g", "prior_token_digests": old})
    history = auth._token_history(entry)
    assert len(history) == 32 and history[-1] == f"g:{auth._digest('ghu_current')}"
    assert not any(tag.startswith("other-grant:") for tag in history)
    row = SimpleNamespace(access_token="ghu_next", extra={"grant_id": "g", "prior_token_digests": history})
    assert auth.owns_token(row, "ghu_current") and auth.owns_token(row, "ghu_39") and auth.owns_token(row, "ghu_next")
    assert not auth.owns_token(row, "ghu_0") and not auth.owns_token(row, "ghu_x")
    # The tag binds a digest to the grant: the same history under another grant matches nothing.
    assert not auth.owns_token(SimpleNamespace(access_token="ghu_next", extra=dict(row.extra, grant_id="h")),
                               "ghu_current")


def test_unknown_native_key_still_rejected_and_classified_auth(home, monkeypatch):
    seed(42, "ghu_current")
    stale = auth.CredentialBinding("ghu_removed-grant")
    with pytest.raises(CopilotError, match="hermes auth add copilot-sdk") as caught:
        stale.resolve()
    verdict = classify_api_error(caught.value, provider=auth.NAME, model="fixed")
    assert verdict.reason.value == "auth_permanent" and verdict.is_auth
    assert not verdict.should_rotate_credential and not verdict.should_fallback


def test_profiles_stay_isolated(home, tmp_path, monkeypatch):
    seed(42, "ghu_default")
    binding = auth.CredentialBinding("ghu_default")
    other = tmp_path / "other-profile"
    other.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(other))
    with pytest.raises(CopilotError, match="another Hermes profile"):
        binding.resolve()
    # An unbound env key in the other profile never adopts the first profile's row.
    monkeypatch.setenv(auth.HEADLESS_ENV, "gho_env")
    with pytest.raises(CopilotError):
        auth.CredentialBinding("gho_env").resolve()


def test_client_id_precedence(monkeypatch):
    for name in auth.CLIENT_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(auth, "DEFAULT_CLIENT_ID", auth.PLACEHOLDER_CLIENT_ID)
    assert auth.client_id({}) == ""  # placeholder build: clear error, no device request
    monkeypatch.setattr(auth, "DEFAULT_CLIENT_ID", "builtin-app")
    assert auth.client_id({}) == "builtin-app"
    assert auth.client_id({"copilot_sdk": {"oauth_client_id": " own-app "}}) == "own-app"
    assert auth.client_id({"copilot_sdk": {"oauth_client_id": "none"}}) == ""
    monkeypatch.setenv(auth.CLIENT_ENV, "legacy-env-app")
    assert auth.client_id({"copilot_sdk": {"oauth_client_id": "own-app"}}) == "legacy-env-app"
    monkeypatch.setenv("COPILOT_SDK_CLIENT_ID", "env-app")
    assert auth.client_id({}) == "env-app"
    monkeypatch.setenv("COPILOT_SDK_CLIENT_ID", "none")
    assert auth.client_id({}) == ""


def test_not_configured_message_names_every_override():
    for hint in ("copilot_sdk.oauth_client_id", "COPILOT_SDK_CLIENT_ID", auth.CLIENT_ENV, "INSTALL"):
        assert hint in auth.NOT_CONFIGURED
