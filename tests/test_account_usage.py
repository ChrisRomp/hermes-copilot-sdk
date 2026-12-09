"""Offline tests for the SDK quota wire response and Hermes provider hook."""
import asyncio
import json
import time
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import httpx
import pytest
from agent import account_usage as hermes_usage
from copilot import JsonRpcError
from hermes_cli import config

from copilot_sdk import account_usage as quota, auth
from copilot_sdk.profile import profile
from copilot_sdk.sdk_compat import SDKAdapter

NATIVE_KEY = "ghu_fixture_native"
EXPLICIT_KEY = "fixture-explicit-bearer"
USER_ID = 42
RESET = datetime(2027, 1, 2, 3, 4, 5, 678000, tzinfo=UTC)
FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def complete_payload():
    return {
        "planTier": "pro_plus",
        "quotaSnapshots": {
            "ai_credits": {"entitlementRequests": 1000, "usedRequests": 250,
                           "remainingPercentage": 74.5, "remainingRequests": 747,
                           "resetDate": "2027-01-02T04:04:05.678+01:00",
                           "tokenBasedBilling": True},
            "flex_credits": {"entitlementRequests": 200, "usedRequests": 25,
                             "remainingPercentage": 87.5, "resetDateEpochMs": 1798859045678},
            "chat": {"entitlementRequests": 100, "usedRequests": 90, "remainingPercentage": 10},
            "completions": {"entitlementRequests": 500, "usedRequests": 0, "remainingPercentage": 100},
            "premium_interactions": {"entitlementRequests": 30, "usedRequests": 33,
                                     "remainingPercentage": 0, "overageEntitlement": 10, "overage": 3},
        },
    }


def native_row(token=NATIVE_KEY, user_id=USER_ID, *, ttl=7200):
    return SimpleNamespace(id=f"github-{user_id}", access_token=token, last_status=None,
                           expires_at_ms=(time.time() + ttl) * 1000,
                           extra={"client_id": "fixture-app", "user_id": user_id})


@pytest.fixture
def hook(monkeypatch, tmp_path, complete_payload):
    # Keep the real profile hook, credential selection, quota adapter and decoder.
    # Stub only environment/state and the runtime and HTTP transport boundaries.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    settings = {"model": {"provider": "copilot-sdk"}, "copilot_sdk": {"allow_headless_token": True}}
    rows = []
    monkeypatch.setattr(config, "load_config_readonly", lambda: settings)
    monkeypatch.setattr(auth, "rows", lambda: rows)
    monkeypatch.setattr(auth, "client_id", lambda: "fixture-app")
    fallback = Mock(return_value=("", auth.HEADLESS_ENV))
    monkeypatch.setattr(auth, "fallback_secret", fallback)
    monkeypatch.setattr(quota, "_CACHE", {})
    monkeypatch.setattr(quota, "_PENDING", {})

    rpc = AsyncMock(return_value=complete_payload)
    wire = SimpleNamespace(request=rpc, notification_handler=None, set_notification_handler=Mock())
    adapter = SDKAdapter(SimpleNamespace(_cli_process=None), wire, tmp_path)

    async def invoke(operation):
        return await operation(adapter)

    def run(operation):
        result = Future()
        result.set_result(asyncio.run(invoke(operation)))
        return result

    submit = Mock(side_effect=run)
    monkeypatch.setattr(quota.manager, "submit", submit)

    user = Mock(return_value=httpx.Response(200, json={"id": USER_ID, "login": "fixture-name"}))
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(
        transport=httpx.MockTransport(user), **kwargs))
    return SimpleNamespace(settings=settings, rows=rows, rpc=rpc, submit=submit, user=user,
                           fallback=fallback)


def display(snapshot):
    return "\n".join(hermes_usage.render_account_usage_lines(snapshot))


def test_complete_quota_balances_and_reset_arithmetic(hook, complete_payload, monkeypatch):
    hook.rows.append(native_row())
    snapshot = profile.fetch_account_usage(base_url=auth.BASE_URL + "/", api_key=NATIVE_KEY)

    assert (snapshot.provider, snapshot.source, snapshot.plan) == ("copilot-sdk", "account.getQuota", "Pro+")
    assert snapshot.raw == complete_payload
    assert snapshot.available
    assert {w.label: (w.used_percent, w.reset_at, w.scope) for w in snapshot.windows} == {
        "AI credits (base)": (25.5, RESET, "model"),
        "AI credits (flex)": (12.5, RESET, "model"),
        "Chat": (90, None, "model"),
        "Completions": (0, None, "model"),
        "Premium interactions": (100, None, "model"),
    }
    assert set(snapshot.details) == {
        "AI credits (base): 250 used, 1,000 allowance, 747 remaining",
        "AI credits (flex): 25 used, 200 allowance, 175 remaining",
        "Chat: 90 used, 100 allowance, 10 remaining",
        "Completions: 0 used, 500 allowance, 500 remaining",
        "Premium interactions: 33 used, 30 allowance, 0 remaining",
        "Premium interactions additional usage: 3 used, 10 cap, 7 remaining requests",
    }
    monkeypatch.setattr(hermes_usage, "_utc_now", lambda: datetime(2027, 1, 2, 1, tzinfo=UTC))
    assert display(snapshot).count("resets in 2h 4m") == 2
    hook.rpc.assert_awaited_once_with("account.getQuota", {"gitHubToken": NATIVE_KEY})
    hook.user.assert_not_called()


def test_unlimited_fixture_keeps_unlimited_without_inventing_credit_balance(hook):
    payload = json.loads((FIXTURES / "account-quota-unlimited.json").read_text(encoding="utf-8"))
    hook.rpc.return_value = payload
    hook.rows.append(native_row())
    snapshot = profile.fetch_account_usage()

    assert snapshot.raw == payload
    assert not snapshot.available
    assert snapshot.plan is None and not snapshot.windows
    rendered = display(snapshot)
    for label in ("Chat", "Completions", "Premium interactions"):
        assert f"{label}: unlimited entitlement" in rendered
    assert "2099-01-01T00:00:00+00:00" in rendered
    assert "metered AI-credit balance" in snapshot.unavailable_reason
    assert "plan tier" in snapshot.unavailable_reason
    assert "AI credits (base)" not in rendered and "AI credits (flex)" not in rendered
    # Counters on an unlimited row are not a balance (the fixture's are synthetic).
    assert all(word not in rendered for word in (
        "0 used", "0 allowance", "100% remaining", "1,111", "2,222", "3,333"))


def test_partial_rows_preserve_reported_fields_without_deriving_percentage():
    snapshot = quota.decode({"planTier": "pro", "quotaSnapshots": {
        "ai_credits": {"entitlementRequests": 100, "usedRequests": 20,
                       "resetDate": "2027-01-02T03:04:05.678Z"},
        "chat": {"remainingPercentage": 40, "resetDate": "bad date", "usedRequests": False},
        "completions": None,
    }})
    assert snapshot.plan == "Pro" and not snapshot.available
    assert set(snapshot.details) == {"AI credits (base): 20 used, 100 allowance, 80 remaining"}
    assert {w.label: (w.used_percent, w.reset_at) for w in snapshot.windows} == {
        "AI credits (base)": (None, RESET), "Chat": (60, None),
    }
    assert all(label in snapshot.unavailable_reason for label in ("AI credits (base)", "Chat", "Completions"))


def test_metered_premium_is_base_credit_but_overage_is_not_flex():
    snapshot = quota.decode({"planTier": "pro", "quotaSnapshots": {"premium_interactions": {
        "entitlementRequests": 100, "usedRequests": 100, "remainingPercentage": 0,
        "tokenBasedBilling": True, "overageEntitlement": 50, "overage": 12,
    }}})
    assert snapshot.available
    assert [(w.label, w.used_percent) for w in snapshot.windows] == [("AI credits (base)", 100)]
    assert "38 remaining AI credits" in display(snapshot)
    assert "flex" not in display(snapshot)


@pytest.mark.parametrize("payload", [None, {}, {"quotaSnapshots": None}, {"quotaSnapshots": {}}])
def test_null_or_empty_quota_is_unavailable(hook, payload):
    hook.rows.append(native_row())
    hook.rpc.return_value = payload
    snapshot = profile.fetch_account_usage(api_key=NATIVE_KEY)
    assert not snapshot.available and snapshot.unavailable_reason
    assert not snapshot.windows and not snapshot.details
    assert snapshot.identity
    hook.rpc.assert_awaited_once()


@pytest.mark.parametrize("code, diagnosis", [(-32601, "does not support"), (-32000, "failed")])
def test_rpc_errors_do_not_expose_credentials(hook, code, diagnosis, caplog, capsys):
    hook.rows.append(native_row())
    hook.rpc.side_effect = JsonRpcError(code, f"bearer={NATIVE_KEY}; private RPC diagnostic",
                                        {"authorization": EXPLICIT_KEY})
    snapshot = profile.fetch_account_usage(api_key=NATIVE_KEY)

    assert not snapshot.available and diagnosis in snapshot.unavailable_reason
    assert "account.getQuota" in snapshot.unavailable_reason
    assert snapshot.raw is None and not snapshot.details and not snapshot.windows
    assert snapshot.identity
    captured = capsys.readouterr()
    visible = display(snapshot) + repr(snapshot) + caplog.text + captured.out + captured.err
    assert all(s not in visible for s in (NATIVE_KEY, EXPLICIT_KEY, "private RPC diagnostic"))


def test_quota_raw_data_removes_credentials_not_billing_flags(hook, complete_payload):
    hook.rpc.return_value = {**complete_payload, "extra": [
        {"Authorization": "hidden-header", "ordinary": f"bearer {EXPLICIT_KEY}; ghu_other_fixture"},
    ]}
    snapshot = profile.fetch_account_usage(api_key=EXPLICIT_KEY)

    assert snapshot.available
    assert snapshot.raw["quotaSnapshots"]["ai_credits"]["tokenBasedBilling"] is True
    assert "Authorization" not in snapshot.raw["extra"][0]
    assert all(secret not in repr(snapshot) for secret in (EXPLICIT_KEY, "ghu_other_fixture", "hidden-header"))
    assert "ordinary" in snapshot.raw["extra"][0]


def test_native_and_explicit_tokens_share_verified_github_identity(hook):
    hook.rows.append(native_row())
    native = profile.fetch_account_usage(api_key=NATIVE_KEY)
    hook.user.assert_not_called()
    hook.rows.clear()

    explicit = profile.fetch_account_usage(api_key=EXPLICIT_KEY)
    request = hook.user.call_args.args[0]
    assert request.method == "GET" and str(request.url) == "https://api.github.com/user"
    assert request.headers["Authorization"] == f"Bearer {EXPLICIT_KEY}"
    assert native.available and explicit.available
    assert native.identity == explicit.identity and native.identity.startswith("github:")
    assert all(value not in native.identity for value in (str(USER_ID), "fixture-name", NATIVE_KEY, EXPLICIT_KEY))

    # A different GitHub ID must not share the same account history slot.
    hook.user.return_value = httpx.Response(200, json={"id": USER_ID + 1, "login": "fixture-name"})
    other = profile.fetch_account_usage(api_key="fixture-other-bearer")
    assert other.identity and other.identity != explicit.identity


def test_explicit_quota_without_verified_identity_stays_partial(hook):
    hook.user.return_value = httpx.Response(302, headers={"Location": "https://example.invalid/user"})
    snapshot = profile.fetch_account_usage(api_key=EXPLICIT_KEY)

    assert snapshot.identity is None and not snapshot.available
    assert "GitHub account ID" in snapshot.unavailable_reason
    assert snapshot.windows
    hook.user.assert_called_once()  # Do not follow redirects with the bearer.


def test_native_pool_requires_exact_key_and_never_falls_back(hook):
    hook.rows.extend([native_row(), native_row("ghu_fixture_second", USER_ID + 1)])
    hook.fallback.return_value = (EXPLICIT_KEY, auth.HEADLESS_ENV)
    for key in (None, EXPLICIT_KEY, "ghu_fixture_unknown"):
        snapshot = profile.fetch_account_usage(api_key=key)
        assert not snapshot.available and "credential" in snapshot.unavailable_reason
    hook.submit.assert_not_called()
    hook.fallback.assert_not_called()

    chosen = profile.fetch_account_usage(api_key="ghu_fixture_second")
    assert chosen.available and chosen.identity
    hook.rpc.assert_awaited_once_with("account.getQuota", {"gitHubToken": "ghu_fixture_second"})


def test_near_expiry_native_credential_is_not_refreshed(hook, monkeypatch):
    hook.rows.append(native_row(ttl=600))
    refresh = Mock(side_effect=AssertionError("quota must not refresh credentials"))
    monkeypatch.setattr(auth, "refresh_credential", refresh)
    monkeypatch.setattr(auth.device, "refresh", refresh)

    snapshot = profile.fetch_account_usage(api_key=NATIVE_KEY)
    assert not snapshot.available and "credential" in snapshot.unavailable_reason
    refresh.assert_not_called()
    hook.fallback.assert_not_called()
    hook.submit.assert_not_called()


def test_removed_native_token_cannot_be_reused_as_explicit(hook):
    snapshot = profile.fetch_account_usage(api_key=NATIVE_KEY)
    assert not snapshot.available and "credential" in snapshot.unavailable_reason
    hook.submit.assert_not_called()
    hook.user.assert_not_called()


@pytest.mark.parametrize("model, base_url", [
    (None, None),
    ("copilot-sdk/synthetic-model", None),
    ({"provider": "copilot"}, None),
    ({"provider": "openrouter", "default": {"provider": "copilot-sdk", "model": "fixture"}}, None),
    ({"provider": "copilot-sdk"}, "https://example.invalid/v1"),
])
def test_unselected_provider_or_foreign_url_never_resolves_credentials(hook, monkeypatch, model, base_url):
    hook.settings["model"] = model
    rows = Mock(return_value=[native_row()])
    monkeypatch.setattr(auth, "rows", rows)
    assert profile.fetch_account_usage(base_url=base_url, api_key=NATIVE_KEY) is None
    rows.assert_not_called()
    hook.submit.assert_not_called()
    hook.user.assert_not_called()


def test_nested_default_provider_can_activate_hook(hook):
    hook.settings["model"] = {"default": {"provider": "copilot-sdk", "model": "fixture"}}
    hook.rows.append(native_row())
    assert profile.fetch_account_usage().available
    hook.rpc.assert_awaited_once_with("account.getQuota", {"gitHubToken": NATIVE_KEY})


@pytest.mark.parametrize("key", [None, NATIVE_KEY])
def test_account_limit_lines_for_session_override(hook, monkeypatch, key):
    import providers

    hook.settings["model"] = {"provider": "copilot"}
    hook.rows.append(native_row())
    monkeypatch.setattr(providers, "get_provider_profile",
                        lambda slug: profile if slug == auth.NAME else None)
    lines = hermes_usage.account_limit_lines(auth.NAME, base_url=auth.BASE_URL, api_key=key)
    assert "Provider: copilot-sdk (Pro+)" in lines
    assert "AI credits (base)" in "\n".join(lines)
    hook.rpc.assert_awaited_once_with("account.getQuota", {"gitHubToken": NATIVE_KEY})
    hook.user.assert_not_called()


def test_cache_separates_home_and_token_and_expires(hook, tmp_path, monkeypatch):
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(quota, "monotonic", clock)
    hook.rows.append(native_row())
    first = profile.fetch_account_usage(api_key=NATIVE_KEY)
    assert profile.fetch_account_usage(api_key=NATIVE_KEY) == first
    hook.rpc.assert_awaited_once()

    # Same GitHub account and home, new bearer: different cache key.
    rotated_key = "ghu_fixture_rotated"
    hook.rows[:] = [native_row(rotated_key)]
    rotated = profile.fetch_account_usage(api_key=rotated_key)
    assert rotated.available and rotated.identity == first.identity
    assert hook.rpc.await_count == 2

    # Same account and bearer, different home: also a cache miss.
    other_home = tmp_path / "other-home"
    other_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(other_home))
    assert profile.fetch_account_usage(api_key=rotated_key).available
    assert hook.rpc.await_count == 3

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert profile.fetch_account_usage(api_key=rotated_key) == rotated
    assert hook.rpc.await_count == 3
    clock.return_value += quota._TTL + 1
    assert profile.fetch_account_usage(api_key=rotated_key).available
    assert hook.rpc.await_args_list == [
        call("account.getQuota", {"gitHubToken": token})
        for token in (NATIVE_KEY, rotated_key, rotated_key, rotated_key)
    ]


def test_wait_timeout_cancels_and_retries_after_failure_cache_expires(hook, monkeypatch):
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(quota, "monotonic", clock)
    hook.rows.append(native_row())
    recovery = hook.submit.side_effect
    blocked = Mock(spec=Future)
    blocked.result.side_effect = TimeoutError(f"must not display {NATIVE_KEY}")
    hook.submit.side_effect = lambda _: blocked

    timed_out = profile.fetch_account_usage(api_key=NATIVE_KEY)
    assert not timed_out.available and "timed out" in timed_out.unavailable_reason
    assert NATIVE_KEY not in display(timed_out) and timed_out.identity
    blocked.result.assert_called_once_with(timeout=quota._WAIT)
    assert 0 < quota._WAIT < hermes_usage.PLUGIN_USAGE_HOOK_DEADLINE_S
    blocked.cancel.assert_called_once()
    assert profile.fetch_account_usage(api_key=NATIVE_KEY) == timed_out
    hook.submit.assert_called_once()

    clock.return_value += quota._FAILURE_TTL + 1
    hook.submit.side_effect = recovery
    recovered = profile.fetch_account_usage(api_key=NATIVE_KEY)
    assert recovered.available and recovered.identity == timed_out.identity
    assert hook.submit.call_count == 2
    hook.rpc.assert_awaited_once()
