"""Read-only Copilot account limits for Hermes's native usage surface."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
import math
import re
from threading import Lock
from time import monotonic

from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

from . import auth
from .runtime import manager, _hermes_home

_SOURCE = "account.getQuota"
_WAIT = 6.0
_TTL = 60.0
_FAILURE_TTL = 15.0
_LOCK = Lock()
_CACHE = {}
_PENDING = {}
_SECRET_KEY = re.compile(r"token|secret|authorization|password|cookie|credential", re.I)
_SECRET_VALUE = re.compile(r"(?:gh[opurs]_|github_pat_)[A-Za-z0-9_]+")
_PLANS = {"access": "Access", "business": "Business", "edu": "Education", "enterprise": "Enterprise",
          "free": "Free", "max": "Max", "pro": "Pro", "pro_plus": "Pro+"}
_BUCKETS = {"ai_credits": "AI credits (base)", "flex_credits": "AI credits (flex)",
            "premium_interactions": "Premium interactions", "chat": "Chat", "completions": "Completions"}


def _snapshot(**kwargs):
    return AccountUsageSnapshot(provider=auth.NAME, source=_SOURCE, fetched_at=datetime.now(UTC), **kwargs)


def _identity(user_id):
    if type(user_id) is int and user_id > 0:
        return "github:" + auth._digest(f"github.com/user/{user_id}")[:24]
    return None


def _scrub(value, token):
    if isinstance(value, dict):
        return {_scrub(key, token): _scrub(item, token) for key, item in value.items()
                if (key == "tokenBasedBilling" and type(item) is bool) or not _SECRET_KEY.search(key)}
    if isinstance(value, list):
        return [_scrub(item, token) for item in value]
    if isinstance(value, str):
        return _SECRET_VALUE.sub("[redacted]", value.replace(token, "[redacted]") if token else value)
    return value


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _reset(row):
    if isinstance(stamp := row.get("resetDate"), str):
        try:
            dt = datetime.fromisoformat(stamp)
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            return None
    if (ms := _number(row.get("resetDateEpochMs"))) is not None:
        try:
            return datetime.fromtimestamp(ms / 1000, UTC)
        except (ValueError, OverflowError, OSError):
            pass
    return None


def decode(payload, *, identity=None, token=""):
    """Map only reported fields; an unlimited compatibility row isn't a credit balance."""
    if not isinstance(payload, dict):
        return _snapshot(identity=identity, unavailable_reason="Copilot did not return a quota response.")
    raw = _scrub(payload, token)
    assert isinstance(raw, dict)
    tier = raw.get("planTier")
    plan = _PLANS.get(tier) if isinstance(tier, str) else None
    buckets = raw.get("quotaSnapshots")
    if not isinstance(buckets, dict) or not buckets:
        return _snapshot(plan=plan, identity=identity, raw=raw,
                         unavailable_reason="Copilot did not report any quota buckets.")

    details, windows, missing = [], [], []
    metered_credits = False
    for key, label in _BUCKETS.items():
        if key not in buckets:
            continue
        row = buckets[key]
        if not isinstance(row, dict):
            missing.append(label)
            continue
        aic = key in {"ai_credits", "flex_credits"} or (
            key == "premium_interactions" and row.get("tokenBasedBilling") is True)
        reset = _reset(row)
        if row.get("isUnlimitedEntitlement") is True or row.get("entitlementRequests") == -1:
            text = f"{label}: unlimited entitlement"
            if reset:
                text += f" • reported reset {reset.isoformat()}"
            details.append(text)
            continue
        if aic and key == "premium_interactions":
            label = "AI credits (base)" if "ai_credits" not in buckets else "Premium interactions (AI credits)"
        limit, used, pct = (_number(row.get(k)) for k in ("entitlementRequests", "usedRequests", "remainingPercentage"))
        if pct is not None and pct > 100:
            pct = None
        reported_balance = _number(row.get("remainingRequests"))
        # Counts may be rounded independently of the reported percentage.
        balance = reported_balance if reported_balance is not None else (
            max(0, limit - used) if limit is not None and used is not None else None)
        counts = []
        if used is not None:
            counts.append(f"{used:,} used")
        if limit is not None:
            counts.append(f"{limit:,} allowance")
        if balance is not None:
            counts.append(f"{balance:,} remaining")
        if counts:
            details.append(f"{label}: {', '.join(counts)}")
        if pct is not None or reset is not None:
            # Each bucket is advisory: exhaustion does not imply this entire
            # account is locked out (other buckets/overage can still work).
            windows.append(AccountUsageWindow(label, None if pct is None else 100 - pct,
                                              reset_at=reset, scope="model"))
        if any(field is None for field in (pct, used, limit)) or (
                reset is None and (row.get("resetDate") is not None or row.get("resetDateEpochMs") is not None)):
            missing.append(label)
        if aic and limit is not None and used is not None and pct is not None:
            metered_credits = True
        # This is the runtime's additional-usage cap, not necessarily purchased
        # flex. Only identify a bucket as flex when the RPC labels it as such.
        cap, extra = _number(row.get("overageEntitlement")), _number(row.get("overage"))
        if cap is not None and cap > 0 and extra is not None:
            unit = "AI credits" if aic else "requests"
            details.append(f"{label} additional usage: {extra:,} used, {cap:,} cap, "
                           f"{max(0, cap - extra):,} remaining {unit}")

    if not plan:
        missing.append("plan tier")
    if not metered_credits and any(isinstance(row, dict) and row.get("tokenBasedBilling") is True
                                   for row in buckets.values()):
        missing.append("metered AI-credit balance")
    if not details and not windows:
        missing.append("supported quota buckets")
    reason = f"Copilot did not report complete data for: {', '.join(missing)}." if missing else None
    return _snapshot(plan=plan, windows=tuple(windows), details=tuple(details), raw=raw,
                     identity=identity, unavailable_reason=reason)


async def _lookup_user_id(token):
    # Explicit tokens have no local GitHub identity metadata. Resolve ONLY
    # the ID, with the same bearer and a fixed GitHub endpoint (no redirects).
    import httpx

    async with asyncio.timeout(2.5), httpx.AsyncClient(timeout=2.0, trust_env=False) as client:
        response = await client.get("https://api.github.com/user", headers={
            "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
        })
        response.raise_for_status()
        return response.json().get("id")


async def _read(adapter, token, identity):
    async def quota():
        try:
            return decode(await adapter.account_quota(token), token=token)
        except Exception as exc:
            if getattr(exc, "code", None) == -32601:
                reason = "This Copilot runtime does not support account.getQuota."
            else:
                reason = "Copilot account.getQuota failed."
            return _snapshot(unavailable_reason=reason)

    if identity is None:
        async def lookup_identity():
            try:
                return _identity(await _lookup_user_id(token))
            except Exception:
                return None

        snapshot, identity = await asyncio.gather(quota(), lookup_identity())
    else:
        snapshot = await quota()
    if identity is None and not snapshot.unavailable_reason:
        snapshot = replace(snapshot, unavailable_reason="Copilot quota returned without a verified GitHub account ID.")
    return replace(snapshot, identity=identity)


def _selected():
    from hermes_cli.config import load_config_readonly, split_model_config_default

    # Route-less calls (including picker background refresh) should not start
    # the runtime merely because Copilot SDK is available in this profile.
    model = load_config_readonly().get("model")
    provider = None
    if isinstance(model, dict):
        provider = model.get("provider")
        if not provider and isinstance(model.get("default"), dict):
            _, provider = split_model_config_default(model["default"])
    return isinstance(provider, str) and provider.strip().lower() == auth.NAME


def fetch(*, base_url=None, api_key=None):
    identity = None
    try:
        # /usage passes the session's effective route, which can override the
        # profile default. Honor the SDK endpoint even without an explicit key;
        # never accept a foreign endpoint or infer activation from a key alone.
        if base_url:
            if base_url.rstrip("/") != auth.BASE_URL:
                return None
        elif not _selected():
            return None
        credential, user_id = auth.quota_credential(api_key)
        identity = _identity(user_id)
        if credential is None:
            return _snapshot(unavailable_reason="No unambiguous, usable Copilot credential for this route.")
        key = (_hermes_home().resolve(), *credential.fingerprint, identity)
        with _LOCK:
            if (entry := _CACHE.get(key)) and entry[0] > monotonic():
                return entry[1]
            future = _PENDING.get(key)
            if future is None:
                future = _PENDING[key] = manager.submit(lambda sdk: _read(sdk, credential.token, identity))
        try:
            snapshot = future.result(timeout=_WAIT)
        except TimeoutError:
            future.cancel()
            snapshot = _snapshot(identity=identity, unavailable_reason="Copilot account quota lookup timed out.")
        except Exception:
            snapshot = _snapshot(identity=identity, unavailable_reason="Could not read Copilot account quota.")
        with _LOCK:
            if _PENDING.get(key) is future:
                del _PENDING[key]
                if len(_CACHE) >= 64:
                    _CACHE.pop(next(iter(_CACHE)))
                ttl = _TTL if snapshot.raw else _FAILURE_TTL
                _CACHE[key] = monotonic() + ttl, snapshot
        return snapshot
    except Exception:
        return _snapshot(identity=identity, unavailable_reason="Could not read Copilot account quota.")
