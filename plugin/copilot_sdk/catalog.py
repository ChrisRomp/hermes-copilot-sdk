"""Credential-scoped Copilot SDK catalog, shared by discovery and inference."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock
from time import monotonic
from types import MappingProxyType
from typing import Any


_DEFAULT_CONTEXT_WINDOW = 200_000
_FUSION_TIER_PREFIX = "fusion-"
_LEGACY_TIER_PREFIX = "fusion/"


def _tier_model_id(tier: str) -> str:
    return _FUSION_TIER_PREFIX + tier


def normalize_model_id(model: str) -> str:
    """Translate the old picker spelling without granting catalog access."""
    if model.startswith(_LEGACY_TIER_PREFIX) and (tier := model[len(_LEGACY_TIER_PREFIX):]):
        return _tier_model_id(tier)
    return model


def is_fusion_tier_model(model: str) -> bool:
    """Match named Fusion routes, excluding the legacy SDK Auto model."""
    return model == "fusion" or normalize_model_id(model).startswith(_FUSION_TIER_PREFIX)


def is_fusion_model(model: str) -> bool:
    """Match Copilot's routing models, including the legacy Auto ID."""
    return model == "auto" or is_fusion_tier_model(model)


@dataclass(frozen=True)
class CatalogEntry:
    runtime_model: str
    unavailable_reason: str | None = None
    hidden: bool = False
    fusion_tier: str | None = None
    source: Mapping[str, Any] | None = None

    @property
    def tier_name(self) -> str | None:
        if self.fusion_tier is None:
            return None
        name = _mapping(self.source).get("displayName")
        return name.strip() if isinstance(name, str) and name.strip() else self.fusion_tier.title()

    @property
    def context_length(self) -> int | None:
        return _context_length(self.source)

    @property
    def supports_vision(self) -> bool | None:
        supports = _mapping(_mapping(_mapping(self.source).get("capabilities")).get("supports"))
        value = supports.get("vision")
        return value if isinstance(value, bool) else None

    @property
    def reasoning_efforts(self) -> tuple[str, ...]:
        if is_fusion_model(self.runtime_model):
            return ()
        raw = _mapping(self.source)
        supports = _mapping(_mapping(raw.get("capabilities")).get("supports"))
        efforts = raw.get("supportedReasoningEfforts", supports.get("reasoning_effort"))
        return tuple(value for value in _rows(efforts) if isinstance(value, str) and value)


@dataclass(frozen=True)
class Catalog:
    # Original model/tier rows (including blocked/hidden), for metadata and diagnostics.
    models: Mapping[str, Mapping[str, Any]]
    tiers: Mapping[str, Mapping[str, Any]]
    default_tier: str | None  # SDK Auto tier ID, not its native fusionTier value
    # Inference must reject missing entries and any entry with unavailable_reason.
    entries: Mapping[str, CatalogEntry]

    def selectable_ids(self) -> list[str]:
        """All SDK-routable IDs, including compatibility IDs omitted from menus."""
        return [key for key, entry in self.entries.items() if not entry.hidden and entry.unavailable_reason is None]

    def picker_ids(self) -> list[str]:
        """Account default, explicit tiers in ascending order, then SDK model order."""
        selectable = self.selectable_ids()
        preferred = ("fusion", *map(_tier_model_id, ("standard", "high", "max")))
        visible = set(selectable) - {"auto"}  # Still routes to the native SDK Auto model.
        if "fusion" in visible and self.entries["fusion"].fusion_tier == "standard":
            visible.discard(_tier_model_id("standard"))
        other = [key for key in selectable if key in visible and key not in preferred]
        return ([key for key in preferred if key in visible]
                + [key for key in other if is_fusion_tier_model(key)]
                + [key for key in other if not is_fusion_tier_model(key)])

    def entry(self, model: str) -> CatalogEntry | None:
        return self.entries.get(normalize_model_id(model))

    def fusion_label(self, model: str) -> str | None:
        """Presentation only: never use this label as a routing ID."""
        entry = self.entry(model)
        if entry is None or (tier := entry.tier_name) is None:
            return None
        if model == "fusion":
            return "Fusion"
        return f"Fusion · {tier}"

    def context_length(self, model: str) -> int | None:
        entry = self.entry(model)
        if entry is None or entry.hidden or entry.unavailable_reason is not None:
            return None
        if entry.context_length is not None:
            return entry.context_length
        if entry.fusion_tier is None and model != "auto":
            return _DEFAULT_CONTEXT_WINDOW
        for root in dict.fromkeys((entry.runtime_model, "auto")):
            if (limit := _context_length(self.models.get(root))) is not None:
                return limit
        # SDK 2.0.9 advertises no Fusion/router window. GitHub documents
        # Fusion's window as the smallest among the models it routes to;
        # fall back to the 200K default when the SDK is silent.
        return _DEFAULT_CONTEXT_WINDOW


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _context_length(source: Mapping[str, Any] | None) -> int | None:
    limits = _mapping(_mapping(_mapping(source).get("capabilities")).get("limits"))
    value = limits.get("max_context_window_tokens")
    return value if type(value) is int and value > 0 else None


def _rows(value: Any) -> list | tuple:
    return value if isinstance(value, (list, tuple)) else ()


def _by_id(rows: list | tuple) -> dict[str, Mapping[str, Any]]:
    result = {}
    for row in rows:
        if isinstance(row, Mapping) and isinstance(key := row.get("id"), str) and key:
            result[key] = row
    return result


def _policy_reason(row: Mapping[str, Any]) -> str | None:
    policy = row.get("policy")
    if policy is None:
        return None  # Legitimate models may have no policy record.
    state = _mapping(policy).get("state")
    if state == "enabled":
        return None  # Terms may accompany enabled rows; this is not an acceptance flag.
    if state == "disabled":
        return "Disabled by Copilot account policy"
    if state == "unconfigured":
        return "Not configured for this Copilot account"
    return "Copilot account policy does not confirm availability"


def _model_hidden(row: Mapping[str, Any]) -> bool:
    status = _mapping(row.get("status"))
    return (
        row.get("pickerVisible") is False or status.get("pickerVisible") is False
        or row.get("internalOnly") is True or row.get("integratorOnly") is True
        or row.get("utilityOnly") is True or row.get("utility") is True
        or "(internal only)" in str(row.get("name", "")).casefold()
    )


def _tier_status(row: Mapping[str, Any]) -> tuple[str | None, bool]:
    status = _mapping(row.get("status"))
    if _model_hidden(row):
        return "Hidden by the Copilot catalog", True
    if reason := _policy_reason(row):
        return reason, False
    if status.get("enabled") is not True:
        return "Tier is not enabled for this Copilot account", False
    return None, False


def normalize_catalog(raw: Mapping[str, Any]) -> Catalog:
    """Normalize the raw models.list result without dropping policy or billing metadata."""
    model_rows = raw.get("models")
    if not isinstance(model_rows, (list, tuple)):
        raise ValueError("Copilot SDK did not return a model catalog")
    models = _by_id(model_rows)
    auto = _mapping(raw.get("auto"))
    tiers = _by_id(_rows(auto.get("tiers")))
    default_tier = auto.get("defaultTier")
    if not isinstance(default_tier, str):
        default_tier = None
    default = tiers.get(default_tier) if default_tier is not None else None
    entries = {}
    for key, row in models.items():
        if key.startswith((_FUSION_TIER_PREFIX, _LEGACY_TIER_PREFIX)):
            continue  # Reserved provider picker IDs; only tier metadata can define them.
        hidden = _model_hidden(row)
        reason = "Hidden by the Copilot catalog" if hidden else _policy_reason(row)
        if key == "auto" and auto and reason is None:
            reason, hidden = _tier_status(default) if default else ("Default Copilot Auto tier is unavailable", False)
        entries[key] = CatalogEntry(key, reason, hidden, source=row)

    # Account-level model policy also applies to the Fusion aliases.
    auto_row = models.get("auto", {})
    fusion_row = models.get("fusion", {})
    base_hidden = _model_hidden(auto_row) or _model_hidden(fusion_row)
    base_reason = (
        "Hidden by the Copilot catalog" if base_hidden
        else _policy_reason(auto_row) or _policy_reason(fusion_row)
    )
    default_native = default.get("fusionTier") if default is not None else None
    if default is not None and isinstance(default_native, str) and default_native:
        reason, hidden = _tier_status(default)
        entries["fusion"] = CatalogEntry("fusion", base_reason or reason, base_hidden or hidden, default_native, default)
    elif "fusion" in entries:
        entries["fusion"] = CatalogEntry("fusion", base_reason or "Default Copilot Fusion tier is unavailable", base_hidden)
    for row in tiers.values():
        tier = row.get("fusionTier")
        if isinstance(tier, str) and tier:
            key = _tier_model_id(tier)
            reason, hidden = _tier_status(row)
            if previous := entries.get(key):
                reason = previous.unavailable_reason or reason or "Ambiguous Fusion tier in the Copilot catalog"
                hidden = previous.hidden or hidden
            entries[key] = CatalogEntry("fusion", base_reason or reason, base_hidden or hidden, tier, row)
    if isinstance(default_native, str) and (explicit := entries.get(_tier_model_id(default_native))) and explicit.unavailable_reason:
        entries["fusion"] = explicit

    return Catalog(MappingProxyType(models), MappingProxyType(tiers), default_tier, MappingProxyType(entries))


_TTL = 60.0
_CACHE_LIMIT = 16
_cache: dict[bytes, tuple[float, Catalog]] = {}
_lock = Lock()
# The latest in-flight fetch per token: the only one that may publish to
# either cache, and the future its ordinary misses join (on its own loop).
_refreshes: dict[bytes, asyncio.Future] = {}
# Per-model vision flags from every catalog this process has loaded. Unlike
# the access cache they don't expire: they're model properties, used only to
# advertise capability to Hermes; each request still checks the live catalog.
_vision: dict[str, bool] = {}


def _token_key(token: str) -> bytes:
    return sha256(token.encode()).digest()


def invalidate_catalog_cache() -> None:
    with _lock:
        _cache.clear()
        _vision.clear()
        _refreshes.clear()


def known_vision(model: str) -> bool | None:
    """Last loaded catalog's vision flag for a fixed model; None when unknown."""
    with _lock:
        return _vision.get(normalize_model_id(model))


def cached_models(token: str) -> Catalog | None:
    """Observe a fresh catalog without starting the runtime or resolving auth."""
    if not token:
        return None
    with _lock:
        item = _cache.get(_token_key(token))
        return item[1] if item and item[0] > monotonic() else None


def _finish_refresh(key: bytes, ticket: asyncio.Future, catalog: Catalog | None) -> None:
    with _lock:
        if _refreshes.get(key) is not ticket:
            return  # Superseded for this token, or globally invalidated.
        del _refreshes[key]
        if catalog is None:
            return  # Failed or cancelled: retire the ticket without publishing.
        _cache.pop(key, None)
        _cache[key] = (monotonic() + _TTL, catalog)
        while len(_cache) > _CACHE_LIMIT:
            del _cache[next(iter(_cache))]
        for model, entry in catalog.entries.items():
            if entry.fusion_tier is None and not is_fusion_model(model) and entry.supports_vision is not None:
                _vision[model] = entry.supports_vision


async def _fetch(adapter: Any, token: str, key: bytes, ticket: asyncio.Future) -> Catalog:
    """Run one fetch in the caller's task and settle *ticket* for its joiners."""
    catalog = None
    try:
        catalog = normalize_catalog(await adapter.list_models(token))
        return catalog
    except Exception as exc:
        ticket.set_exception(exc)
        ticket.exception()  # Joiners re-raise it; with none, don't log it as never retrieved.
        raise
    finally:
        _finish_refresh(key, ticket, catalog)
        if catalog is not None:
            ticket.set_result(catalog)
        elif not ticket.done():
            ticket.cancel()  # The owner was cancelled: joiners retry rather than wait forever.


async def get_models(adapter: Any, token: str, *, force_refresh: bool = False) -> Catalog:
    """Call inside the SDK manager operation; never serve stale data on a failed refresh.

    An ordinary miss joins the token's in-flight fetch; a forced refresh, or
    the first miss after invalidation, starts a new one that supersedes it.
    """
    if not token:
        raise ValueError("Copilot SDK catalog requires a GitHub token")
    key = _token_key(token)
    loop = asyncio.get_running_loop()
    while True:
        with _lock:
            if force_refresh:
                _cache.pop(key, None)
            elif (item := _cache.get(key)) and item[0] > monotonic():
                return item[1]
            inflight = None if force_refresh else _refreshes.get(key)
            if inflight is None or not inflight.get_loop().is_running():
                # Nothing to join, or its loop stopped mid-fetch: a new generation.
                _refreshes[key] = ticket = loop.create_future()
                break
        if inflight.get_loop() is not loop:
            # A future can't be awaited across loops: fetch for this caller
            # only, leaving the other loop's fetch to publish.
            return normalize_catalog(await adapter.list_models(token))
        try:
            # Shielded: a cancelled joiner must not cancel the others' fetch.
            return await asyncio.shield(inflight)
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if not inflight.cancelled() or (task is not None and task.cancelling()):
                raise
            # Only the owner was cancelled: join or start a newer fetch.
    return await _fetch(adapter, token, key, ticket)
