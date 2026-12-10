"""Hermes hooks for the opt-in Copilot SDK transport."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from threading import get_ident
from typing import Any

from providers.base import ProviderProfile

from . import auth
from .auth import BASE_URL, NAME
from .catalog import (
    _DEFAULT_CONTEXT_WINDOW, Catalog, cached_models, get_models, invalidate_catalog_cache,
    is_fusion_model, is_fusion_tier_model, known_vision, normalize_model_id,
)
from .redact import redact


def _classify(error, **kwargs):
    from .errors import classify

    return classify(error, **kwargs)

logger = logging.getLogger(__name__)


def _load_catalog(api_key: str | None = None, *, refresh: bool = False, timeout: float = 8.0) -> Catalog | None:
    try:
        key = api_key or auth.catalog_key()
        if not key:
            return None
        binding = auth.CredentialBinding(key)
        credential = binding.resolve()
        token = credential.token
        if not refresh and (cached := cached_models(token)) is not None:
            return cached
        from .runtime import manager

        async def operation(adapter):
            return await get_models(adapter, token, force_refresh=refresh)

        future = manager.submit(operation)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            future.cancel()
            raise
        except Exception as exc:
            from .errors import map_error
            raise binding.rejected(credential, map_error(exc)) from None
    except Exception as exc:
        # Do not print SDK exception text: it can contain private account data.
        logger.debug("Copilot SDK catalog failed (%s)", type(exc).__name__)
        return None


def _picker_catalog(force_refresh: bool) -> list[str]:
    # A profile-local SDK login or explicit token opts into discovery, even
    # when another provider is the saved default. No credential, no SDK start.
    catalog = _load_catalog(refresh=force_refresh)
    return catalog.picker_ids() if catalog is not None else []


def _setup_reasoning_efforts(model: str) -> tuple[str, ...]:
    if is_fusion_model(model):
        return ()  # An empty tuple skips setup; None would allow a fallback.
    try:
        entry = _cached_entry(model, auth.catalog_key())
    except Exception:
        return ()
    return entry.reasoning_efforts if entry else ()


def _cached_entry(model: str, api_key: str):
    catalog = cached_models(api_key)
    entry = catalog.entry(model) if catalog else None
    return entry if entry and entry.unavailable_reason is None else None


def _setup_flow(config: Any, current_model: str, args: Any) -> Any:
    from hermes_cli.auth_model_picker import _prompt_model_selection
    from hermes_cli.model_setup import note_setup_failure, persist_model_selection

    try:
        if auth.interactive() and not auth.account_status()["logged_in"]:
            # An opted-in headless token stands in for sign-in, as it does at inference.
            if auth.rows() or not auth.fallback_secret()[0]:
                auth.login_cli()
        token = auth.catalog_key()
        if not token:
            raise RuntimeError(auth.SIGN_IN if auth.client_id(config) else auth.NOT_CONFIGURED)
    except Exception as exc:
        from hermes_cli.auth_constants import AuthError
        from .device import DeviceError
        if isinstance(exc, (AuthError, DeviceError)) or type(exc) is RuntimeError:
            print(f"Could not sign in to Copilot SDK: {redact(exc, 300)}")
        else:
            print("Could not resolve Copilot SDK credentials. " + auth.SIGN_IN)
        note_setup_failure("auth")
        return None
    # Explicit setup is allowed to start the runtime and must refresh account policy.
    catalog = _load_catalog(token, refresh=True, timeout=60.0)
    if catalog is None:
        if auth.rows() and not auth.account_status()["logged_in"]:
            print(auth.SIGN_IN)
        else:
            print("Couldn't load the GitHub Copilot SDK model catalog. Check the SDK installation and GitHub login.")
        note_setup_failure("no_models")
        return None
    visible = catalog.picker_ids()
    selectable = set(catalog.selectable_ids())
    unavailable = {
        key: entry.unavailable_reason for key, entry in catalog.entries.items()
        if not entry.hidden and entry.unavailable_reason is not None
    }
    if not selectable:
        print("No Copilot SDK models are available for this account.")
        for key, reason in unavailable.items():
            print(f"  {key}: {reason}")
        note_setup_failure("no_models")
        return None
    notes = dict(unavailable)
    for key in visible:
        entry = catalog.entries[key]
        details = []
        if label := catalog.fusion_label(key):
            details.append(f"Default {label} tier: {entry.tier_name}" if key == "fusion" else label)
        if entry.context_length is not None:
            details.append(f"{entry.context_length:,} context")
        if entry.supports_vision:
            details.append("vision")
        if details:
            notes[key] = " · ".join(details)
    selected = _prompt_model_selection(
        visible, current_model=normalize_model_id(current_model) if current_model else current_model,
        unavailable_models=list(unavailable),
        unavailable_message="Unavailable for this Copilot account", notes=notes,
    )
    # The core picker also allows manual input. Don't persist an unknown/blocked ID.
    if not selected:
        print("No change.")
        return None
    selected = normalize_model_id(selected)
    if selected not in selectable:
        print(unavailable.get(selected, "Not available in this Copilot account's model catalog."))
        return None
    saved = persist_model_selection(selected, NAME, base_url=BASE_URL, api_mode="chat_completions")
    print(f"Default model set to: {selected} (via GitHub Copilot SDK)")
    if catalog.entries[selected].fusion_tier:
        print("The Fusion tier takes effect after its first successful turn.")
    return saved


def _field(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, Mapping) else getattr(value, key, None)


class CopilotSdkProfile(ProviderProfile):
    def normalize_model_id(self, model: str, *, api_key: str = "") -> str | None:
        canonical = normalize_model_id(model)
        return canonical if canonical != model else None

    def build_extra_body(self, *, session_id=None, **context):
        # Built on the conversation thread, before Hermes moves .create()
        # to its request worker. This private field never reaches the SDK.
        body = {"_copilot_sdk": {"session_id": session_id, "owner_tid": get_ident()}} if session_id else {}
        reasoning = context.get("reasoning_config")
        if isinstance(reasoning, Mapping) and reasoning.get("enabled", True) and isinstance(reasoning.get("effort"), str):
            body["reasoning_effort"] = reasoning["effort"]
        return body

    def create_client(self, **client_kwargs: Any) -> Any:
        from .facade import LazyFacade

        return LazyFacade(**client_kwargs)

    def api_mode_for_model(self, model: str, *, api_key: str | None = None) -> str:
        # The facade always speaks the Chat Completions shape, even when the
        # SDK chooses a different upstream transport for the selected model.
        return self.api_mode

    def resolve_api_key_secret(self) -> tuple[str, str]:
        from hermes_cli.auth_constants import AuthError
        entries = auth.rows()
        if entries:
            entry = min(auth.usable_native_rows(entries), key=lambda row: row.priority, default=None)
            if entry is not None:
                # Status only consumes the source and presence. Actual SDK
                # callers still bind/revalidate the exact row and refresh as needed.
                return entry.access_token, f"credential_pool:{NAME}"
            raise AuthError("No usable Copilot SDK device login. " + auth.SIGN_IN, provider=NAME)
        token, source = auth.fallback_secret()
        if not token:
            raise AuthError(self.missing_credentials_hint(), provider=NAME, code="missing_api_key")
        return token, source

    def seed_pool_credentials(self, **kwargs):
        # Explicit fallbacks are never seeded or persisted as pool credentials.
        return []

    def prepare_pool_entry(self, entry, api_key):
        # Core normally allows a read-only global-root pool fallback. Our
        # device grants belong only to the selected profile.
        if not any(row.id == entry.id and row.access_token == api_key for row in auth.rows()):
            return ""
        return api_key

    def missing_credentials_hint(self) -> str:
        return auth.signed_out_message()

    def fetch_models(self, *, api_key=None, base_url=None, timeout=8.0) -> list[str] | None:
        if base_url and base_url.rstrip("/") != BASE_URL:
            return None
        catalog = _load_catalog(api_key, timeout=timeout)
        # For callers asking for valid model IDs, not the menu projection.
        return catalog.selectable_ids() if catalog is not None else None

    def invalidate_catalog_cache(self) -> None:
        invalidate_catalog_cache()

    def live_context_length(self, model: str, *, api_key: str = "", base_url: str = "") -> int | None:
        if base_url and base_url.rstrip("/") != BASE_URL:
            return None
        # Cold metadata lookup is allowed for an explicitly credentialed SDK
        # route. Metadata-only background checks must not start the SDK.
        catalog = _load_catalog(api_key) if api_key else None
        if catalog is not None:
            return catalog.context_length(model)
        # Fusion tiers never advertise a window (SDK 2.0.9), so a loaded
        # catalog would answer the default anyway. Say so without loading it,
        # rather than letting Hermes fall back to its own 256K guess.
        return _DEFAULT_CONTEXT_WINDOW if is_fusion_tier_model(model) else None

    def fetch_account_usage(self, *, base_url: str | None = None, api_key: str | None = None):
        from .account_usage import fetch

        return fetch(base_url=base_url, api_key=api_key)

    def get_usage_cost(self, model: str, usage: Any) -> Any:
        from agent.usage_pricing import CostResult

        cost = _field(usage, "copilot_cost")
        if cost is None:
            cost = _field(_field(usage, "raw_usage"), "copilot_cost")
        if isinstance(cost, CostResult):
            return cost
        if isinstance(cost, Mapping):
            fields = dict(cost)
            try:
                amount = fields.get("amount_usd")
                if amount is not None:
                    parsed = Decimal(str(amount))
                    if not parsed.is_finite() or parsed < 0:
                        return None
                    fields["amount_usd"] = parsed
                return CostResult(**fields)
            except (TypeError, InvalidOperation):
                return None
        return None


# Fusion tiers whose routes were live-verified to read an attached image
# (docs/DESIGN.md#image-input). The catalog has no vision flag for Fusion rows,
# so other tiers and the legacy Auto ID stay unknown: Hermes's text path.
_VISION_FUSION_TIERS = frozenset({"standard", "high", "max"})


def _fusion_vision(model: str) -> bool:
    model = normalize_model_id(model)
    if model == "fusion":  # the account's default tier
        return True
    return model.startswith("fusion-") and model.removeprefix("fusion-") in _VISION_FUSION_TIERS


class _ModelCapabilities(dict):
    def get(self, model: str, default=None):
        # Hermes v0.23.2 uses exact-ID .get() lookups, even when the picker
        # inventory came from disk and this process never loaded the catalog.
        if is_fusion_model(model):
            if _fusion_vision(model):
                return {"supports_reasoning": False, "supports_vision": True}
            return {"supports_reasoning": False}
        # Hot path (image routing, badges): never load the catalog here. Until
        # this process has loaded one the model stays unknown (text path).
        vision = known_vision(model)
        if vision is not None:
            return {"supports_vision": vision}
        return super().get(model, default)


profile = CopilotSdkProfile(
    name=NAME, display_name="GitHub Copilot (SDK)",
    description="Official GitHub Copilot SDK (experimental local provider)",
    api_mode="chat_completions", auth_type="oauth_device_code", base_url=BASE_URL,
    # Route the synthetic URL to live_context_length instead of the generic
    # HTTP /models and Ollama probes. It is not a credential-routing host.
    metadata_hostnames=("runtime",),
    # The v0.23.2 runtime ladder supports pool first, then custom secret
    # resolution only via its registry's api_key fallback, and core keeps no
    # api_key row without an env var. Only the headless variable is declared:
    # core may read it on its own (per-turn .env refresh), so the facade and
    # quota paths accept it only with copilot_sdk.allow_headless_token: true.
    # ambient_credentials keeps it out of provider auto-detection and the
    # auxiliary fallback chain. Auth UI uses hooks.
    registry_auth_type="api_key", ambient_credentials=True, env_vars=(auth.HEADLESS_ENV,),
    auth_handler=auth.auth_handler, refresh_credential=auth.refresh_credential,
    account_card={"name": "GitHub Copilot (SDK)", "flow": "device_code"},
    account_status=auth.account_status, start_device_login=auth.start_device_login,
    poll_device_login=auth.poll_device_login, save_device_login=auth.save_device_login,
    supports_streaming=True, supports_health_check=False, supports_model_listing=True,
    model_capabilities=_ModelCapabilities(),
    # Tool results carry images as binaryResultsForLlm on live hand-back
    # (docs/DESIGN.md#image-input). Hermes still sends them only to models
    # whose per-model capability lookup says vision; others get text.
    supports_vision_tool_messages=True,
    picker_catalog=_picker_catalog, model_setup_flow=_setup_flow,
    setup_reasoning_efforts=_setup_reasoning_efforts, classify_api_error=_classify,
)
