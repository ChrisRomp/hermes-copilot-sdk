"""Register the standalone Copilot SDK provider through Hermes discovery."""

import logging

logger = logging.getLogger(__name__)


def _register() -> bool:
    from providers import register_provider
    from providers.base import ProviderProfile

    required = (
        "create_client", "get_usage_cost", "resolve_api_key_secret",
        "picker_catalog", "model_setup_flow", "live_context_length",
        "setup_reasoning_efforts", "supports_streaming",
    )
    missing = [name for name in required if not hasattr(ProviderProfile, name)]
    if missing:
        logger.warning("copilot-sdk is inactive: Hermes lacks provider hooks: %s", ", ".join(missing))
        return False

    from .copilot_sdk.profile import profile

    register_provider(profile)
    return True


# Pytest can also import this file as a bare module during collection.
ACTIVE = _register() if __package__ else False
