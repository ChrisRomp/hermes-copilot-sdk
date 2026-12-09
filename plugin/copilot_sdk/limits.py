"""Per-turn timing limits (docs/DESIGN.md#progress-and-timeouts)."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math

log = logging.getLogger(__name__)

# Longest stretch with nothing from the runtime, no event and no answer to the
# liveness pings sent during silence, before a turn is cancelled as hung.
# Silence alone never ends a turn while the runtime answers its pings. Several
# ping intervals fit inside it, so one lost ping doesn't fail a turn, and it
# stays below Hermes's smallest implicit stale-stream timeout (180 s) so the
# plugin's own, specific error wins that race.
IDLE_DEFAULT = 150.0
# Absolute bound on one SDK turn however busy or quiet it is (a Fusion cascade with
# judge and repair over a large context can legitimately run for minutes).
CAP_DEFAULT = 1200.0
# Outer (facade and stream) guards sit this far above the SDK's own limits, so
# the SDK's abort-and-settle path finishes and its error is the one reported.
OUTER_MARGIN = 60.0
IDLE_KEY = "turn_idle_timeout_seconds"
CAP_KEY = "turn_timeout_seconds"


@dataclass(frozen=True)
class TurnLimits:
    idle: float = IDLE_DEFAULT
    cap: float = CAP_DEFAULT


def _seconds(block, key, default):
    value = block.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        log.warning("Ignoring invalid copilot_sdk.%s (must be a positive number); using %.0fs", key, default)
        return default
    return float(value)


def turn_limits(config=None) -> TurnLimits:
    """``copilot_sdk.turn_idle_timeout_seconds`` and ``copilot_sdk.turn_timeout_seconds``."""
    from .auth import settings

    block = settings(config)
    return TurnLimits(_seconds(block, IDLE_KEY, IDLE_DEFAULT), _seconds(block, CAP_KEY, CAP_DEFAULT))
