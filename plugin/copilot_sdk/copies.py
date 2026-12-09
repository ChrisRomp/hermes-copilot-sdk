"""Other loaded copies of this plugin in the process (docs/DESIGN.md#upgrades-restart-the-gateway).

Hermes's plugin hot reload imports a new copy of the plugin beside the old
one; clients built before the reload keep the old copy's runtime. Copies never
hand a session to each other: an upgrade means a gateway restart. This module
only lets a copy *see* the others, so it never touches a Hermes session another
copy holds (the request fails with the retryable ``copilot_session_held``) and
never starts its runtime beside an older or different copy that still holds
sessions of the same Hermes home (``copilot_restart_required``).

A copy is found through its runtime manager's loop thread (named
``copilot-sdk``, target ``RuntimeManager._serve``), which every version of the
plugin has, so an older copy is seen even if it predates this module. Nothing
here imports the SDK or calls into another copy's loop: it reads a snapshot.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys
import threading
from types import ModuleType

_MARK = "_hermes_copilot_sdk"


def _build() -> str:
    """This copy's identity: the plugin version and a digest of its code."""
    root = Path(__file__).resolve().parent
    manifest = root.parent / "plugin.yaml"
    match = re.search(r"(?m)^version:\s*(\S+)", manifest.read_text()) if manifest.is_file() else None
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return f"{match.group(1) if match else 'unknown'}+{digest.hexdigest()[:12]}"


BUILD = _build()


def admission() -> threading.Lock:
    """The process-wide lock every copy (this version on) holds while it
    checks the other copies and admits a Hermes session, so two copies can't
    both admit one. Kept in a synthetic ``sys.modules`` entry, the
    process-level marker a reload doesn't replace."""
    marker = sys.modules.get(_MARK)
    if marker is None:
        candidate = ModuleType(_MARK)
        vars(candidate).update(lock=threading.Lock())
        # setdefault is atomic under the GIL: racing copies get one marker.
        marker = sys.modules.setdefault(_MARK, candidate)
    return marker.lock


def others():
    """Running runtime managers of other loaded copies of this plugin."""
    from .runtime import RuntimeManager

    for thread in threading.enumerate():
        target = getattr(thread, "_target", None)
        manager = getattr(target, "__self__", None)
        kind = type(manager)
        if (thread.name == "copilot-sdk" and getattr(target, "__name__", None) == "_serve"
                and kind is not RuntimeManager and kind.__name__ == "RuntimeManager"):
            yield manager


def held(manager) -> set:
    """The Hermes session keys ``(home, session_id)`` another copy's manager
    holds: a request admitted or running, a tool pause (live or suspended),
    cleanup still settling, a Fusion empty-stop ledger."""
    method = getattr(manager, "held_keys", None)
    if callable(method):
        return set(method())
    # A copy from before held_keys: its registry's sessions that are running
    # or paused on Hermes's tools.
    keys = set()
    registry = getattr(getattr(manager, "_adapter", None), "registry", None)
    for key, state in list(getattr(registry, "sessions", {}).items()):
        if getattr(state, "busy", False) or getattr(state, "pending", None):
            keys.add(key)
    return keys


def held_elsewhere(key) -> bool:
    """Does another loaded copy hold Hermes session *key*?"""
    return any(key in held(manager) for manager in others())


def upgrade_pending(home: str) -> bool:
    """Does an older or different copy of this plugin still hold sessions of
    Hermes home *home*? Then this copy must not start its runtime: a gateway
    restart finishes the upgrade."""
    return any(getattr(manager, "build", None) != BUILD and any(key[0] == home for key in held(manager))
               for manager in others())
