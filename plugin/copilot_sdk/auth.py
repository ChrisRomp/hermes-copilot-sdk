"""Hermes provider authentication; native grants live only in its profile pool."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
from hmac import compare_digest
import logging
import sys
import time
from typing import Any
from uuid import uuid4

from . import device

NAME = "copilot-sdk"
BASE_URL = "copilot-sdk://runtime"
CLIENT_ENV = "COPILOT_SDK_OAUTH_CLIENT_ID"
CLIENT_ENVS = ("COPILOT_SDK_CLIENT_ID", CLIENT_ENV)
# Built-in public GitHub App used for device sign-in. Override it with
# copilot_sdk.oauth_client_id or COPILOT_SDK_CLIENT_ID to use your own app.
PLACEHOLDER_CLIENT_ID = "REPLACE_WITH_PUBLIC_CLIENT_ID"
DEFAULT_CLIENT_ID = "Iv23ctnIT510aelITTn0"  # public GitHub App; not a secret
HEADLESS_ENV = "COPILOT_GITHUB_TOKEN"
MIN_TTL = 65 * 60
NOT_CONFIGURED = ("GitHub device sign-in is not configured: this build has no built-in client ID. "
                  f"Set copilot_sdk.oauth_client_id, COPILOT_SDK_CLIENT_ID or {CLIENT_ENV} "
                  "to the Client ID of your GitHub App or OAuth App (see docs/INSTALL.md).")
SIGN_IN = "Sign in with `hermes auth add copilot-sdk`."
HEADLESS_OFF = (f"{HEADLESS_ENV} is ignored because copilot_sdk.allow_headless_token is not true. "
                f"{SIGN_IN} Or set that option to use the token for unattended runs.")
NOT_OPTED_IN = ("Copilot SDK uses only this profile's sign-in unless copilot_sdk.allow_headless_token "
                f"is true. {SIGN_IN}")
_NATIVE_PREFIXES = ("ghu_", "gho_")
log = logging.getLogger(__name__)


def settings(config=None):
    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    block = config.get("copilot_sdk")
    return block if isinstance(block, dict) else {}


def _clean_client_id(value):
    value = value.strip() if isinstance(value, str) else ""
    return "" if value.lower() in ("", "none") or value == PLACEHOLDER_CLIENT_ID else value


def client_id(config=None):
    """Env override, then config, then the built-in app; ``none`` disables the built-in."""
    from agent.secret_scope import get_secret
    for name in CLIENT_ENVS:
        if value := (get_secret(name) or "").strip():
            return _clean_client_id(value)
    value = settings(config).get("oauth_client_id")
    if isinstance(value, str) and value.strip():
        return _clean_client_id(value)
    return _clean_client_id(DEFAULT_CLIENT_ID)


def headless_allowed(config=None):
    return settings(config).get("allow_headless_token") is True


def fallback_secret():
    """The only non-native credential: the headless token, and only with the opt-in."""
    from agent.secret_scope import get_secret
    if not headless_allowed():
        return "", HEADLESS_ENV
    return (get_secret(HEADLESS_ENV) or "").strip(), HEADLESS_ENV


def ambient_tokens():
    """Raw env/.env tokens Hermes core may hand the facade as its api_key.

    Core resolves the registry's api_key env var with
    ``agent.credential_pool.get_env_prefer_dotenv``: the active profile's
    ``.env`` value first, else this profile's scoped secret (its per-turn
    credential refresh and client setup both do). Either one can arrive here,
    so both count, and a shell value that differs from the file is still
    ambient. Read without the headless opt-in and only to recognize keys that
    never came from the pool: they never authorize (see fallback_secret)."""
    from agent.credential_pool import get_env_prefer_dotenv
    from agent.secret_scope import get_secret
    found = ((get_secret(HEADLESS_ENV) or "").strip(), (get_env_prefer_dotenv(HEADLESS_ENV) or "").strip())
    return {token for token in found if token}


def signed_out_message():
    if not headless_allowed() and ambient_tokens():
        return HEADLESS_OFF
    return SIGN_IN if client_id() else NOT_CONFIGURED


def explicit_token(api_key):
    """``(token, None)`` or ``("", reason)`` for a profile without native rows.

    Hermes core can hand the plugin a key it read itself (its per-turn .env
    refresh over the registry env var, or explicit config). A ``ghu_``/``gho_``
    key that is not the headless token is a removed device login. Without the
    headless opt-in no other key is usable either.
    """
    if api_key and api_key.startswith(_NATIVE_PREFIXES) and api_key not in ambient_tokens():
        return "", "Copilot SDK device login is no longer present. " + SIGN_IN
    if not headless_allowed():
        return "", NOT_OPTED_IN if api_key and api_key not in ambient_tokens() else signed_out_message()
    token = api_key or fallback_secret()[0]
    return (token, None) if token else ("", signed_out_message())


def rows():
    # Do not adopt the core registry's global-root fallback for native grants.
    from agent.credential_pool import PooledCredential
    from hermes_cli.auth import _load_auth_store
    records = (_load_auth_store().get("credential_pool") or {}).get(NAME) or []
    return [PooledCredential.from_dict(NAME, row) for row in records]


def start_device_login() -> dict[str, Any]:
    if not (app := client_id()):
        raise RuntimeError(NOT_CONFIGURED)
    mark = time.monotonic()
    state = device.start(app)
    state["deadline"] = mark + state["expires_in"]
    return dict(user_code=state["user_code"], verification_url=state["verification_uri"],
                expires_in=state["expires_in"], interval=state["interval"], state=state)


def poll_device_login(state) -> dict[str, Any]:
    expiry = {"status": "expired", "message": "The GitHub device code expired. Start sign-in again."}
    if time.monotonic() >= state["deadline"]:
        return expiry
    try:
        grant = device.poll(state)
    except device.DeviceError as exc:
        return {"status": {"access_denied": "denied", "expired_token": "expired"}.get(exc.code, "error"),
                "message": str(exc)}
    if time.monotonic() >= state["deadline"]:
        return expiry
    if grant is None:
        return {"status": "pending", "interval": state["interval"]}
    return {"status": "approved", "credential": grant}


def save_device_login(grant):
    from agent.credential_pool import PooledCredential
    from hermes_cli.auth import _auth_store_lock, write_credential_pool
    with _auth_store_lock():
        if grant["client_id"] != client_id():
            raise RuntimeError("The GitHub app configuration changed during sign-in. Start sign-in again.")
        stable_id = f"github-{grant['user_id']}"
        existing = rows()
        previous = next((row for row in existing if row.id == stable_id), None)
        entry = PooledCredential(
            provider=NAME, id=stable_id, source=f"manual:device_code:{stable_id}",
            label=grant["login"], auth_type="oauth", base_url=BASE_URL,
            priority=previous.priority if previous else max((row.priority for row in existing), default=-1) + 1,
            access_token=grant["access_token"], refresh_token=grant["refresh_token"],
            expires_at_ms=expiry * 1000 if (expiry := grant["expires_at"]) is not None else None,
            extra={"grant_id": uuid4().hex,
                   **{key: grant[key] for key in ("user_id", "client_id", "refresh_expires_at")}},
        )
        write_credential_pool(NAME, [entry.to_dict()], status_cleared_ids=[stable_id])


def refresh_credential(entry):
    from hermes_cli.auth_constants import AuthError
    if not any(row.id == entry.id and row.refresh_token == entry.refresh_token
               and row.extra.get("grant_id") == entry.extra.get("grant_id") for row in rows()):
        raise AuthError("The GitHub device login does not belong to this profile or was removed.", provider=NAME)
    app = client_id()
    if not app or app != entry.extra.get("client_id"):
        raise AuthError("GitHub app client ID is missing or changed. " + SIGN_IN,
                        provider=NAME, relogin_required=True)
    if not entry.refresh_token:
        raise AuthError(SIGN_IN, provider=NAME, relogin_required=True)
    if (entry.extra.get("refresh_expires_at") or 0) <= time.time():
        raise AuthError("GitHub refresh token expired. " + SIGN_IN, provider=NAME, relogin_required=True)
    try:
        grant = device.refresh(app, entry.refresh_token)
    except device.DeviceError as exc:
        raise AuthError(str(exc), provider=NAME, code=exc.code,
                        relogin_required=exc.code in {"bad_refresh_token", "expired_token"}) from None
    grant["expires_at_ms"] = grant.pop("expires_at") * 1000
    # Core merges non-field keys into the row's extra. Hermes may still hand a
    # session the replaced token (core caches an agent's api_key), so remember
    # it: a binding with a prior token of this grant still finds its row.
    grant[_HISTORY] = _token_history(entry)
    return grant


# Digests of the tokens a grant replaced, each tagged with its grant_id: a
# re-sign-in writes a new grant_id and no history, so only a refresh of the
# same sign-in matches. 32 refreshes span over a week of ~7 h GitHub tokens.
_HISTORY = "prior_token_digests"
_HISTORY_LIMIT = 32


def _token_tag(grant, token):
    return f"{grant}:{_digest(token)}"


def _token_history(entry):
    grant = entry.extra.get("grant_id")
    if not grant or not entry.access_token:
        return []
    prior = [tag for tag in entry.extra.get(_HISTORY) or () if isinstance(tag, str) and tag.startswith(f"{grant}:")]
    return [*prior, _token_tag(grant, entry.access_token)][-_HISTORY_LIMIT:]


def owns_token(row, key):
    """True when *key* is this row's token, or one its own grant replaced."""
    if not key or not row.access_token:
        return False
    if compare_digest(_digest(row.access_token), _digest(key)):
        return True
    grant = row.extra.get("grant_id")
    if not grant:
        return False
    tag = _token_tag(grant, key)
    return any(compare_digest(tag, prior) for prior in row.extra.get(_HISTORY) or () if isinstance(prior, str))


def _non_expiring(row):
    return (row.access_token or "").startswith("gho_") and row.expires_at_ms is None and not row.refresh_token


def usable_native_rows(entries):
    """Local evidence only: a current grant with SDK lifetime, or one we can refresh."""
    app, now = client_id(), time.time()
    return [row for row in entries if app and row.last_status != "dead" and row.extra.get("client_id") == app
            and (row.access_token or "").startswith(_NATIVE_PREFIXES)
            and (_non_expiring(row) or (row.expires_at_ms or 0) > (now + MIN_TTL + 1) * 1000
                 or row.refresh_token and (row.extra.get("refresh_expires_at") or 0) > now)]


def account_status():
    entries = rows()
    eligible = usable_native_rows(entries)
    active = min(eligible, key=lambda row: row.priority, default=None)
    if active is not None:
        return {"logged_in": True, "source": "device_code", "source_label": active.label,
                "expires_at": datetime.fromtimestamp(active.expires_at_ms / 1000, timezone.utc).isoformat()
                if active.expires_at_ms else None, "has_refresh_token": bool(active.refresh_token),
                "accounts": [{"id": row.id, "login": row.label} for row in eligible]}
    if not entries and (token_source := fallback_secret())[0]:
        return {"logged_in": False, "source": "explicit_token", "source_label": token_source[1],
                "error": "Using an explicitly configured token, not a device login."}
    if not entries:
        return {"logged_in": False, "error": signed_out_message()}
    return {"logged_in": False, "error": SIGN_IN if client_id() else NOT_CONFIGURED}


def login_cli():
    try:
        login = start_device_login()
        print(f"Open {login['verification_url']} and enter {login['user_code']}. Press Ctrl-C to cancel.")
        interval = login["interval"]
        while True:
            state = login["state"]
            time.sleep(min(interval, max(0, state["deadline"] - time.monotonic())))
            result = poll_device_login(state)
            if result["status"] == "pending":
                interval = result["interval"]
                continue
            if result["status"] != "approved":
                raise RuntimeError(result["message"])
            grant = result["credential"]
            save_device_login(grant)
            print(f"Signed in to GitHub Copilot as {grant['login']}.")
            return
    except KeyboardInterrupt:
        raise RuntimeError("GitHub sign-in cancelled.") from None


def auth_handler(action, args):
    if action == "add":
        login_cli()
    elif action == "status":
        status = account_status()
        print(f"{NAME}: " + (f"logged in as {status['source_label']}" if status["logged_in"] else status["error"]))
    elif action == "logout":
        from hermes_cli.auth import clear_provider_auth
        from .catalog import invalidate_catalog_cache
        cleared = clear_provider_auth(NAME)
        invalidate_catalog_cache()
        print("Removed local Copilot SDK logins." if cleared else "No local Copilot SDK logins to remove.")
    else:
        return False
    return True


def interactive():
    return bool(sys.stdin.isatty() and sys.stdout.isatty())


def _digest(token):
    return sha256(token.encode()).hexdigest()


def grant_of(row):
    """A native row's sign-in identity: (client ID, grant_id), or () if either
    is missing. A refresh keeps it; a re-sign-in keeps the row ID but writes a
    new grant_id."""
    grant = (row.extra.get("client_id"), row.extra.get("grant_id"))
    return grant if all(grant) else ()


@dataclass(frozen=True)
class SessionCredential:
    token: str = field(repr=False)
    account: str
    expires_at_ms: int | None = None
    # (client ID, grant_id) of a native row; () for an explicit token.
    grant: tuple = ()

    @property
    def fingerprint(self):
        return (self.account, self.grant, _digest(self.token))

    def remaining_seconds(self):
        return None if self.expires_at_ms is None else int(self.expires_at_ms / 1000 - time.time())


class CredentialBinding:
    """Resolve a facade's key against exactly one local row, never select a replacement account."""

    def __init__(self, api_key):
        from hermes_cli.auth import _auth_file_path
        self._store = _auth_file_path().resolve()
        self._initial_key = api_key
        self._row_id = None
        self._app = None
        self._grant = None
        self._observed = False
        if isinstance(api_key, str) and api_key:
            self._observe(rows())

    def _observe(self, entries):
        # A prior token of a refreshed row still names that row (owns_token).
        for row in entries:
            if self._initial_key and owns_token(row, self._initial_key):
                self._row_id, self._app = row.id, row.extra.get("client_id")
                self._grant = row.extra.get("grant_id")
                break
        self._observed = bool(entries)

    def _adopt(self, row):
        self._row_id, self._app, self._grant = row.id, row.extra.get("client_id"), row.extra.get("grant_id")

    def _rebind(self, entries):
        """Re-read the pool on an unbound key (env token, or no sign-in yet).

        The profile's own native row always beats an ambient env token or a
        key seen before any sign-in existed. A session already bound to a
        native grant is never moved to another grant (a re-sign-in still
        requires reconnecting that session; new sessions bind fresh).
        """
        live = usable_native_rows(entries)
        key = self._initial_key
        ambient = not key or key in ambient_tokens() or not key.startswith(_NATIVE_PREFIXES)
        if not ambient and self._observed:
            return False  # a native grant observed earlier and since removed
        row = min(live, key=lambda row: row.priority, default=None)
        if row is None:
            return False
        self._adopt(row)
        return True

    def _credential(self, entry):
        # The grant identity is the one this binding is pinned to (resolve
        # checks the row still carries it, also after a refresh).
        grant = (self._app, self._grant)
        return SessionCredential(entry.access_token, entry.id, entry.expires_at_ms, grant if all(grant) else ())

    def rejected(self, credential, error):
        """Retire only the exact non-expiring grant rejected by the SDK."""
        if (not error.credential_rejected or self._row_id is None or credential.account != self._row_id
                or credential.expires_at_ms is not None or not credential.token.startswith("gho_")):
            return error
        from hermes_cli.auth import _auth_file_path, _auth_store_lock, write_credential_pool
        from .errors import CopilotError
        try:
            if _auth_file_path().resolve() == self._store:
                with _auth_store_lock():
                    row = next((row for row in rows() if row.id == self._row_id), None)
                    if (row and _non_expiring(row) and row.last_status != "dead"
                            and row.extra.get("grant_id") == self._grant
                            and row.extra.get("client_id") == self._app == client_id()
                            and row.access_token == credential.token):
                        row = replace(row, last_status="dead", last_status_at=time.time(), last_error_code=401,
                                      last_error_reason="invalid_grant", last_error_message=SIGN_IN)
                        write_credential_pool(NAME, [row.to_dict()])
        except Exception as exc:
            # Keep this request terminal even if the local store cannot be written.
            log.warning("Could not retire rejected Copilot SDK login (%s)", type(exc).__name__)
        return CopilotError("GitHub rejected the Copilot SDK login. " + SIGN_IN,
                            401, "copilot_auth_required", terminal=True)

    def resolve(self):
        from agent.credential_pool import CredentialPool
        from hermes_cli.auth import _auth_file_path, _auth_store_lock
        from .errors import CopilotError

        def fail(message):
            return CopilotError(message, 401, "copilot_auth_required", terminal=True)

        if _auth_file_path().resolve() != self._store:
            raise fail("Copilot SDK credential belongs to another Hermes profile.")
        entries = rows()
        if self._row_id is None and entries:
            key = self._initial_key
            match = next((row for row in entries if owns_token(row, key)), None)
            if match is not None:
                self._adopt(match)
            else:
                self._rebind(entries)
        if self._row_id is None:
            if entries or self._observed:
                raise fail("Copilot SDK credential no longer matches a local sign-in. " + SIGN_IN)
            token, reason = explicit_token(self._initial_key)
            if not token:
                raise fail(reason)
            return SessionCredential(token, "explicit")
        entry = next((row for row in entries if row.id == self._row_id), None)
        app = client_id()
        def usable(row):
            return (row is not None and bool(app) and self._app == app and row.extra.get("client_id") == app
                    and row.extra.get("grant_id") == self._grant and row.last_status != "dead")

        if entry is None or not usable(entry):
            raise fail("Copilot SDK login is no longer usable. " + SIGN_IN)
        credential = self._credential(entry)
        if _non_expiring(entry) or (credential.remaining_seconds() or 0) > MIN_TTL:
            return credential
        # The 0.23.2 pool has a fixed 2m proactive skew. Re-read the exact local
        # row under its auth-store lock before asking core to rotate/persist it.
        with _auth_store_lock(timeout_seconds=20):
            entries = rows()
            entry = next((row for row in entries if row.id == self._row_id), None)
            if entry is None or not usable(entry):
                raise fail("Copilot SDK login was removed or invalidated. " + SIGN_IN)
            credential = self._credential(entry)
            ttl = credential.remaining_seconds()
            if ttl is None or ttl <= MIN_TTL:
                pool = CredentialPool(NAME, entries)
                entry = pool._refresh_entry(entry, force=True)
                if entry is None or not usable(entry):  # a refresh keeps the grant
                    raise fail("Could not refresh this Copilot SDK login. " + SIGN_IN)
                credential = self._credential(entry)
            if (credential.remaining_seconds() or 0) <= MIN_TTL:
                raise fail("GitHub issued a token with too little lifetime for a Copilot SDK session.")
        return credential


def quota_credential(api_key):
    """Read just the selected local credential; never lease, refresh or rotate."""
    entries = rows()
    if not entries:
        # The facade's explicit-token rule: only with the headless opt-in, and a
        # missing device row is never authorization to reuse its stale key.
        token = explicit_token(api_key)[0]
        return (SessionCredential(token, "explicit") if token else None), None

    candidates = [row for row in entries if owns_token(row, api_key)] if api_key else [
        row for row in entries if row.last_status != "dead"
    ]
    # Without a route key (e.g. standalone `hermes usage`) there is no way
    # to predict which row a multi-account pool would lease for inference.
    if len(candidates) != 1:
        return None, None
    row = candidates[0]
    if not row.access_token or row.last_status == "dead" or not (app := client_id()) or row.extra.get("client_id") != app:
        return None, None
    credential = SessionCredential(row.access_token, row.id, row.expires_at_ms, grant_of(row))
    if not _non_expiring(row) and (credential.remaining_seconds() or 0) <= MIN_TTL:
        return None, None
    return credential, row.extra.get("user_id")


def catalog_key():
    """Resolve the current pool account for discovery, without error-driven rotation."""
    entries = rows()
    if not entries:
        return fallback_secret()[0]
    if not usable_native_rows(entries):
        return ""
    # The pick inference would make, without counting it: a counted select
    # persists request_count to auth.json, which Hermes v1.0.x folds into the
    # catalog cache fingerprint, so discovery would invalidate its own cache.
    from agent.credential_pool import load_pool
    from hermes_cli.runtime_provider import choose_pool_key
    picked = choose_pool_key(load_pool(NAME), NAME, mode="choose")
    if picked is None:
        return ""
    return CredentialBinding(picked.api_key).resolve().token
