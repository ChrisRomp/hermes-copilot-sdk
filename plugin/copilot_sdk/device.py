"""GitHub.com device grants for a configured, publisher-owned app.

The caller owns polling cadence, cancellation, local deadlines and persistence.
Device state and token grants are private; only the user code and canonical
verification URL are for display.
"""

import re
from time import time
from typing import Any

import httpx

_DEVICE_URL = "https://github.com/login/device/code"
_TOKEN_URL = "https://github.com/login/oauth/access_token"
_VERIFICATION_URL = "https://github.com/login/device"
_USER_URL = "https://api.github.com/user"
_DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
_TIMEOUT = 10.0

_MESSAGES = {
    "invalid_client_id": "Configure the client ID of your GitHub OAuth App or GitHub App to sign in.",
    "invalid_state": "GitHub sign-in state is invalid. Start sign-in again.",
    "unsafe_verification_uri": "GitHub returned an unexpected device verification URL.",
    "invalid_response": "GitHub returned an invalid sign-in response.",
    "invalid_grant": "GitHub did not return a valid expiring token pair.",
    "invalid_identity": "GitHub did not return a valid account identity.",
    "transport_error": "Could not reach GitHub for authentication.",
    "http_error": "GitHub authentication request failed.",
    "oauth_error": "GitHub rejected the authentication request.",
    "expired_token": "The GitHub device code expired. Start sign-in again.",
    "access_denied": "GitHub sign-in was denied.",
    "bad_refresh_token": "The GitHub refresh token is invalid or expired. Sign in again.",
    "device_flow_disabled": "Enable device flow in your GitHub app registration settings.",
    "incorrect_client_credentials": "GitHub rejected the configured app client ID.",
    "unverified_user_email": "Verify your email address on GitHub before signing in.",
}


class DeviceError(RuntimeError):
    """An authentication failure safe to display, with a stable machine code."""

    def __init__(self, code: str):
        self.code = code if code in _MESSAGES else "oauth_error"
        super().__init__(_MESSAGES[self.code])


def _fail_oauth(error: Any) -> None:
    if error == "token_expired":  # GitHub documents both spellings.
        error = "expired_token"
    if isinstance(error, str) and error in {
        "expired_token", "access_denied", "bad_refresh_token", "device_flow_disabled",
        "incorrect_client_credentials", "unverified_user_email",
    }:
        raise DeviceError(error)
    raise DeviceError("oauth_error")


def _request_json(url: str, *, form: dict[str, str] | None = None,
                  bearer: str | None = None) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    if bearer is not None:
        headers.update({"Accept": "application/vnd.github+json", "Authorization": f"Bearer {bearer}"})
    try:
        response = httpx.request(
            "POST" if form is not None else "GET", url, data=form, headers=headers,
            timeout=_TIMEOUT, follow_redirects=False, trust_env=False,
        )
    except (httpx.RequestError, httpx.InvalidURL):
        pass
    else:
        # OAuth failures can be JSON on either HTTP 200 or a client error.
        # Do not parse redirect bodies or propagate Location, even on GitHub.
        oauth_status = form is not None and response.status_code in (400, 401, 403, 429)
        if not (response.is_success or oauth_status):
            raise DeviceError("http_error")
        try:
            payload = response.json()
        except ValueError:
            pass
        else:
            if oauth_status:
                if not isinstance(payload, dict) or not isinstance(payload.get("error"), str) or not payload["error"]:
                    raise DeviceError("http_error")
            if isinstance(payload, dict):
                return payload
        raise DeviceError("invalid_response")
    # Do not attach exceptions carrying an HTTP request or raw response body.
    raise DeviceError("transport_error")


def _text(value: Any, error: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[!-~]+", value):
        raise DeviceError(error)
    return value


def _seconds(value: Any, error: str) -> int:
    if type(value) is not int or not 0 < value <= 2**31 - 1:
        raise DeviceError(error)
    return value


def _token_grant(payload: dict[str, Any], *, allow_non_expiring: bool = False) -> dict[str, Any]:
    error = "invalid_grant"
    token_type = payload.get("token_type", "bearer")
    if not isinstance(token_type, str) or token_type.lower() != "bearer":
        raise DeviceError(error)
    access = _text(payload.get("access_token"), error)
    if not access.startswith(("gho_", "ghu_")):
        raise DeviceError(error)
    if (allow_non_expiring and access.startswith("gho_")
            and not any(key in payload for key in ("expires_in", "refresh_token", "refresh_token_expires_in"))):
        return {"access_token": access, "refresh_token": None, "expires_at": None, "refresh_expires_at": None}
    refresh_token = _text(payload.get("refresh_token"), error)
    if access == refresh_token:
        raise DeviceError(error)
    now = int(time())
    return {
        "access_token": access,
        "refresh_token": refresh_token,
        "expires_at": now + _seconds(payload.get("expires_in"), error),
        "refresh_expires_at": now + _seconds(payload.get("refresh_token_expires_in"), error),
    }


def start(client_id: str) -> dict[str, Any]:
    """Request a device code and return private state for one sign-in."""
    client_id = _text(client_id, "invalid_client_id")
    # SDK user auth needs no documented OAuth scope; /user returns public ID
    # and login without read:user. Let the registration decide token lifetime.
    payload = _request_json(_DEVICE_URL, form={"client_id": client_id})
    if "error" in payload:
        _fail_oauth(payload["error"])
    # GitHub documents exactly this URL. Never display a returned URL with
    # additional path, query, userinfo or fragment (including prefilled codes).
    if payload.get("verification_uri") != _VERIFICATION_URL:
        raise DeviceError("unsafe_verification_uri")
    error = "invalid_response"
    device_code = _text(payload.get("device_code"), error)
    user_code = _text(payload.get("user_code"), error)
    if not re.fullmatch(r"[A-Z0-9]{4}-[A-Z0-9]{4}", user_code) or user_code == device_code:
        raise DeviceError(error)
    return {
        "client_id": client_id,
        "device_code": device_code,
        "user_code": user_code,
        "verification_uri": _VERIFICATION_URL,
        "interval": _seconds(payload.get("interval"), error),
        "expires_in": _seconds(payload.get("expires_in"), error),
    }


def poll(state: dict[str, Any]) -> dict[str, Any] | None:
    """Poll once; return None for pending and increase state interval on slow_down.

    A successful grant adds client_id, user_id (stable GitHub ID), and login
    (display only) to the token grant. Expiries are Unix seconds or None.
    """
    if not isinstance(state, dict):
        raise DeviceError("invalid_state")
    client_id = _text(state.get("client_id"), "invalid_state")
    device_code = _text(state.get("device_code"), "invalid_state")
    interval = _seconds(state.get("interval"), "invalid_state")
    payload = _request_json(_TOKEN_URL, form={
        "client_id": client_id, "device_code": device_code, "grant_type": _DEVICE_GRANT,
    })
    if "error" in payload:
        error = payload["error"]
        if error == "authorization_pending":
            return None
        if error == "slow_down":
            # Respect GitHub's higher interval if supplied, never shorten it.
            minimum = _seconds(interval + 5, "invalid_response")
            state["interval"] = max(minimum, _seconds(payload.get("interval", minimum), "invalid_response"))
            return None
        _fail_oauth(error)
    grant = _token_grant(payload, allow_non_expiring=True)
    identity = _request_json(_USER_URL, bearer=grant["access_token"])
    user_id = identity.get("id")
    if type(user_id) is not int or user_id <= 0:
        raise DeviceError("invalid_identity")
    login = _text(identity.get("login"), "invalid_identity")
    return {**grant, "client_id": client_id, "user_id": user_id, "login": login}


def refresh(client_id: str, refresh_token: str) -> dict[str, Any]:
    """Exchange a device-flow refresh token for its replacement pair, without saving it."""
    payload = _request_json(_TOKEN_URL, form={
        "client_id": _text(client_id, "invalid_client_id"),
        "refresh_token": _text(refresh_token, "bad_refresh_token"),
        "grant_type": "refresh_token",
    })
    if "error" in payload:
        _fail_oauth(payload["error"])
    grant = _token_grant(payload)
    if grant["refresh_token"] == refresh_token:
        raise DeviceError("invalid_grant")
    return grant
