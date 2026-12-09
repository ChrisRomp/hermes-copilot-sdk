"""Offline GitHub device-flow tests using HTTPX's mock transport."""

import traceback
from urllib.parse import parse_qs

import httpx
import pytest

from copilot_sdk import device


CLIENT = "test-client-id"
DEVICE_CODE = "mock-device-secret"
ACCESS = "ghu_mock-access-secret"
REFRESH = "mock-refresh-secret"
VERIFICATION = "https://github.com/login/device"
ACCESS_TTL = 17301
REFRESH_TTL = 123456
START = dict(device_code=DEVICE_CODE, user_code="ABCD-1234", verification_uri=VERIFICATION,
             interval=5, expires_in=900)
PAIR = dict(access_token=ACCESS, refresh_token=REFRESH, token_type="bearer",
            expires_in=ACCESS_TTL, refresh_token_expires_in=REFRESH_TTL)
NOW = 1350000


@pytest.fixture
def wire(monkeypatch):
    requests, replies = [], []

    def respond(request):
        requests.append(request)
        assert replies, "Unexpected GitHub HTTP request"
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        def request(method, url, *, follow_redirects, trust_env, timeout, **kwargs):
            assert follow_redirects is False
            assert trust_env is False
            assert timeout > 0
            return client.request(method, url, follow_redirects=follow_redirects, timeout=timeout, **kwargs)

        monkeypatch.setattr(device.httpx, "request", request)
        monkeypatch.setattr(device, "time", lambda: NOW + 0.9)
        yield requests, replies
    assert not replies


def assert_form(request, url, fields):
    assert str(request.url) == url
    assert request.method == "POST"
    assert request.headers["accept"] == "application/json"
    assert request.headers["content-type"] == "application/x-www-form-urlencoded"
    assert "authorization" not in request.headers
    assert parse_qs(request.content.decode()) == {key: [value] for key, value in fields.items()}


def test_start_pending_slow_down_and_success(wire):
    requests, replies = wire
    replies.extend([
        httpx.Response(200, json={**START, "verification_uri_complete": f"{VERIFICATION}?code={DEVICE_CODE}"}),
        httpx.Response(200, json={"error": "authorization_pending"}),
        httpx.Response(200, json={"error": "slow_down", "interval": 13}),
        httpx.Response(429, json={"error": "slow_down"}),
        httpx.Response(200, json={"error": "slow_down", "interval": 5}),
        httpx.Response(200, json=PAIR),
        httpx.Response(200, json={"id": 42, "login": "test-login", "email": "ignored@example.com"}),
    ])
    state = device.start(CLIENT)
    assert state == {**START, "client_id": CLIENT}
    for expected_interval in (5, 13, 18, 23):
        assert device.poll(state) is None
        assert state["interval"] == expected_interval
    assert device.poll(state) == {
        "access_token": ACCESS, "refresh_token": REFRESH, "expires_at": NOW + ACCESS_TTL,
        "refresh_expires_at": NOW + REFRESH_TTL, "client_id": CLIENT,
        "user_id": 42, "login": "test-login",
    }
    assert_form(requests[0], "https://github.com/login/device/code", {"client_id": CLIENT})
    for request in requests[1:-1]:
        assert_form(request, "https://github.com/login/oauth/access_token", {
            "client_id": CLIENT, "device_code": DEVICE_CODE, "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
        })
    identity = requests[-1]
    assert str(identity.url) == "https://api.github.com/user"
    assert identity.method == "GET"
    assert identity.headers["authorization"] == f"Bearer {ACCESS}"


def test_oauth_grant_without_expiry(wire):
    requests, replies = wire
    access = "gho_fixture"
    replies.extend([httpx.Response(200, json={"access_token": access, "token_type": "bearer"}),
                    httpx.Response(200, json={"id": 42, "login": "test-login"})])
    assert device.poll({**START, "client_id": CLIENT}) == {
        "access_token": access, "refresh_token": None, "expires_at": None,
        "refresh_expires_at": None, "client_id": CLIENT, "user_id": 42, "login": "test-login",
    }
    assert requests[-1].headers["authorization"] == f"Bearer {access}"


@pytest.mark.parametrize("pair", [{"access_token": ACCESS},
                                  {"access_token": "gho_fixture", "expires_in": 3600},
                                  {"access_token": "gho_fixture", "refresh_token": REFRESH}])
def test_incomplete_grants_never_look_up_identity(wire, pair):
    requests, replies = wire
    replies.append(httpx.Response(200, json=pair))
    with pytest.raises(device.DeviceError) as caught:
        device.poll({**START, "client_id": CLIENT})
    assert caught.value.code == "invalid_grant"
    assert len(requests) == 1


@pytest.mark.parametrize("access", [ACCESS, "gho_fixture"])
def test_refresh_rotates_without_client_secret_or_identity_lookup(wire, access):
    requests, replies = wire
    replies.append(httpx.Response(200, json={**PAIR, "access_token": access}))
    assert device.refresh(CLIENT, "old-refresh-secret") == {
        "access_token": access, "refresh_token": REFRESH, "expires_at": NOW + ACCESS_TTL,
        "refresh_expires_at": NOW + REFRESH_TTL,
    }
    (request,) = requests
    assert_form(request, "https://github.com/login/oauth/access_token", {
        "client_id": CLIENT, "refresh_token": "old-refresh-secret", "grant_type": "refresh_token",
    })


@pytest.mark.parametrize("error,code", [
    ("access_denied", "access_denied"), ("expired_token", "expired_token"),
    ("token_expired", "expired_token"), ("incorrect_device_code", "oauth_error"),
    (f"unknown-{DEVICE_CODE}", "oauth_error"), ({"raw": DEVICE_CODE}, "oauth_error"),
])
def test_poll_errors_are_safe_and_terminal(wire, error, code):
    requests, replies = wire
    replies.append(httpx.Response(200, json={"error": error, "error_description": DEVICE_CODE,
                                             "error_uri": f"https://example.test/{DEVICE_CODE}"}))
    with pytest.raises(device.DeviceError) as caught:
        device.poll({**START, "client_id": CLIENT})
    assert caught.value.code == code
    assert DEVICE_CODE not in str(caught.value)
    assert len(requests) == 1


@pytest.mark.parametrize("url", [
    "http://github.com/login/device", "https://github.com.example.test/login/device",
    "https://github.com@example.test/login/device", "https://example.test@github.com/login/device",
    "https://github.com:444/login/device", f"{VERIFICATION}?code={DEVICE_CODE}",
    f"{VERIFICATION}#{DEVICE_CODE}", "https://github.com/login/oauth/authorize", None,
])
def test_unsafe_verification_url(wire, url):
    _, replies = wire
    replies.append(httpx.Response(200, json={**START, "verification_uri": url}))
    with pytest.raises(device.DeviceError) as caught:
        device.start(CLIENT)
    assert caught.value.code == "unsafe_verification_uri"
    assert DEVICE_CODE not in str(caught.value)


@pytest.mark.parametrize("field,value", [
    ("device_code", ""), ("user_code", DEVICE_CODE), ("interval", True), ("expires_in", 0),
])
def test_malformed_device_response(wire, field, value):
    _, replies = wire
    replies.append(httpx.Response(200, json={**START, field: value}))
    with pytest.raises(device.DeviceError, match="invalid sign-in response"):
        device.start(CLIENT)


@pytest.mark.parametrize("field,value", [
    ("access_token", ""), ("refresh_token", None), ("refresh_token", "bad\r\nheader"),
    ("expires_in", -1), ("expires_in", True), ("expires_in", "60"),
    ("refresh_token_expires_in", None), ("token_type", "other"),
])
def test_invalid_pair_never_looks_up_identity(wire, field, value):
    requests, replies = wire
    replies.append(httpx.Response(200, json={**PAIR, field: value}))
    with pytest.raises(device.DeviceError, match="valid expiring token pair"):
        device.poll({**START, "client_id": CLIENT})
    assert len(requests) == 1


@pytest.mark.parametrize("identity", [{"login": "somebody"}, {"id": True, "login": "somebody"}, {"id": 1}])
def test_no_grant_without_valid_identity(wire, identity):
    _, replies = wire
    replies.extend([httpx.Response(200, json=PAIR), httpx.Response(200, json=identity)])
    with pytest.raises(device.DeviceError, match="valid account identity"):
        device.poll({**START, "client_id": CLIENT})


def test_bad_refresh_token_requires_login(wire):
    _, replies = wire
    replies.append(httpx.Response(400, json={"error": "bad_refresh_token", "error_description": REFRESH}))
    with pytest.raises(device.DeviceError) as caught:
        device.refresh(CLIENT, REFRESH)
    assert caught.value.code == "bad_refresh_token"
    assert REFRESH not in str(caught.value)


def test_refresh_rejects_unrotated_pair(wire):
    _, replies = wire
    replies.append(httpx.Response(200, json=PAIR))
    with pytest.raises(device.DeviceError, match="valid expiring token pair"):
        device.refresh(CLIENT, REFRESH)


@pytest.mark.parametrize("call,initial_replies,secret", [
    (lambda: device.poll({**START, "client_id": CLIENT}), [], DEVICE_CODE),
    (lambda: device.refresh(CLIENT, REFRESH), [], REFRESH),
    (lambda: device.poll({**START, "client_id": CLIENT}), [PAIR], ACCESS),
])
def test_redirects_never_forward_secrets(wire, call, initial_replies, secret):
    requests, replies = wire
    replies.extend(httpx.Response(200, json=payload) for payload in initial_replies)
    replies.append(httpx.Response(307, headers={"Location": f"https://example.test/{secret}"}))
    with pytest.raises(device.DeviceError) as caught:
        call()
    assert caught.value.code == "http_error"
    assert secret not in str(caught.value)
    assert len(requests) == len(initial_replies) + 1


@pytest.mark.parametrize("reply,code", [
    (httpx.ReadTimeout(f"timeout containing {REFRESH}"), "transport_error"),
    (httpx.Response(200, content=f"not JSON: {REFRESH}"), "invalid_response"),
    (httpx.Response(200, json=[REFRESH]), "invalid_response"),
    (httpx.Response(503, content=REFRESH), "http_error"),
])
def test_raw_failures_are_not_attached_to_errors(wire, reply, code):
    _, replies = wire
    replies.append(reply)
    with pytest.raises(device.DeviceError) as caught:
        device.refresh(CLIENT, REFRESH)
    assert caught.value.code == code
    assert caught.value.__context__ is None
    assert REFRESH not in "".join(traceback.format_exception(caught.value))
