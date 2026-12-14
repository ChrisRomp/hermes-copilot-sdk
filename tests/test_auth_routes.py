"""Offline integration against the Hermes v0.23.2 dev harness.

Only GitHub's HTTP replies are faked. Hermes discovers the working-tree plugin
and owns the CLI dispatch, ASGI routes, background poller and auth store.
"""

import argparse
import json
import logging
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from urllib.parse import parse_qs

import httpx
import pytest

PROVIDER = "copilot-sdk"
CLIENT = "test-client-id"
LOGIN = "offline-octocat"
ACCOUNT = "github-42"
USER_CODE = "TEST-1234"
DEVICE = "fake-private-device-code"
ACCESS = "ghu_fake-private-access-token"
OAUTH_ACCESS = "gho_fake-private-access-token"
REFRESH = "fake-private-refresh-token"
VERIFY = "https://github.com/login/device"
CATALOG = "/api/providers/oauth"
ROUTE = f"{CATALOG}/{PROVIDER}"


@pytest.fixture
def home(tmp_path, monkeypatch):
    # Separate the OS home, Hermes home, and any pre-existing harness state.
    os_home = tmp_path / "home"
    hermes_home = tmp_path / "hermes"
    os_home.mkdir()
    monkeypatch.setenv("HOME", str(os_home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(os_home / ".config"))
    for key in ("COPILOT_SDK_OAUTH_CLIENT_ID", "COPILOT_SDK_CLIENT_ID", "COPILOT_SDK_DEV_TOKEN", "COPILOT_GITHUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)

    repo = Path(__file__).resolve().parents[1]
    plugin = hermes_home / "plugins" / PROVIDER
    plugin.mkdir(parents=True)
    for name in ("plugin.yaml", "__init__.py", "copilot_sdk"):
        (plugin / name).symlink_to(repo / "plugin" / name)
    return hermes_home


def configure(home):
    (home / "config.yaml").write_text(f"copilot_sdk:\n  oauth_client_id: {CLIENT}\n", encoding="utf-8")


@pytest.fixture
def github(home, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    seen = []
    replies = []

    def respond(request):
        seen.append(str(request.url))
        assert replies, "Unexpected GitHub request"
        expected_url, payload = replies.pop(0)
        assert str(request.url) == expected_url
        if expected_url == "https://api.github.com/user":
            assert request.method == "GET"
            assert request.headers["authorization"] in (f"Bearer {ACCESS}", f"Bearer {OAUTH_ACCESS}")
        else:
            assert request.method == "POST"
            form = parse_qs(request.content.decode())
            assert form["client_id"] == [CLIENT]
            if expected_url.endswith("access_token"):
                assert form["device_code"] == [DEVICE]
        return httpx.Response(200, json=payload() if callable(payload) else payload)

    with httpx.Client(transport=httpx.MockTransport(respond), trust_env=False) as client:
        def request(method, url, *, trust_env, **kwargs):
            assert trust_env is False
            return client.request(method, url, **kwargs)

        monkeypatch.setattr(httpx, "request", request)
        yield SimpleNamespace(replies=replies, seen=seen)
    assert not replies, "Not all fake GitHub responses were used"


def start_reply():
    return ("https://github.com/login/device/code", {
        "device_code": DEVICE, "user_code": USER_CODE, "verification_uri": VERIFY,
        "verification_uri_complete": f"{VERIFY}?code={DEVICE}", "interval": 1, "expires_in": 900,
    })


def grant_reply(access=ACCESS):
    if access == OAUTH_ACCESS:
        return ("https://github.com/login/oauth/access_token", {"access_token": access, "token_type": "bearer"})
    return ("https://github.com/login/oauth/access_token", {
        "access_token": ACCESS, "refresh_token": REFRESH, "token_type": "bearer",
        "expires_in": 28800, "refresh_token_expires_in": 15552000,
    })


def identity_reply():
    return {"id": 42, "login": LOGIN}


def assert_private(*texts):
    for text in texts:
        for secret in (DEVICE, ACCESS, OAUTH_ACCESS, REFRESH):
            assert secret not in text


def pool(home):
    path = home / "auth.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("credential_pool", {}).get(PROVIDER, [])


def assert_saved(home, access=ACCESS):
    (row,) = pool(home)
    assert row["id"] == ACCOUNT
    assert row["label"] == LOGIN
    assert row["access_token"] == access
    assert row.get("refresh_token") == (None if access == OAUTH_ACCESS else REFRESH)
    assert bool(row.get("expires_at_ms")) == (access != OAUTH_ACCESS)


@pytest.fixture
def cli(home):
    from hermes_cli.auth_commands import auth_command
    from hermes_cli.subcommands.auth import build_auth_parser

    parser = argparse.ArgumentParser(prog="hermes")
    build_auth_parser(parser.add_subparsers(), cmd_auth=auth_command)

    def run(action):
        args = parser.parse_args(["auth", action, PROVIDER])
        args.func(args)

    return run


@pytest.fixture
def cli_sleep(home, monkeypatch):
    from providers import get_provider_profile

    def replace(sleep):
        profile = get_provider_profile(PROVIDER)
        assert profile is not None
        auth = sys.modules[profile.auth_handler.__module__]
        # Change only the plugin CLI clock, not core or other threads' time module.
        monkeypatch.setattr(auth, "time", SimpleNamespace(
            monotonic=auth.time.monotonic, time=auth.time.time, sleep=sleep,
        ))

    return replace


@pytest.mark.parametrize("access", [ACCESS, OAUTH_ACCESS])
def test_cli_add_status_logout(home, github, cli, capsys, caplog, cli_sleep, access):
    configure(home)
    cli_sleep(lambda _: None)
    github.replies.extend([
        start_reply(),
        ("https://github.com/login/oauth/access_token", {"error": "authorization_pending"}),
        grant_reply(access),
        ("https://api.github.com/user", identity_reply),
    ])

    def output():
        captured = capsys.readouterr()
        assert_private(captured.out, captured.err)
        return captured.out

    cli("status")
    assert "Sign in with `hermes auth add copilot-sdk`" in output()
    cli("add")
    text = output()
    assert VERIFY in text and USER_CODE in text and f"as {LOGIN}" in text
    assert_saved(home, access)
    cli("status")
    assert f"logged in as {LOGIN}" in output()
    cli("logout")
    assert "Removed local Copilot SDK logins" in output()
    assert not pool(home)
    cli("status")
    assert "Sign in with `hermes auth add copilot-sdk`" in output()
    assert len(github.seen) == 4
    assert_private(caplog.text)


def test_cli_cancel(home, github, cli, capsys, caplog, cli_sleep):
    configure(home)

    def interrupt(_):
        raise KeyboardInterrupt

    cli_sleep(interrupt)
    github.replies.append(start_reply())
    with pytest.raises(SystemExit, match="GitHub sign-in cancelled") as stopped:
        cli("add")
    captured = capsys.readouterr()
    assert USER_CODE in captured.out
    assert "Signed in" not in captured.out
    assert_private(captured.out, captured.err, str(stopped.value), caplog.text)
    assert github.seen == [start_reply()[0]]
    assert not pool(home)


def test_cli_missing_client_id(home, github, cli, capsys, caplog, monkeypatch):
    monkeypatch.setenv("COPILOT_SDK_CLIENT_ID", "none")  # disable any built-in default
    cli("status")
    status = capsys.readouterr()
    assert "COPILOT_SDK_OAUTH_CLIENT_ID" in status.out
    with pytest.raises(SystemExit, match=r"copilot-sdk auth handler failed for `add`.*not configured") as stopped:
        cli("add")
    add = capsys.readouterr()
    assert_private(status.out, status.err, add.out, add.err, str(stopped.value), caplog.text)
    assert not github.seen
    assert not pool(home)


@pytest.fixture
def dashboard(home, github, monkeypatch, caplog):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from hermes_cli import web_server, web_server_oauth
    from hermes_cli.web_routers import oauth

    # Keep the real generated provider card and route-local auth checks, but
    # don't ask unrelated built-in OAuth providers to inspect their credentials.
    monkeypatch.setattr(web_server_oauth, "_OAUTH_PROVIDER_CATALOG", ())
    sessions = {}
    monkeypatch.setattr(oauth, "_oauth_sessions", sessions)
    monkeypatch.setattr(web_server_oauth, "_oauth_sessions", sessions)
    token = "fake-dashboard-session"
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", token)
    workers = []
    release = threading.Event()
    in_flight = threading.Event()

    def track_thread(*args, **kwargs):
        worker = threading.Thread(*args, **kwargs)
        workers.append(worker)
        return worker

    # The module that owns _start_poller: web_routers.oauth on v0.23.2,
    # web_server_oauth on v1.0.x.
    poller_module = sys.modules[oauth._start_poller.__module__]
    monkeypatch.setattr(poller_module, "threading", SimpleNamespace(Thread=track_thread))
    app = FastAPI()
    app.include_router(oauth.router)

    def join_workers():
        for worker in workers:
            worker.join(timeout=10)
            assert not worker.is_alive(), "OAuth poller did not terminate"

    with TestClient(app, headers={"X-Hermes-Session-Token": token}) as client:
        def request(method, path, expected=200):
            response = client.request(method, path)
            assert_private(response.text, str(response.headers))
            assert response.status_code == expected, response.text
            return response.json()

        def card():
            return next(card for card in request("GET", CATALOG)["providers"] if card["id"] == PROVIDER)

        def start():
            body = request("POST", f"{ROUTE}/start")
            sid = body.pop("session_id")
            assert sid and sid != USER_CODE
            assert body == {"flow": "device_code", "user_code": USER_CODE, "verification_url": VERIFY,
                            "expires_in": 900, "poll_interval": 1}
            return sid

        def gated_identity():
            in_flight.set()
            assert release.wait(timeout=10), "Test did not release the in-flight GitHub request"
            return identity_reply()

        try:
            yield SimpleNamespace(request=request, card=card, start=start, workers=workers,
                                  in_flight=in_flight, release=release, gated_identity=gated_identity,
                                  join_workers=join_workers)
        finally:
            release.set()
            join_workers()
    assert_private(caplog.text)


@pytest.mark.parametrize("access", [ACCESS, OAUTH_ACCESS])
def test_web_approval_status_disconnect(home, github, dashboard, access):
    configure(home)
    github.replies.extend([start_reply(), grant_reply(access), ("https://api.github.com/user", dashboard.gated_identity)])
    card = dashboard.card()
    assert card["flow"] == "device_code"
    assert card["status"]["logged_in"] is False

    sid = dashboard.start()
    assert dashboard.in_flight.wait(timeout=10), "OAuth poller did not request the GitHub identity"
    poll = f"{ROUTE}/poll/{sid}"
    assert dashboard.request("GET", poll)["status"] == "pending"
    assert not pool(home)
    dashboard.release.set()
    dashboard.join_workers()
    assert dashboard.request("GET", poll)["status"] == "approved"
    assert_saved(home, access)
    card = dashboard.card()
    assert card["disconnectable"] is True
    assert card["status"]["logged_in"] is True
    assert card["status"]["has_refresh_token"] == (access != OAUTH_ACCESS)
    assert card["status"]["accounts"] == [{"id": ACCOUNT, "login": LOGIN}]

    assert dashboard.request("DELETE", ROUTE) == {"ok": True, "provider": PROVIDER}
    assert not pool(home)
    assert dashboard.card()["status"]["logged_in"] is False


def test_web_cancel_discards_in_flight_grant(home, github, dashboard):
    configure(home)
    github.replies.extend([start_reply(), grant_reply(), ("https://api.github.com/user", dashboard.gated_identity)])
    sid = dashboard.start()
    assert dashboard.in_flight.wait(timeout=10), "OAuth poller did not request the GitHub identity"
    assert dashboard.request("GET", f"{ROUTE}/poll/{sid}")["status"] == "pending"
    assert dashboard.request("DELETE", f"{CATALOG}/sessions/{sid}") == {"ok": True, "session_id": sid}
    dashboard.release.set()
    dashboard.join_workers()  # A valid grant has now returned to the cancelled core poller.
    dashboard.request("GET", f"{ROUTE}/poll/{sid}", expected=404)
    assert not pool(home)
    assert dashboard.card()["status"]["logged_in"] is False


def test_web_missing_client_id(home, github, dashboard, monkeypatch):
    monkeypatch.setenv("COPILOT_SDK_CLIENT_ID", "none")  # disable any built-in default
    card = dashboard.card()
    assert card["status"]["logged_in"] is False
    assert "COPILOT_SDK_OAUTH_CLIENT_ID" in card["status"]["error"]
    # The pinned dashboard maps provider-start RuntimeError to HTTP 500.
    body = dashboard.request("POST", f"{ROUTE}/start", expected=500)
    assert "not configured" in body["detail"]
    assert "COPILOT_SDK_OAUTH_CLIENT_ID" in body["detail"]
    assert not dashboard.workers
    assert not github.seen
    assert not pool(home)
