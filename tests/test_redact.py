"""Redaction of upstream text in logs and errors (copilot_sdk/redact.py)."""
import logging
from types import SimpleNamespace

import pytest

from copilot_sdk.errors import TurnTimeout, map_error
from copilot_sdk.facade import LazyFacade, _Ticket
from copilot_sdk.limits import TurnLimits
from copilot_sdk.redact import describe, redact
from test_handback import USER, make_registry, results, run
from test_turn_limits import TOOL, _first_round

# Obviously fake values shaped like the real thing.
GHU = "ghu_" + "Fixture0native0token0value00"
PAT = "github_pat_" + "11FIXTURE0000_fakefakefakefake"
JWT = "eyJhbGciOiJub25lIn0.eyJzdWIiOiI0MiJ9.c2lnbmF0dXJl"
# Split so the public-tree scan doesn't flag the test's own fixtures.
HOME = "/" + "Users/someone"
MAIL = "user@" + "example.com"
BLOB = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
SECRETS = (GHU, PAT, JWT, BLOB, MAIL, HOME, "sig=abc", "hunter2")


@pytest.mark.parametrize("raw, kept, gone", [
    (f"auth failed for {GHU}", "auth failed for [redacted-token]", GHU),
    (f"{PAT} rejected", "[redacted-token] rejected", PAT),
    ("Authorization: Bearer abc.def-123456789", "Bearer [redacted]", "abc.def"),
    ("got basic dXNlcjpwYXNzd29yZA== back", "basic [redacted]", "dXNlcjpw"),
    (f"jwt {JWT} here", "jwt [redacted-jwt] here", JWT),
    ('{"access_token": "gho_x", "client_secret": "zzz"}', '"access_token": "[redacted]"', "zzz"),
    ("api_key=sk-abc123 password: hunter2", "api_key=[redacted] password: [redacted]", "hunter2"),
    ("GET https://user:pw" + "@api.github.com/user/repos?sig=abc#frag failed",
     "GET https://api.github.com/user/repos?… failed", "pw@"),
    ("mail Some.One+x@" + "example.co.uk now", "mail [email] now", "example.co.uk"),
    (f"open {HOME}/.hermes/config.yaml", "open ~/.hermes/config.yaml", "someone"),
    ("read /" + "home/someone/x and C:\\" + "Users\\someone\\y", "read ~/x and ~\\y", "someone"),
    (f"load file://{HOME}/img.png", "load file://~/img.png", "someone"),
    (f"image data:image/png;base64,{BLOB}== end", "image data:image/png,[redacted] end", BLOB),
    (f"blob {BLOB} end", "blob [redacted-blob] end", BLOB),
    ("sha " + "9f86d081" * 8 + " x", "sha [redacted-hex] x", "9f86d081"),
])
def test_each_pattern_is_masked(raw, kept, gone):
    out = redact(raw)
    assert kept in out and gone not in out


# Alphabetic credentials (Base64 of "user:pass", letters-only tokens) that the
# free-text scheme heuristic leaves alone: an explicit header value is always masked.
@pytest.mark.parametrize("raw, kept, gone", [
    ("Authorization: Basic dXNlcjpwYXNz", "Authorization: Basic [redacted]", "dXNlcjpwYXNz"),
    ("authorization: bearer fixturetokenvalue", "authorization: bearer [redacted]", "fixturetokenvalue"),
    ("Authorization: token fixturetokenvalue", "Authorization: token [redacted]", "fixturetokenvalue"),
    ('{"Authorization": "Basic dXNlcjpwYXNz"}', '"Authorization": "Basic [redacted]"', "dXNlcjpwYXNz"),
    ("Proxy-Authorization: Bearer fixturetokenvalue", "Proxy-Authorization: Bearer [redacted]",
     "fixturetokenvalue"),
    ("Authorization: Custom fixturetokenvalue sent", "Authorization: [redacted]", "fixturetokenvalue"),
    ("Authorization: fixturetokenvalue", "Authorization: [redacted]", "fixturetokenvalue"),
])
def test_authorization_header_values_are_masked_whatever_the_scheme(raw, kept, gone):
    out = redact(raw)
    assert kept in out and gone not in out


# A credential header's whole value goes, not just its first cookie, word or
# list item: header lines to the end of the line, quoted (JSON, dict repr,
# header-pair) values to their closing quote.
SESSION = ("firstfixture", "sessfixturevalue", "lastfixture")


@pytest.mark.parametrize("raw, kept", [
    ("Cookie: a=firstfixture; sess=sessfixturevalue; z=lastfixture", "Cookie: [redacted]"),
    ("cookie:a=firstfixture;sess=sessfixturevalue;z=lastfixture", "cookie:[redacted]"),
    ('{"Cookie": "a=firstfixture; sess=sessfixturevalue; z=lastfixture", "Host": "api.github.com"}',
     '{"Cookie": "[redacted]", "Host": "api.github.com"}'),
    ("{'cookie': 'a=firstfixture; sess=sessfixturevalue; z=lastfixture'}", "{'cookie': '[redacted]'}"),
    ("[('cookie', 'a=firstfixture; sess=sessfixturevalue; z=lastfixture')]", "[('cookie', '[redacted]')]"),
    ("Set-Cookie: sess=sessfixturevalue; Path=/; HttpOnly, z=lastfixture; a=firstfixture",
     "Set-Cookie: [redacted]"),
    ('{"Set-Cookie": "sess=sessfixturevalue; a=firstfixture; z=lastfixture; Secure"}',
     '{"Set-Cookie": "[redacted]"}'),
    ('{"set-cookie": "sess=\\"sessfixturevalue\\"; a=firstfixture; z=lastfixture"}',
     '{"set-cookie": "[redacted]"}'),
    ("headers: Cookie: a=firstfixture; sess=sessfixturevalue; z=lastfixture\r\nHost: api.github.com",
     "headers: Cookie: [redacted] Host: api.github.com"),
    ('truncated {"Cookie": "a=firstfixture; sess=sessfixturevalue; z=lastfixture', 'truncated {"Cookie": "[redacted]'),
])
def test_cookie_headers_are_masked_whole(raw, kept):
    out = redact(raw, 500)
    assert out == kept and not any(s in out for s in SESSION)


@pytest.mark.parametrize("raw, kept", [
    ('{"Authorization": "Basic firstfixture sessfixturevalue lastfixture"}', '{"Authorization": "Basic [redacted]"}'),
    ('{"Proxy-Authorization": "Bearer firstfixture,sessfixturevalue lastfixture"}',
     '{"Proxy-Authorization": "Bearer [redacted]"}'),
    ('Authorization: Digest username="firstfixture", response="sessfixturevalue", nc=lastfixture',
     "Authorization: Digest [redacted]"),
    ("X-Proxy-Authorization: firstfixture sessfixturevalue lastfixture", "X-Proxy-Authorization: [redacted]"),
    ("X-Api-Key: firstfixture sessfixturevalue lastfixture", "X-Api-Key: [redacted]"),
    ('{"X-Api-Key": "firstfixture,sessfixturevalue lastfixture"}', '{"X-Api-Key": "[redacted]"}'),
    ("X-GitHub-Token: firstfixture,sessfixturevalue;lastfixture", "X-GitHub-Token: [redacted]"),
    ('{"X-Goog-Api-Key": "firstfixture sessfixturevalue lastfixture"}', '{"X-Goog-Api-Key": "[redacted]"}'),
    ("Api-Key: firstfixture sessfixturevalue lastfixture", "Api-Key: [redacted]"),
    ("Private-Token: firstfixture sessfixturevalue lastfixture", "Private-Token: [redacted]"),
    ('{"client_secret": "firstfixture sessfixturevalue lastfixture"}', '{"client_secret": "[redacted]"}'),
    ("{'password': 'firstfixture,sessfixturevalue lastfixture'}", "{'password': '[redacted]'}"),
])
def test_other_credential_header_values_are_masked_whole(raw, kept):
    out = redact(raw, 500)
    assert out == kept and not any(s in out for s in SESSION)


def test_long_free_text_is_one_bounded_line():
    out = redact("prompt line one\n\tline two " + "x" * 500, 60)
    assert len(out) == 60 and out.endswith("…") and "\n" not in out and "line one line two" in out
    assert redact(None) == "None" and redact("") == ""


@pytest.mark.parametrize("text", [
    "Copilot SDK rejected abort: session is not running (HTTP 409, code=session_idle) after 12.5s, 3 retries",
    "Bearer authentication required",
    "authorization failed for this request",
    "claude-sonnet-5 at plugin/copilot_sdk/sdk_compat.py:565",
    "max_tokens=4096 prompt_tokens: 1200 the GitHub token was refreshed during a tool pause",
    "session 123e4567-e89b-" + "12d3-a456-426614174000 copilot-sdk://runtime/chat/completions",
    "fetch https://example.com/path/to/thing.json done",
    "invalid data: expected list, got dict",
    "no runtime progress for 0.05s",
    "~/.hermes/profiles/profile1/config.yaml",
])
def test_normal_messages_are_unchanged(text):
    assert redact(text) == text


def test_describe_keeps_the_class_and_redacts_the_message():
    assert describe(TimeoutError(f"to https://a.example/c?sig=abc with {GHU}")) == \
        "TimeoutError: to https://a.example/c?… with [redacted-token]"
    assert describe(TimeoutError()) == "TimeoutError"


def _clean(text):
    return not any(secret in text for secret in SECRETS)


# -- call sites -----------------------------------------------------------------

UPSTREAM = f"denied for {MAIL} token={GHU} at https://api.example/x?sig=abc in {HOME}/w {BLOB}"


@pytest.mark.asyncio
async def test_abort_refusal_log_is_redacted_but_useful(caplog):
    reg, _ = make_registry()

    async def abort(_request=None):
        return SimpleNamespace(success=False, error=UPSTREAM)

    session = SimpleNamespace(rpc=SimpleNamespace(abort=abort))
    with caplog.at_level(logging.DEBUG, logger="copilot_sdk"):
        assert await reg.adapter._abort_and_settle("sid-1", session, None) is False
    warning, = (r for r in caplog.records if r.levelno == logging.WARNING)
    assert "abort refused by runtime for session sid-1" in warning.getMessage()
    assert "denied for [email]" in warning.getMessage()  # the upstream reason survives, redacted
    assert _clean(caplog.text)


@pytest.mark.asyncio
async def test_registry_handback_timeout_redacts_raw_upstream_timeout_text():
    reg, wire = make_registry(_first_round(), [])
    paused = await run(reg, tools=(TOOL,))

    async def reply(sid, request):
        raise TimeoutError(UPSTREAM)

    wire.reply = reply
    with pytest.raises(Exception) as caught:
        await run(reg, [USER, *results(paused)], tools=(TOOL,),
                  ticket=_Ticket("fixed", None, True, limits=TurnLimits(5.0, 10.0)))
    err = caught.value
    assert (err.code, err.status_code) == ("copilot_handback_timeout", 504)
    assert "timed out; TimeoutError: denied for [email]" in err.message and _clean(err.message)


def test_facade_continuation_failure_redacts_raw_timeout_text():
    facade = LazyFacade.__new__(LazyFacade)
    facade._binding = None
    err = facade._failed(_Ticket("fixed", None, True), TimeoutError(UPSTREAM))
    assert err.code == "copilot_handback_timeout" and "TimeoutError" in err.message and _clean(err.message)
    err = map_error(TurnTimeout(f"no runtime progress for 3s ({GHU})"))
    assert "no runtime progress for 3s" in err.message and _clean(err.message)
