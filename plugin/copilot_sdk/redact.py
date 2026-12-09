"""Bounded, redacted rendering of upstream text for logs and error messages.

SDK, runtime and HTTP text, exception messages, and request content can carry
tokens, signed URLs, account e-mail, local paths, image data or prompt text.
``redact`` keeps what makes a diagnostic useful (error words and codes, HTTP
status, durations, counts, scheme://host/path) and masks the rest. It is a
last line of defence: callers still use stable error categories and pass only
the upstream detail through here.
"""

from __future__ import annotations

import re

# Default bound for free text: long enough for a runtime error sentence, short
# enough that a prompt, tool output or response body can't ride along.
LIMIT = 160

_DATA_URI = re.compile(r"\bdata:([\w.+-]+/[\w.+-]+)?[^\s,]*,[^\s'\"<>)\]}]*", re.I)
# scheme://[userinfo@]host[:port][/path][?query][#fragment]
_URL = re.compile(r"\b([a-z][a-z0-9+.-]*://)(?:[^\s/?#@'\"<>]*@)?([^\s/?#'\"<>]*)([^\s?#'\"<>]*)"
                  r"(\?[^\s#'\"<>]*)?(#[^\s'\"<>]*)?", re.I)
# An explicit authorization header's value is masked whatever it looks like
# (purely alphabetic Base64 included). A known scheme name is kept; any other
# leading word may be the credential itself, so it goes with the value.
_AUTH_SCHEMES = frozenset({"basic", "bearer", "token", "digest", "negotiate", "ntlm", "dpop", "hoba", "mutual",
                           "vapid", "gnap", "privatetoken", "concealed", "aws4-hmac-sha256"})
_AUTH_HEADER = re.compile(r"""(?<![A-Za-z0-9_])(authorization["']?\s*[:=]\s*["']?)"""
                          r"""(?:([A-Za-z][A-Za-z0-9._~+/-]*)[ \t]+(?=[^\s"',;&}]))?([^\s"',;&}]+)""", re.I)
_SCHEME_WORD = re.compile(r"([A-Za-z][A-Za-z0-9._~+/-]*)[ \t]+\S")
# Credential-bearing headers: any (Proxy-)Authorization or (Set-)Cookie, Api-Key,
# and hyphenated *-Token, *-Key, *-Secret, *-Password names (X-Api-Key,
# X-GitHub-Token, Private-Token). Their value is one credential however it is
# delimited (cookies by ';', lists by ',', Digest params by spaces), so it is
# masked whole, never up to its first separator.
_HEADER = r"(?:[A-Za-z0-9]+-)*(?:authorization|cookie)|(?:[A-Za-z0-9]+-)+(?:token|key|secret|password)|api-?key"
_FIELD = r"[A-Za-z0-9_-]*(?:token|secret|password|passwd|api[_-]?key)"
# A quoted value (JSON, a dict repr, a ('name', 'value') pair) up to its
# closing quote, or to the end of the line if the text was cut off.
_QUOTED_CREDENTIAL = re.compile(
    rf"""(?<![A-Za-z0-9_-])(?P<lead>(?P<nq>["']?)(?:{_HEADER}|{_FIELD})(?P=nq)(?:\s*[:=]|(?<=["'])\s*,)\s*)"""
    r"""(?P<q>["'])(?P<value>(?:\\.|(?!(?P=q))[^\\\r\n])*)(?P<end>(?P=q)?)""", re.I)
# A header line's unquoted value runs to the end of the line.
_HEADER_LINE = re.compile(rf"""(?<![A-Za-z0-9_-])(?P<lead>(?:{_HEADER})["']?[ \t]*:[ \t]*)"""
                          r"""(?P<value>[^\s"'][^\r\n]*)""", re.I)
# A credential after an auth scheme has a digit or symbol; "Bearer authentication" stays.
_AUTH_SCHEME = re.compile(r"\b(bearer|basic)\s+(?=[A-Za-z_-]*[0-9.~+/=])[A-Za-z0-9._~+/=-]{8,}", re.I)
_SECRET_FIELD = re.compile(
    r"""(?<![A-Za-z0-9])((?:[A-Za-z_-]*(?:token|secret|password|passwd|api[_-]?key)|cookie|"""
    r"""set-cookie)["']?\s*[:=]\s*["']?)(?!\[redacted|bearer\s|basic\s)([^\s"',;&}]+)""", re.I)
_GITHUB_TOKEN = re.compile(r"\b(?:gh[opusr]_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{8,})")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]*")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
_HOME = re.compile(r"(?<![\w.~-])(?:/Users|/home)/[^/\s'\"<>:]+|\b[A-Za-z]:\\Users\\[^\\\s'\"<>]+", re.I)
_HEX = re.compile(r"\b[0-9a-fA-F]{32,}\b")
# Base64-ish runs: long, and mixed upper, lower and digits, so paths,
# identifiers and model names don't match.
_BLOB = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/_-]{40,}={0,2}(?![A-Za-z0-9+/=_-])")
_SPACE = re.compile(r"\s+")


def _url(match: re.Match[str]) -> str:
    scheme, host, path, query, fragment = match.groups()
    return f"{scheme}{host}{path}" + ("?…" if query or fragment else "")


def _blob(match: re.Match[str]) -> str:
    run = match[0]
    mixed = (any(c.isdigit() for c in run) and any(c.isupper() for c in run)
             and any(c.islower() for c in run))
    return "[redacted-blob]" if mixed else run


def _credential(match: re.Match[str]) -> str:
    # The whole value goes; an Authorization value keeps a known scheme name.
    value, quote = match["value"], match.groupdict().get("q") or ""
    if not value:
        return match[0]
    scheme = _SCHEME_WORD.match(value)
    keep = (scheme[1] + " " if scheme and "authorization" in match["lead"].lower()
            and scheme[1].lower() in _AUTH_SCHEMES else "")
    return f"{match['lead']}{quote}{keep}[redacted]{match.groupdict().get('end') or ''}"


def _auth_header(match: re.Match[str]) -> str:
    prefix, scheme, _value = match.groups()
    return f"{prefix}{scheme} [redacted]" if scheme and scheme.lower() in _AUTH_SCHEMES else f"{prefix}[redacted]"


def redact(value: object, limit: int = LIMIT) -> str:
    """``value`` as one line with secrets, private data and blobs masked, at most ``limit`` characters."""
    text = value if isinstance(value, str) else str(value)
    text = _DATA_URI.sub(lambda m: f"data:{m[1] or ''},[redacted]", text)
    text = _URL.sub(_url, text)
    text = _QUOTED_CREDENTIAL.sub(_credential, text)
    text = _HEADER_LINE.sub(_credential, text)
    text = _AUTH_HEADER.sub(_auth_header, text)
    text = _AUTH_SCHEME.sub(lambda m: f"{m[1]} [redacted]", text)
    text = _SECRET_FIELD.sub(lambda m: f"{m[1]}[redacted]", text)
    text = _GITHUB_TOKEN.sub("[redacted-token]", text)
    text = _JWT.sub("[redacted-jwt]", text)
    text = _EMAIL.sub("[email]", text)
    text = _HOME.sub("~", text)
    text = _HEX.sub("[redacted-hex]", text)
    text = _BLOB.sub(_blob, text)
    text = _SPACE.sub(" ", text).strip()
    if len(text) > limit:
        text = text[:max(0, limit - 1)].rstrip() + "…"
    return text


def describe(exc: BaseException, limit: int = LIMIT) -> str:
    """Exception class plus its redacted message, e.g. ``TimeoutError: …``."""
    name = type(exc).__name__
    text = redact(exc, limit)
    return f"{name}: {text}" if text else name
