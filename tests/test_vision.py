"""Offline image input: admission, current-turn blobs, history import and capability advertising.

Every image here is synthetic: a generated 1x1 PNG or a few magic bytes. No real images.
"""
import asyncio
import base64
import struct
import zlib
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from agent.error_classifier import FailoverReason, classify_api_error
from agent.message_sanitization import _looks_like_corrupt_image_rejection, _looks_like_image_content_rejection
from providers import register_provider

from copilot_sdk import catalog as catalog_module, reconcile, runtime, sdk_compat
from copilot_sdk.auth import SessionCredential
from copilot_sdk.catalog import invalidate_catalog_cache, known_vision
from copilot_sdk.errors import CopilotError, classify
from copilot_sdk.facade import _request, _Ticket
from copilot_sdk.profile import profile
from copilot_sdk.reconcile import Action, blobs, canonical, reconcile as decide
from copilot_sdk.registry import Config, Registry
from copilot_sdk.sdk_compat import _history_events


def png(rgb=(0, 0, 255)):
    """A valid 1x1 PNG of one solid colour."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = zlib.compress(b"\x00" + bytes(rgb))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", raw) + chunk(b"IEND", b""))


BLUE, RED = png((0, 0, 255)), png((255, 0, 0))
GIF = b"GIF89a" + b"\x01\x00\x01\x00\x00\x00\x00;"


def data_url(raw, mime="image/png"):
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


def image_part(raw, mime="image/png", kind="image_url"):
    return {"type": kind, "image_url": {"url": data_url(raw, mime)}}


def user_with(*parts):
    return {"role": "user", "content": [{"type": "text", "text": "What colour?"}, *parts]}


def digest(raw):
    return "sha256:" + sha256(raw).hexdigest()


# --- Admission -----------------------------------------------------------------------------------

@pytest.mark.parametrize("row", [
    {"role": "user", "content": " hi "},
    {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
    {"role": "assistant", "content": None},
    {"role": "tool", "tool_call_id": "c1", "content": " raw "},
])
def test_text_rows_are_unchanged(row):
    media = {}
    assert canonical(row, media) == canonical(row) and "images" not in canonical(row, media)
    assert media == {}


def test_image_row_holds_digests_and_media_holds_bytes():
    media = {}
    row = canonical(user_with(image_part(BLUE), {"type": "text", "text": "Thanks."}), media)
    assert row == {"role": "user", "content": "What colour?\nThanks.",
                   "images": ((digest(BLUE), "image/png", len(BLUE)),)}
    assert media == {digest(BLUE): ("image/png", BLUE)}
    hash(row["images"])  # tuples: comparable and hashable, never bytes


def test_same_image_reencoded_gets_the_same_digest():
    plain = canonical(user_with(image_part(BLUE)), {})
    b64 = base64.b64encode(BLUE).decode()
    wrapped = "\n".join(b64[i:i + 16] for i in range(0, len(b64), 16))
    variants = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{wrapped}", "detail": "high"}},
        {"type": "input_image", "image_url": f"data:IMAGE/PNG;charset=binary;base64,{b64}"},
        {"type": "input_image", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ]
    for part in variants:
        assert canonical(user_with(part), {}) == plain


def test_magic_bytes_override_a_wrong_header():
    media = {}
    row = canonical(user_with(image_part(BLUE, mime="image/jpeg"), image_part(GIF, mime="application/octet-stream")),
                    media)
    assert [mime for _, mime, _ in row["images"]] == ["image/png", "image/gif"]
    assert blobs(row["images"], media)[1] == {"type": "blob", "data": base64.b64encode(GIF).decode(),
                                              "mimeType": "image/gif", "displayName": "image-2.gif"}


def test_remote_url_becomes_text_and_is_never_fetched():
    media = {}
    row = canonical(user_with({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}), media)
    assert row == {"role": "user", "content": "What colour?\n[Image URL: https://example.com/a.png]"}
    assert media == {}


@pytest.mark.parametrize("part, match", [
    ({"type": "input_audio", "input_audio": {}}, "'input_audio' message parts"),
    ({"type": "image_url", "image_url": {}}, "requires a URL"),
    ("bare string", "typed message parts"),
])
def test_unknown_or_malformed_parts_are_rejected(part, match):
    with pytest.raises(CopilotError, match=match) as error:
        canonical(user_with(part), {})
    assert error.value.status_code == 400 and error.value.code == "unsupported_request"


@pytest.mark.parametrize("role", ["assistant", "system"])
def test_images_only_in_user_and_tool_rows(role):
    row = {"role": role, "content": [image_part(BLUE)]}
    with pytest.raises(CopilotError, match="only in user and tool messages"):
        canonical(row, {})


@pytest.mark.parametrize("url", [
    "data:image/png;base64,***not base64***",
    "data:image/png,rawbytes",
    "data:text/plain;base64," + base64.b64encode(b"just text").decode(),
    "data:image/png;base64,",
])
def test_undecodable_image_uses_hermes_strip_recovery(url):
    with pytest.raises(CopilotError) as error:
        canonical(user_with({"type": "image_url", "image_url": {"url": url}}), {})
    err = error.value
    assert err.status_code == 400 and err.code == "copilot_image_corrupt"
    # Hermes strips images for this attempt only (no "image-rejecting model" mark).
    assert _looks_like_corrupt_image_rejection(str(err.body))
    assert not _looks_like_image_content_rejection(str(err.body))
    assert classify(err, status_code=400) is None


@pytest.mark.parametrize("limit", ["image", "request"])
def test_oversized_images_trigger_hermes_shrink(monkeypatch, limit):
    if limit == "image":
        monkeypatch.setattr(reconcile, "MAX_IMAGE_BYTES", len(BLUE) - 1)
    else:
        monkeypatch.setattr(reconcile, "MAX_REQUEST_IMAGE_BYTES", len(BLUE) + len(RED) - 1)
    register_provider(profile)
    with pytest.raises(CopilotError) as error:
        canonical(user_with(image_part(BLUE), image_part(RED)), {})
    err = error.value
    assert err.status_code == 400 and err.code == "image_too_large"
    assert classify(err, status_code=400) is None
    verdict = classify_api_error(err, provider=profile.name, model="fixed")
    assert verdict.reason == FailoverReason.image_too_large


def _wrapped_part(raw):
    """A MIME-style data URL: base64 wrapped in 76-character CRLF lines."""
    text = base64.b64encode(raw).decode()
    wrapped = "\r\n".join(text[i:i + 76] for i in range(0, len(text), 76))
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + wrapped}}


@pytest.mark.parametrize("role", ["user", "tool"])
def test_wrapped_base64_size_check_counts_only_base64(monkeypatch, role):
    # Line breaks are not image bytes: a wrapped image at the cap is accepted
    # instead of being sent through a pointless shrink-and-retry.
    raw = BLUE + b"\x00" * 3000
    row = ({"role": "tool", "tool_call_id": "c1", "content": [_wrapped_part(raw)]} if role == "tool"
           else user_with(_wrapped_part(raw)))
    monkeypatch.setattr(reconcile, "MAX_IMAGE_BYTES", len(raw))
    media = {}
    assert canonical(row, media)["images"] == ((digest(raw), "image/png", len(raw)),)
    assert media == {digest(raw): ("image/png", raw)}


def test_wrapped_oversized_image_is_rejected_before_decoding(monkeypatch):
    raw = BLUE + b"\x00" * 3000
    monkeypatch.setattr(reconcile, "MAX_IMAGE_BYTES", len(raw) // 2)

    def never(*_args, **_kwargs):
        raise AssertionError("an oversized frame was decoded")

    monkeypatch.setattr(reconcile, "base64", SimpleNamespace(b64decode=never, b64encode=base64.b64encode))
    with pytest.raises(CopilotError) as error:
        canonical(user_with(_wrapped_part(raw)), {})
    assert error.value.code == "image_too_large"


def test_request_media_table_is_shared_across_rows():
    options = dict(model="fixed", messages=[
        {"role": "system", "content": "s"}, user_with(image_part(BLUE)),
        {"role": "assistant", "content": "Blue."}, user_with(image_part(BLUE), image_part(RED)),
    ])
    *_, media = _request(options)
    assert media == {digest(BLUE): ("image/png", BLUE), digest(RED): ("image/png", RED)}


# --- Current turn: facade (session-less aux) and the SDK wire ------------------------------------

class FakeRuntime:
    alive = True

    def __init__(self):
        self.calls = []
        self.events = [{"type": "assistant.message", "data": {"content": "Blue."}}]

    async def list_models(self, token):
        caps = lambda vision, limit: {"supports": {"vision": vision},  # noqa: E731
                                      "limits": {"vision": {"max_prompt_images": limit}} if limit else {}}
        return {"models": [{"id": "seeing", "capabilities": caps(True, 2)},
                           {"id": "blind", "capabilities": caps(False, None)},
                           {"id": "mystery"}, {"id": "auto"}],
                "auto": {"defaultTier": "std", "tiers": [{"id": "std", "fusionTier": "standard",
                                                          "status": {"enabled": True}}]}}

    async def turn(self, token, *, on_event, **kwargs):
        self.calls.append(kwargs)
        for event in self.events:
            on_event(event)

    async def stop(self, **kwargs):
        self.alive = False


@pytest.fixture
def fake(monkeypatch, tmp_path):
    from agent import models_dev

    from copilot_sdk import auth

    register_provider(profile)
    invalidate_catalog_cache()
    # Fixture keys with no sign-in stand in for an opted-in headless token.
    monkeypatch.setattr(auth, "headless_allowed", lambda config=None: True)
    # Hermes's vision lookup may consult models.dev; keep tests offline.
    monkeypatch.setattr(models_dev, "fetch_models_dev", lambda *a, **kw: {})
    adapter = FakeRuntime()

    async def start(*args):
        return adapter
    monkeypatch.setattr(runtime.SDKAdapter, "start", start)
    manager = runtime.RuntimeManager(tmp_path / "runtime")
    monkeypatch.setattr(runtime, "manager", manager)
    yield adapter
    manager.close()
    invalidate_catalog_cache()


def create(model, messages):
    return profile.create_client(api_key="one").chat.completions.create(model=model, messages=messages)


@pytest.mark.parametrize("model", ["seeing", "mystery"])
def test_sessionless_aux_image_reaches_the_sdk_as_a_blob(fake, model):
    # vision_analyze's auxiliary call to the main provider; unknown capability passes through.
    response = create(model, [{"role": "system", "content": "Describe."}, user_with(image_part(BLUE))])
    assert response.choices[0].message.content == "Blue."
    call, = fake.calls
    assert call["prompt"] == "What colour?" and call["history"] == []
    assert call["attachments"] == [{"type": "blob", "data": base64.b64encode(BLUE).decode(),
                                    "mimeType": "image/png", "displayName": "image-1.png"}]
    assert "image_limit" not in call  # the catalog's max_prompt_images isn't enforced


def test_known_non_vision_model_rejects_with_hermes_phrase(fake):
    with pytest.raises(CopilotError) as error:
        create("blind", [user_with(image_part(BLUE))])
    err = error.value
    assert err.status_code == 400 and err.code == "copilot_image_unsupported"
    # Hermes then strips images, retries text-only and remembers this model.
    assert _looks_like_image_content_rejection(str(err.body))
    assert classify(err, status_code=400) is None
    assert classify_api_error(err, provider=profile.name, model="blind").reason != FailoverReason.auth_permanent
    assert not fake.calls
    # The same request without the image goes through.
    create("blind", [{"role": "user", "content": "What colour? [image stripped]"}])
    assert fake.calls[0]["attachments"] == []


class Wire:
    def __init__(self):
        self.notification_handler = None
        self.sent = []

    def set_notification_handler(self, handler):
        self.notification_handler = handler

    async def request(self, method, params):
        self.sent.append((method, params))
        sid = params["sessionId"]
        for kind, data in (("user.message", {"clientTurnId": params["clientTurnId"]}),
                           ("assistant.message", {"content": "ok"}), ("session.idle", {})):
            self.notification_handler("session.event", {"sessionId": sid, "event": {"type": kind, "data": data}})
        return {}


@pytest.mark.parametrize("attachments", [None, [], [{"type": "blob", "data": "AA==", "mimeType": "image/png"}]])
def test_send_messages_wire_carries_attachments_only_when_present(attachments):
    wire = Wire()
    adapter = sdk_compat.SDKAdapter(SimpleNamespace(_cli_process=None), wire, Path("/isolated"))
    assert asyncio.run(adapter.advance(("sid", object()), prompt="look", on_event=lambda e: None,
                                       attachments=attachments)) is True
    (method, params), = wire.sent
    assert method == "session.sendMessages"
    expected = {"prompt": "look", **({"attachments": attachments} if attachments else {})}
    assert params["messages"] == [expected]


# --- Stateful sessions: registry reconcile and history import ------------------------------------

CRED = SessionCredential("offline", "same-account")
CONFIG = Config(CRED.fingerprint, ("seeing", None), "system", "[]", None, True)


class SDK:
    alive = True

    def __init__(self):
        self.opened, self.advanced = [], []

    async def open_session(self, token, *, history, media, **kwargs):
        self.opened.append(_history_events(history, media))
        return len(self.opened)

    async def advance(self, handle, *, on_event, prompt, attachments, **kwargs):
        self.advanced.append((handle, prompt, attachments))
        on_event({"type": "assistant.message", "data": {"content": f"answer {len(self.advanced)}"}})
        return True

    async def drop_session(self, handle, *, abort):
        pass


def admit(*rows):
    media = {}
    return [canonical(row, media) for row in rows], media


async def run(registry, rows, media):
    return await registry.run("chat", CONFIG, rows, credential=CRED, tools=[], ticket=_Ticket("seeing", None, False),
                              media=media)


@pytest.mark.asyncio
async def test_image_turn_then_follow_up_appends_without_rebuild():
    sdk = SDK()
    registry = Registry(sdk)
    first = user_with(image_part(BLUE))
    rows, media = admit(first)
    await run(registry, rows, media)
    assert sdk.opened == [[]]
    assert sdk.advanced[0][2] == blobs(rows[0]["images"], media)
    state = registry.sessions["chat"]
    assert all(isinstance(v, (str, tuple)) for row in state.known for v in row.values())  # digests, no bytes
    # Hermes resends the whole transcript; a re-encoded copy of the same image is the same row.
    b64 = base64.b64encode(BLUE).decode()
    resent = user_with({"type": "input_image", "image_url": f"data:image/png;base64,{b64}"})
    rows, media = admit(resent, {"role": "assistant", "content": "answer 1"}, {"role": "user", "content": "Sure?"})
    assert decide(state, CONFIG, rows).action is Action.APPEND_USER
    await run(registry, rows, media)
    assert len(sdk.opened) == 1 and sdk.advanced[1][1:] == ("Sure?", [])


@pytest.mark.asyncio
async def test_rebuild_imports_history_images_as_user_blobs():
    sdk = SDK()
    registry = Registry(sdk)
    rows, media = admit(user_with(image_part(BLUE)), {"role": "assistant", "content": "Blue."},
                        user_with(image_part(RED)))
    await run(registry, rows, media)
    events, = sdk.opened
    assert [e["type"] for e in events] == ["user.message", "assistant.message"]
    assert events[0]["data"]["attachments"] == blobs(rows[0]["images"], media)
    assert events[0]["data"]["content"] == "What colour?"
    assert sdk.advanced[0][2] == blobs(rows[2]["images"], media)  # current turn separately


@pytest.mark.asyncio
async def test_compression_stripping_an_image_rebuilds_without_its_blob():
    sdk = SDK()
    registry = Registry(sdk)
    rows, media = admit(user_with(image_part(BLUE)))
    await run(registry, rows, media)
    stripped = {"role": "user", "content": [{"type": "text", "text": "What colour?"},
                                            {"type": "text", "text": "[Attached image — stripped after compression]"}]}
    rows, media = admit(stripped, {"role": "assistant", "content": "answer 1"}, {"role": "user", "content": "And?"})
    assert media == {}
    assert decide(registry.sessions["chat"], CONFIG, rows).reason == "history_changed"
    await run(registry, rows, media)
    assert len(sdk.opened) == 2
    assert not any("attachments" in e["data"] for e in sdk.opened[1])


@pytest.mark.parametrize("count", [3, 4, 6])
def test_history_keeps_only_the_newest_three_images(count):
    # A fixed cap, not the catalog's max_prompt_images (often 1): the runtime doesn't enforce that.
    images = [png((i, i, i)) for i in range(count)]
    first, *rest = images
    rows, media = admit(user_with(image_part(first), *(image_part(i) for i in rest[:-3])),
                        {"role": "assistant", "content": "ok"},
                        *[r for i in rest[-3:] for r in (user_with(image_part(i)), {"role": "assistant", "content": "ok"})])
    events = _history_events(rows, media)
    users = [e["data"] for e in events if e["type"] == "user.message"]
    sent = [base64.b64decode(b["data"]) for u in users for b in u.get("attachments", ())]
    assert sent == images[-3:]
    notes = [u["content"].split("\n", 1)[1] for u in users if "\n" in u["content"]]
    omitted = count - 3
    assert notes == ([] if not omitted else ["[Earlier image omitted]"] if omitted == 1
                     else [f"[{omitted} earlier images omitted]"])


def test_history_text_rows_are_unchanged():
    rows = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    events = _history_events(rows)
    assert events[0] == {"type": "user.message", "data": {"content": "hi"}}


# --- Advertising vision to Hermes ----------------------------------------------------------------

def test_capabilities_follow_the_loaded_catalog(fake, monkeypatch):
    from agent.image_routing import _lookup_supports_vision, decide_image_input_mode
    from tools.vision_tools import _accepts_tool_result_images

    caps = profile.model_capabilities
    assert caps.get("seeing", {}) == {}  # nothing loaded yet: unknown, no catalog load
    assert fake.calls == []
    create("seeing", [{"role": "user", "content": "hi"}])
    # The access cache expiring doesn't forget model capabilities.
    monkeypatch.setattr(catalog_module, "_cache", {})
    assert caps.get("seeing", {}) == {"supports_vision": True}
    assert caps.get("blind", {}) == {"supports_vision": False}
    assert caps.get("mystery", {}) == {}
    expected = {"seeing": (True, "native"), "blind": (False, "text"), "mystery": (None, "text"),
                "fusion": (True, "native"), "auto": (None, "text")}
    for model, (vision, mode) in expected.items():
        assert _lookup_supports_vision(profile.name, model, {}) is vision
        assert decide_image_input_mode(profile.name, model, {}) == mode
    # Tool-result images follow the same per-model answer (binaryResultsForLlm hand-back).
    assert profile.supports_vision_tool_messages is True
    assert _accepts_tool_result_images(profile.name, "seeing", {}) is True
    assert _accepts_tool_result_images(profile.name, "blind", {}) is False
    assert _accepts_tool_result_images(profile.name, "mystery", {}) is False
    invalidate_catalog_cache()
    assert known_vision("seeing") is None and caps.get("seeing", {}) == {}


@pytest.mark.parametrize("model, vision", [
    ("fusion", True), ("fusion-standard", True), ("fusion-high", True), ("fusion-max", True),
    ("fusion/high", True),  # legacy picker spelling
    ("fusion-ultra", None),  # a tier nobody has verified with an image
    ("auto", None),  # legacy SDK Auto: not verified
])
def test_verified_fusion_tiers_advertise_vision_without_a_catalog(fake, model, vision):
    from agent.image_routing import _lookup_supports_vision, decide_image_input_mode

    # Fusion advertising is static: no catalog load, so a cold process routes natively too.
    caps = profile.model_capabilities.get(model, {})
    assert caps.get("supports_reasoning") is False
    assert caps.get("supports_vision") is vision
    assert _lookup_supports_vision(profile.name, model, {}) is vision
    assert decide_image_input_mode(profile.name, model, {}) == ("native" if vision else "text")
    assert fake.calls == []


def test_fusion_image_turn_sends_blobs(fake):
    create("fusion", [user_with(image_part(BLUE))])  # output handling is test_fusion_*'s job
    call, = fake.calls
    assert call["model"] == "fusion" and call["fusion_tier"] == "standard"
    assert [b["mimeType"] for b in call["attachments"]] == ["image/png"]
