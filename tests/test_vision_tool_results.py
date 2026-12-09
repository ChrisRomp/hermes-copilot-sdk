"""Offline tool-result images: binaryResultsForLlm on live hand-back, notes on rebuild.

Every image here is synthetic (a generated 1x1 PNG). No real images.
"""
import base64

import pytest
from agent.context_compressor import _strip_images_from_tool_msg
from agent.message_sanitization import _looks_like_image_content_rejection
from test_handback import CONFIG as FIXED, CRED as FIXED_CRED, USER, fixed, make_registry, schema
from test_vision import BLUE, RED, create, digest, fake, image_part  # noqa: F401 (fake is a fixture)

from copilot_sdk.errors import CopilotError
from copilot_sdk.facade import _Ticket
from copilot_sdk.profile import profile
from copilot_sdk.reconcile import Action, canonical, reconcile, retired, tool_image_note
from copilot_sdk.registry import Live
from copilot_sdk.sdk_compat import _history_events

B64 = base64.b64encode(BLUE).decode()
CALL = {"role": "assistant", "content": "", "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "vision", "arguments": "{}"}}]}


def tool_with(*parts, cid="c1"):
    return {"role": "tool", "tool_call_id": cid, "content": list(parts)}


def text_part(value):
    return {"type": "text", "text": value}


# --- Admission -----------------------------------------------------------------------------------

def test_tool_image_row_holds_digests_and_keeps_text_untrimmed():
    media = {}
    row = canonical(tool_with(text_part("  shot\n"), image_part(BLUE)), media)
    assert row == {"role": "tool", "content": "  shot\n", "tool_call_id": "c1",
                   "images": ((digest(BLUE), "image/png", len(BLUE)),)}
    assert media == {digest(BLUE): ("image/png", BLUE)}


def test_tool_text_rows_keep_their_shape():
    row = canonical(tool_with(text_part("a"), text_part("b")), {})
    assert row == {"role": "tool", "content": "a\nb", "tool_call_id": "c1"}


def test_remote_url_in_a_tool_row_becomes_text():
    media = {}
    row = canonical(tool_with({"type": "image_url", "image_url": {"url": "https://example.invalid/x.png"}}), media)
    assert row["content"] == "[Image URL: https://example.invalid/x.png]" and "images" not in row and media == {}


# --- Rebuilds: history import has no tool-result attachments ----------------------------------

def test_history_import_turns_tool_images_into_a_note():
    media = {}
    rows = [canonical(r, media) for r in (USER, CALL, tool_with(text_part("shot"), image_part(BLUE)),
                                          {"role": "assistant", "content": "Blue."})]
    events = _history_events(rows, media)
    done, = [e["data"] for e in events if e["type"] == "tool.execution_complete"]
    assert done == {"toolCallId": "c1", "success": True, "result": {"content": (
        f"shot\n[Image from this tool result not shown: image/png, {len(BLUE)} bytes]")}}
    assert not any("attachments" in e["data"] for e in events)


def test_history_note_for_several_images_keeps_error_results():
    media = {}
    error = '{"error":"partial"}'
    row = canonical(tool_with(text_part(error), image_part(BLUE), image_part(RED)), media)
    assert tool_image_note(row["images"]) == "[2 images from this tool result not shown]"
    events = _history_events([canonical(CALL), row], media)
    done = events[-1]["data"]
    assert done["success"] is False and done["error"] == {"message": "partial"}
    assert done["result"]["content"] == error + "\n[2 images from this tool result not shown]"


# --- Live hand-back ------------------------------------------------------------------------------

def split(trace):
    at = max(i for i, row in enumerate(trace) if row["type"] == "external_tool.requested") + 1
    return trace[:at], trace[at:]


async def first_pause():
    reg, wire = make_registry(*split(list(fixed("single"))))
    response = await reg.run("sid", FIXED, [USER], credential=FIXED_CRED, tools=[schema("fixture_lookup")],
                             ticket=_Ticket("fixed", None, False))
    assistant = canonical(response.choices[0].message.model_dump(exclude_none=True))
    return reg, wire, assistant


async def hand_back(reg, rows):
    media = {}
    incoming = [canonical(r, media) for r in rows]
    return await reg.run("sid", FIXED, incoming, credential=FIXED_CRED, tools=[schema("fixture_lookup")],
                         ticket=_Ticket("fixed", None, False), media=media)


@pytest.mark.asyncio
async def test_live_hand_back_carries_tool_images_as_binary_results():
    reg, wire, assistant = await first_pause()
    cid = assistant["tool_calls"][0]["id"]
    done = await hand_back(reg, [USER, assistant, tool_with(text_part("shot"), image_part(BLUE), cid=cid)])
    assert done.choices[0].message.content == "final"
    ext = wire.replies[0]["result"]
    assert ext["textResultForLlm"] == "shot" and ext["resultType"] == "success"
    assert ext["binaryResultsForLlm"] == [{"type": "image", "data": B64, "mimeType": "image/png",
                                           "description": "image-1.png"}]
    assert [n for n, _ in wire.calls].count("create") == 1


@pytest.mark.asyncio
async def test_text_only_hand_back_has_no_binary_results():
    reg, wire, assistant = await first_pause()
    cid = assistant["tool_calls"][0]["id"]
    await hand_back(reg, [USER, assistant, {"role": "tool", "tool_call_id": cid, "content": "plain"}])
    assert "binaryResultsForLlm" not in wire.replies[0]["result"]


# --- Hermes's send-path eviction of older tool images --------------------------------------------

def test_send_path_retirement_matches_the_known_row():
    media = {}
    known = canonical(tool_with(text_part("shot"), image_part(BLUE)), media)
    # Hermes's own send-path rewrite, so the placeholder text can't drift from the plugin's check.
    evicted = _strip_images_from_tool_msg(tool_with(text_part("shot"), image_part(BLUE)))
    row = canonical(evicted, {})
    assert "images" not in row and retired(known, row)
    image_only = canonical(tool_with(image_part(BLUE)), {})
    assert retired(image_only, canonical(tool_with(text_part("[screenshot removed to save context]")), {}))
    # Anything else is a real history change.
    for content in ("shot", "shot\nother text\n[screenshot removed to save context]", "changed\n[x]"):
        assert not retired(known, {"role": "tool", "tool_call_id": "c1", "content": content})
    assert not retired(known, {**row, "tool_call_id": "c2"})


@pytest.mark.parametrize("known_parts, content", [
    pytest.param((), '{"error":"screenshot failed"}', id="image-only-error"),
    pytest.param((), "[screenshot removed]", id="image-only-other-placeholder"),
    pytest.param(("shot",), 'shot\n{"error":"screenshot failed"}', id="text-then-error"),
])
def test_only_hermes_s_placeholder_counts_as_retirement(known_parts, content):
    # Any other replacement text is a new tool result that must reach the session.
    known = canonical(tool_with(*map(text_part, known_parts), image_part(BLUE)), {})
    assert not retired(known, {"role": "tool", "tool_call_id": "c1", "content": content})


def test_image_only_result_replaced_by_an_error_rebuilds():
    media = {}
    rows = [canonical(r, media) for r in (USER, CALL, tool_with(image_part(BLUE)),
                                          {"role": "assistant", "content": "Blue."})]
    state = Live(FIXED, None, known=rows)
    later = [*rows[:2], {"role": "tool", "tool_call_id": "c1", "content": '{"error":"screenshot failed"}'},
             rows[3], {"role": "user", "content": "Next?"}]
    assert reconcile(state, FIXED, later).reason == "history_changed"
    later[2] = canonical(_strip_images_from_tool_msg(tool_with(image_part(BLUE))), {})
    assert reconcile(state, FIXED, later).action is Action.APPEND_USER


def test_retired_tool_images_do_not_rebuild_the_session():
    media = {}
    rows = [canonical(r, media) for r in (USER, CALL, tool_with(text_part("shot"), image_part(BLUE)),
                                          {"role": "assistant", "content": "Blue."})]
    state = Live(FIXED, None, known=rows)
    later = [*rows[:2], {"role": "tool", "tool_call_id": "c1", "content": "shot\n[screenshot removed to save context]"},
             rows[3], {"role": "user", "content": "Next?"}]
    assert reconcile(state, FIXED, later).action is Action.APPEND_USER
    later[2] = {"role": "tool", "tool_call_id": "c1", "content": "edited"}
    assert reconcile(state, FIXED, later).reason == "history_changed"


# --- Hermes gating -------------------------------------------------------------------------------

def test_known_non_vision_model_rejects_tool_images_with_hermes_phrase(fake):  # noqa: F811
    rows = [{"role": "user", "content": "look"}, CALL, tool_with(text_part("shot"), image_part(BLUE)),
            {"role": "assistant", "content": "Blue."}, {"role": "user", "content": "And?"}]
    with pytest.raises(CopilotError) as error:
        create("blind", rows)
    assert error.value.code == "copilot_image_unsupported"
    assert _looks_like_image_content_rejection(str(error.value.body))
    assert not fake.calls


def test_hermes_routes_tool_images_only_to_vision_models(fake):  # noqa: F811
    from tools.vision_tools import _accepts_tool_result_images

    create("seeing", [{"role": "user", "content": "hi"}])  # load the catalog
    assert profile.supports_vision_tool_messages is True
    assert _accepts_tool_result_images(profile.name, "seeing", {}) is True
    assert _accepts_tool_result_images(profile.name, "blind", {}) is False
    assert _accepts_tool_result_images(profile.name, "mystery", {}) is False
