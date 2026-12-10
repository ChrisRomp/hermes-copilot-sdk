"""The staged/routing Fusion no-answer ledger (docs/DESIGN.md#fusion-turns-without-a-final-text-answer):
a nudge that ends empty again keeps the accepted round (#7), a new turn or a
fork supersedes a stale ledger (#5), ledgers are bounded (#6), and a retry's
images are part of the round (#4). No tool runs again in any of them."""
from copy import deepcopy
from dataclasses import replace

import pytest
from agent.context_compressor import _strip_images_from_content, _strip_images_from_tool_msg
from agent.message_sanitization import _strip_images_from_messages

from copilot_sdk import registry as registry_module
from copilot_sdk.errors import CopilotError
from copilot_sdk.facade import _Ticket
from copilot_sdk.reconcile import EVICTED_IMAGE, canonical
from copilot_sdk.registry import _round_matches, _same_rows, _same_turn, _settled_round, recovery
from test_empty_after_tools import ELSEWHERE, NEXT, _creates, _nudged, _routing_stop
from test_handback import (COMPACTED_HEAD, EXPLICIT, FUSION, GRANTLESS, NUDGE, USER, _single_pause, event,
                           make_registry, results, run)
from test_vision import image_part, png

TOOLS = ("fixture_lookup",)
ANSWER = [event("assistant.message", content="Done."), event("session.idle")]
# The nudged continuation re-routed into a staged cascade whose commit has no
# root answer: another no-answer ending.
STAGED_EMPTY = [event("session.fusion_resolved", pattern="cascade", fusionId="f1",
                      phasePlan=[{"kind": "primary"}, {"kind": "judge"}, {"kind": "repair"}]),
                event("session.fusion_completed", outcome="completed", fusionId="f1", commitId="c1"),
                event("session.idle")]


def _fusion():
    return _Ticket("fusion", None, False)


# --- #7: a nudge that ends empty again ---------------------------------------

@pytest.mark.asyncio
async def test_an_unhinted_retry_after_a_nudge_that_ended_empty_matches_the_original_round():
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], STAGED_EMPTY, ANSWER)
    again = await run(reg, [USER, assistant, *_nudged(replies)], config=FUSION, tools=TOOLS, ticket=_fusion())
    assert again.choices[0].finish_reason == "stop" and again.choices[0].message.content == ""
    # The ledger keeps the round Hermes accepted, not the hinted copy.
    assert reg._ledgers["sid"][1][-1]["content"] == replies[-1]["content"]
    done = await run(reg, [USER, assistant, *replies], config=FUSION, tools=TOOLS, ticket=_fusion())
    assert done.choices[0].message.content == "Done."
    assert len(wire.replies) == 1  # handed back once; the retries are rebuilt, never re-run
    assert wire.calls[-1][0] == "session.sendMessages" and wire.calls[-1][1]["messages"] == []


# --- #5: a new turn or a fork after a no-answer ledger -----------------------

@pytest.mark.asyncio
async def test_a_new_user_turn_with_a_fresh_batch_supersedes_the_ledger():
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER)
    done = await run(reg, [USER, assistant, *replies, NEXT, *ELSEWHERE], config=FUSION, tools=TOOLS,
                     ticket=_fusion())
    assert done.choices[0].message.content == "Done."
    assert len(wire.replies) == 1 and _creates(wire) == 2 and "sid" not in reg._ledgers
    assert wire.calls[-1][1]["messages"] == []


@pytest.mark.asyncio
async def test_a_fork_sharing_the_session_does_not_strand_the_main_turn():
    # A background-review fork's turn (another opening user message) ended in
    # a no-answer stop; the main turn's batch then arrives on the same key.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER)
    main = [{"role": "user", "content": "Main turn"}, *ELSEWHERE]
    done = await run(reg, main, config=FUSION, tools=TOOLS, ticket=_fusion())
    assert done.choices[0].message.content == "Done." and len(wire.replies) == 1


@pytest.mark.asyncio
async def test_a_changed_batch_in_the_same_turn_still_fails_closed():
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")])
    with pytest.raises(CopilotError, match="do not match a live SDK pause"):
        await run(reg, [USER, *ELSEWHERE], config=FUSION, tools=TOOLS, ticket=_fusion())
    assert len(wire.replies) == 1 and _creates(wire) == 1


# --- #6: bounded ledgers ------------------------------------------------------

@pytest.mark.asyncio
async def test_a_ledger_expires_with_the_session_ttl(monkeypatch):
    reg, *_ = await _routing_stop([event("session.idle")])
    assert "sid" in reg._ledgers
    now = registry_module.monotonic()
    monkeypatch.setattr(registry_module, "monotonic", lambda: now + reg.ttl + 1)
    await reg.collect()
    assert "sid" not in reg._ledgers


@pytest.mark.asyncio
async def test_ledgers_are_capped_oldest_first():
    reg, *_ = await _routing_stop([event("session.idle")])
    ledger = reg._ledgers["sid"]
    for n in range(registry_module._LEDGER_LIMIT + 5):
        reg._ledgers[f"old{n}"] = (*ledger[:3], ledger[3] - 100 + n)
    await reg.collect()
    assert len(reg._ledgers) == registry_module._LEDGER_LIMIT and "sid" in reg._ledgers and "old0" not in reg._ledgers


@pytest.mark.asyncio
async def test_recording_a_ledger_keeps_the_cap():
    # The request's collection runs before its ledger is recorded: a full
    # registry would sit one past the cap. Recording bounds it at once,
    # dropping the oldest ledger no request owns, never the one recorded.
    reg, wire = make_registry(_single_pause(route=False), [event("session.idle")])
    paused = await run(reg, config=FUSION, tools=TOOLS, ticket=_fusion())
    assistant, *replies = results(paused, content="executed")
    stamp = registry_module.monotonic() - 100
    for n in range(registry_module._LEDGER_LIMIT):
        reg._ledgers[f"old{n}"] = ("fingerprint", [], (), stamp + n)
    reg._owners["old0"] = object()  # a request decides on it: kept
    await run(reg, [USER, assistant, *replies], config=FUSION, tools=TOOLS, ticket=_fusion())
    assert len(reg._ledgers) == registry_module._LEDGER_LIMIT and "sid" in reg._ledgers
    assert "old0" in reg._ledgers and "old1" not in reg._ledgers and "old2" in reg._ledgers


@pytest.mark.asyncio
@pytest.mark.parametrize("expired", ["with-session", "ledger-only"])
async def test_a_ledger_past_its_ttl_is_absent_for_the_request_it_would_decide(monkeypatch, expired):
    # No collection ran since the ledger's TTL passed: the request arriving
    # now reads it as absent, its live settled round retired with it, so a
    # changed batch is handled statelessly rather than refused as lost state.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER)
    ledger = reg._ledgers["sid"]
    if expired == "with-session":
        now = registry_module.monotonic()
        monkeypatch.setattr(registry_module, "monotonic", lambda: now + reg.ttl + 1)
    else:
        reg._ledgers["sid"] = (*ledger[:3], ledger[3] - reg.ttl - 1)
    done = await run(reg, [USER, *ELSEWHERE], config=FUSION, tools=TOOLS, ticket=_fusion())
    assert done.choices[0].message.content == "Done."
    assert len(wire.replies) == 1 and "sid" not in reg._ledgers and wire.calls[-1][1]["messages"] == []


@pytest.mark.asyncio
async def test_a_live_ledger_is_kept_through_its_request():
    # Admission drops only an expired ledger: a nudge arriving in time
    # still continues the settled round it decides.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER)
    done = await run(reg, [USER, assistant, *_nudged(replies)], config=FUSION, tools=TOOLS, ticket=_fusion())
    assert done.choices[0].message.content == "Done."
    assert len(wire.replies) == 1 and wire.calls[-1][1]["messages"] == []


# --- #4: images are part of the round ----------------------------------------

def _round(digest):
    call = {"id": "c1", "type": "function", "function": {"name": "fixture_lookup", "arguments": "{}"}}
    return [{"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "shot", "images": ((digest, "image/png", 3),)}]


def test_a_retry_with_a_different_image_is_not_the_same_round():
    accepted = _round("d1")
    assert _round_matches(accepted, [USER, *_round("d1")])
    assert not _round_matches(accepted, [USER, *_round("d2")])
    assert not _round_matches(accepted, [USER, _round("d1")[0], {**_round("d1")[1], "images": ()}])


# --- pruning a ledger retires the live settled round --------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("eviction", ["ttl", "count"])
async def test_pruning_a_ledger_retires_the_live_settled_round(eviction):
    # A nudge that ended empty again: the ledger keeps the round first
    # accepted, the live state the hinted copy. Once the ledger goes, a retry
    # of the turn is handled statelessly, never judged against that copy.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], STAGED_EMPTY, ANSWER)
    await run(reg, [USER, assistant, *_nudged(replies)], config=FUSION, tools=TOOLS, ticket=_fusion())
    ledger = reg._ledgers["sid"]
    stamps = iter(range(1, 10 ** 6))

    def crowd():  # one more ledger than the cap, all newer than "sid"'s
        while eviction == "count" and len(reg._ledgers) <= registry_module._LEDGER_LIMIT:
            n = next(stamps)
            reg._ledgers[f"newer{n}"] = (*ledger[:3], ledger[3] + n)

    if eviction == "ttl":
        reg._ledgers["sid"] = (*ledger[:3], ledger[3] - reg.ttl - 1)
    crowd()
    # Collection spares the key being admitted (excluded): its ledger and
    # settled round stay (admission itself retires an expired one).
    reg._prune_ledgers(exclude="sid")
    assert "sid" in reg._ledgers and _settled_round(reg.sessions["sid"]) is not None
    crowd()
    await reg.collect()
    assert "sid" not in reg._ledgers and "sid" in reg.sessions
    assert _settled_round(reg.sessions["sid"]) is None
    done = await run(reg, [USER, assistant, *replies], config=FUSION, tools=TOOLS, ticket=_fusion())
    assert done.choices[0].message.content == "Done."
    assert len(wire.replies) == 1 and wire.calls[-1][1]["messages"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("eviction", ["ttl", "count"])
async def test_collection_keeps_a_ledger_its_request_owns(eviction):
    # A background collection while a request owns the key (admitted, its
    # decision possibly in progress) keeps the ledger and the live settled
    # round, however stale or crowded. Once the request lets go, the same
    # ledger is pruned like any other and takes its decision with it.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER)
    ledger = reg._ledgers["sid"]
    stamps = iter(range(1, 10 ** 6))

    def crowd():  # one more ledger than the cap, all newer than "sid"'s
        while eviction == "count" and len(reg._ledgers) <= registry_module._LEDGER_LIMIT:
            n = next(stamps)
            reg._ledgers[f"newer{n}"] = (*ledger[:3], ledger[3] + n)

    if eviction == "ttl":
        reg._ledgers["sid"] = (*ledger[:3], ledger[3] - reg.ttl - 1)
    crowd()
    reg._owners["sid"] = object()
    await reg.collect()
    assert "sid" in reg._ledgers and _settled_round(reg.sessions["sid"]) is not None
    del reg._owners["sid"]
    crowd()
    await reg.collect()
    assert "sid" not in reg._ledgers and _settled_round(reg.sessions["sid"]) is None
    assert len(reg._ledgers) <= registry_module._LEDGER_LIMIT


@pytest.mark.asyncio
async def test_a_nudge_that_ends_empty_again_refreshes_its_ledger(monkeypatch):
    # The nudge is activity on the ledger's turn: the ledger ages from it, like
    # the session, so it isn't collected while the session it decides lives.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], STAGED_EMPTY, ANSWER)
    start = registry_module.monotonic()
    monkeypatch.setattr(registry_module, "monotonic", lambda: start + reg.ttl / 2)
    await run(reg, [USER, assistant, *_nudged(replies)], config=FUSION, tools=TOOLS, ticket=_fusion())
    monkeypatch.setattr(registry_module, "monotonic", lambda: start + reg.ttl + 1)
    await reg.collect()
    assert "sid" in reg._ledgers
    done = await run(reg, [USER, assistant, *replies], config=FUSION, tools=TOOLS, ticket=_fusion())
    assert done.choices[0].message.content == "Done."
    assert len(wire.replies) == 1 and wire.calls[-1][1]["messages"] == []


@pytest.mark.asyncio
async def test_a_nudge_over_compressed_history_refreshes_the_ledger_origins():
    # CCR r4867614666: the nudge rebuilt over compressed history and ended
    # empty again. The ledger keeps the accepted round but takes the
    # compressed opening, so a new turn that keeps that history and repeats
    # the prompt is a new turn, not the settled turn's lost state.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], STAGED_EMPTY, ANSWER)
    await run(reg, [*COMPACTED_HEAD, assistant, *_nudged(replies)], config=FUSION, tools=TOOLS, ticket=_fusion())
    fingerprint, accepted, origins = reg._ledgers["sid"][:3]
    assert accepted[-1]["content"] == replies[-1]["content"] and list(COMPACTED_HEAD) in origins
    done = await run(reg, [*COMPACTED_HEAD, assistant, *replies, USER, *ELSEWHERE], config=FUSION, tools=TOOLS,
                     ticket=_fusion())
    assert done.choices[0].message.content == "Done."
    assert len(wire.replies) == 1 and "sid" not in reg._ledgers and wire.calls[-1][1]["messages"] == []


# --- a new user turn after a preserved opening ---------------------------------

@pytest.mark.asyncio
async def test_a_new_turn_repeating_the_prompt_supersedes_the_ledger():
    # The same prompt again, after the settled turn kept as history, with a
    # fresh batch: a new turn, not the settled turn's lost state.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER)
    done = await run(reg, [USER, assistant, *replies, USER, *ELSEWHERE], config=FUSION, tools=TOOLS,
                     ticket=_fusion())
    assert done.choices[0].message.content == "Done."
    assert len(wire.replies) == 1 and _creates(wire) == 2 and "sid" not in reg._ledgers
    assert wire.calls[-1][1]["messages"] == []


@pytest.mark.asyncio
async def test_a_new_turn_reusing_the_round_is_not_its_retry():
    # CCR r4867614699: a later user turn reuses the round's IDs, arguments
    # and results, so the request ends with a copy of the accepted round. The
    # preserved opening with a user row after it marks a new turn: handled
    # statelessly, not as the settled round's retry.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER)
    done = await run(reg, [USER, assistant, *replies, NEXT, assistant, *replies], config=FUSION, tools=TOOLS,
                     ticket=_fusion())
    assert done.choices[0].message.content == "Done."
    assert len(wire.replies) == 1 and _creates(wire) == 2 and "sid" not in reg._ledgers


@pytest.mark.asyncio
async def test_a_new_turn_ending_with_the_round_still_needs_the_ledgers_sign_in():
    # CCR round 4: the sign-in check doesn't wait on reading the turn. A
    # request ending with the settled round is refused under a sign-in with
    # no recorded grant even when it reads as a new turn, so a turn misread
    # can never carry the round past the check.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER, cred=GRANTLESS)
    with pytest.raises(CopilotError, match="no recorded grant"):
        await run(reg, [USER, assistant, *replies, NEXT, assistant, *replies], cred=GRANTLESS,
                  config=replace(FUSION, fingerprint=GRANTLESS.fingerprint), tools=TOOLS, ticket=_fusion())
    assert len(wire.replies) == 1 and _creates(wire) == 1


@pytest.mark.asyncio
async def test_a_new_turn_after_the_round_in_compressed_history_supersedes_the_ledger():
    # CCR r4867614742: compression rewrote the opening. The accepted round
    # followed by another prompt marks the new turn before last-user
    # equality is consulted.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER)
    summary = COMPACTED_HEAD[:1]
    done = await run(reg, [*summary, USER, assistant, *replies, NEXT, *ELSEWHERE], config=FUSION, tools=TOOLS,
                     ticket=_fusion())
    assert done.choices[0].message.content == "Done."
    assert len(wire.replies) == 1 and _creates(wire) == 2 and "sid" not in reg._ledgers


@pytest.mark.asyncio
async def test_a_compressed_new_turn_repeating_the_prompt_fails_closed():
    # CCR r4868448893 trade-off: with no opening kept, the round, the prompt
    # again and another batch can't be told from an earlier identical round,
    # the settled turn's opening and its edited declaration. Refused as lost
    # state rather than handled statelessly.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER)
    with pytest.raises(CopilotError, match="do not match a live SDK pause"):
        await run(reg, [*COMPACTED_HEAD[:1], USER, assistant, *replies, USER, *ELSEWHERE], config=FUSION,
                  tools=TOOLS, ticket=_fusion())
    assert len(wire.replies) == 1 and _creates(wire) == 1


def test_the_turn_boundary_rule_after_compression():
    declaration, result = accepted = _round("d1")
    summary, opening = COMPACTED_HEAD[:1], ([USER],)
    # A user row after the accepted round: a new turn. Repeating the prompt
    # before another batch is ambiguous (an earlier identical round, then
    # the opening): the same turn, so the batch fails closed.
    assert not _same_turn(opening, [*summary, USER, *accepted, NEXT, *ELSEWHERE], accepted)
    assert _same_turn(opening, [*summary, USER, *accepted, USER, *ELSEWHERE], accepted)
    # No user row after it: the same turn (a changed batch fails closed).
    assert _same_turn(opening, [*summary, USER, *ELSEWHERE], accepted)
    # Ending with the round and no opening kept: its retry, whatever came
    # before; the ledger's sign-in check decides.
    assert _same_turn(opening, [*summary, USER, *accepted, USER, *accepted], accepted, ends_with_round=True)
    # A batch reusing the declaration after a user row: the last copy is the
    # boundary, so the last user message decides (the prompt repeated fails
    # closed as the same turn's lost state).
    reused = [declaration, {**result, "content": "other shot"}]
    assert not _same_turn(opening, [*summary, USER, *accepted, NEXT, *reused], accepted)
    assert _same_turn(opening, [*summary, USER, *accepted, USER, *reused], accepted)
    # A kept opening decides either way.
    assert not _same_turn(opening, [USER, *accepted, NEXT, *accepted], accepted, ends_with_round=True)
    assert _same_turn(([USER, *accepted, NEXT],), [USER, *accepted, NEXT, *accepted], accepted,
                      ends_with_round=True)


@pytest.mark.asyncio
async def test_a_changed_batch_after_compression_still_fails_closed():
    # Compression keeps no opening as a prefix: the turn's last user message decides.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")])
    with pytest.raises(CopilotError, match="do not match a live SDK pause"):
        await run(reg, [*COMPACTED_HEAD, *ELSEWHERE], config=FUSION, tools=TOOLS, ticket=_fusion())
    assert len(wire.replies) == 1 and _creates(wire) == 1


def test_same_turn_detects_a_user_row_after_a_preserved_opening():
    call = {"id": "c0", "type": "function", "function": {"name": "fixture_lookup", "arguments": "{}"}}
    shot = {"role": "tool", "tool_call_id": "c0", "content": "shot", "images": (("d0", "image/png", 3),)}
    evicted = {"role": "tool", "tool_call_id": "c0", "content": "shot\n" + EVICTED_IMAGE}
    earlier = [{"role": "user", "content": "Look"}, {"role": "assistant", "content": "", "tool_calls": [call]}]
    origins = ([*earlier, shot, USER],)
    # Hermes's send path evicted the earlier image: still the preserved opening.
    assert _same_turn(origins, [*earlier, evicted, USER, *ELSEWHERE])
    assert not _same_turn(origins, [*earlier, evicted, USER, *ELSEWHERE, USER, *ELSEWHERE])
    # Rewritten (compressed) history: the last user message decides.
    assert _same_turn(origins, [*COMPACTED_HEAD, *ELSEWHERE])
    assert not _same_turn(origins, [*COMPACTED_HEAD[:-1], NEXT, *ELSEWHERE])


# --- the whole assistant declaration is part of the round ---------------------

def test_a_retry_with_a_changed_declaration_is_not_the_same_round():
    accepted = _round("d1")
    declaration, result = accepted
    assert not _round_matches(accepted, [USER, {**declaration, "content": "Something else"}, result])
    # What Hermes v0.23.2 resends for the declaration differs only in fields
    # canonical() normalizes: storage extras and reasoning dropped, None as "".
    resent = canonical({**declaration, "content": None, "reasoning": "thought", "reasoning_content": "thought",
                        "finish_reason": "tool_calls", "timestamp": 1.0,
                        "tool_calls": [{**call, "call_id": call["id"]} for call in declaration["tool_calls"]]})
    assert _round_matches(accepted, [USER, resent, result])


@pytest.mark.asyncio
async def test_a_retry_with_a_changed_declaration_fails_closed():
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER)
    changed = dict(assistant, content="An edited declaration")
    with pytest.raises(CopilotError, match="do not match a live SDK pause"):
        await run(reg, [USER, changed, *_nudged(replies)], config=FUSION, tools=TOOLS, ticket=_fusion())
    assert len(wire.replies) == 1 and _creates(wire) == 1


# --- a retry that drops images is still the settled turn ------------------------

# Hermes v0.23.2 resends a request without images after a model rejects them
# (agent/turn_recovery.py; agent/message_sanitization.py,
# _strip_images_from_messages): every row loses its image parts, and a tool
# row left empty gets a stand-in.
STRIPPED_TOOL = "[image content removed \u2014 server does not support images]"
PICTURED = {**USER, "images": (("u1", "image/png", 3),)}
LOST = (None, "results do not match a live SDK pause")


def _without_images(row, content=None):
    out = {key: value for key, value in row.items() if key != "images"}
    return out if content is None else dict(out, content=content)


def _settled(accepted, *origins):
    return (FUSION.fingerprint, accepted, origins)


def test_an_image_stripped_retry_of_the_settled_turn_fails_closed():
    # CCR r4867614625: the opening and the accepted result both lose their
    # images. Still the settled turn: refused as lost state under its ledger,
    # never handled as a new turn that skips the sign-in check.
    declaration, result = accepted = _round("d1")
    stripped = [_without_images(PICTURED), declaration, _without_images(result, "shot" + NUDGE)]
    assert recovery(None, FUSION, stripped, _settled(accepted, [PICTURED])) == LOST
    only_image = dict(result, content="")
    stripped = [_without_images(PICTURED), declaration, _without_images(only_image, STRIPPED_TOOL + NUDGE)]
    assert recovery(None, FUSION, stripped, _settled([declaration, only_image], [PICTURED])) == LOST


def test_same_turn_reads_an_opening_through_dropped_images():
    stripped = _without_images(PICTURED)
    placeholder = _without_images(PICTURED, PICTURED["content"] + "\n[Attached image \u2014 stripped after compression]")
    for opening in (stripped, placeholder):
        assert _same_turn(([PICTURED],), [opening, *ELSEWHERE])
        assert _same_turn(([*COMPACTED_HEAD[:-1], PICTURED],), [*COMPACTED_HEAD[:-1], opening, *ELSEWHERE])
        assert _same_turn(([PICTURED],), [*COMPACTED_HEAD[:-1], opening, *ELSEWHERE])
        assert not _same_turn(([PICTURED],), [opening, *ELSEWHERE, NEXT, *ELSEWHERE])
    # Other text, or other images, is another message.
    other_image = {**PICTURED, "images": (("u2", "image/png", 3),)}
    for other in (NEXT, other_image, _without_images(PICTURED, "Use the fixture again")):
        assert not _same_turn(([PICTURED],), [*COMPACTED_HEAD[:-1], other, *ELSEWHERE])


# --- the boundary is the last copy of the declaration ---------------------------

def test_an_earlier_copy_of_the_declaration_is_not_the_turn_boundary():
    # CCR r4868109068: compression kept an earlier turn that made the same
    # declaration. The user row after that older copy opened the settled
    # turn; it is not a new turn. The image-stripped retry keeps the ledger
    # and is refused as lost state, never imported statelessly.
    declaration, result = accepted = _round("d1")
    summary, earlier = COMPACTED_HEAD[:1], {"role": "user", "content": "Check the fixture"}
    older = [earlier, declaration, _without_images(result, "earlier shot")]
    retry = [*summary, *older, _without_images(PICTURED), declaration, _without_images(result, "shot" + NUDGE)]
    settled = _settled(accepted, [*older, PICTURED])
    assert recovery(None, FUSION, retry, settled) == LOST
    # A user row after the last copy still begins a new turn.
    later = [*retry[:-1], result, NEXT, *ELSEWHERE]
    assert recovery(None, FUSION, later, settled) == (registry_module._NEW_TURN, None)


# --- stand-ins sit where the image was ------------------------------------------

def _copies(row):
    """canonical() of *row* as Hermes v0.23.2 sends it, and of each copy that
    loses its images: compression's media strip and the send-path eviction
    replace every image part in place with a text stand-in
    (agent/context_compressor.py, _replace_image_parts); the image-rejection
    retry drops them (agent/message_sanitization.py)."""
    compressed = {**row, "content": _strip_images_from_content(row["content"])}
    evicted = _strip_images_from_tool_msg(row) if row["role"] == "tool" else compressed
    rejected = deepcopy(row)
    _strip_images_from_messages([rejected])
    return canonical(row, {}), [canonical(copy) for copy in (compressed, evicted, rejected)]


def _text(value):
    return {"type": "text", "text": value}


IMAGE_FIRST = {"role": "user", "content": [image_part(png()), _text("Use the fixture")]}
INTERLEAVED = {"role": "user", "content": [_text("Compare"), image_part(png()), _text("with this"),
                                           image_part(png((0, 255, 0)))]}
TOOL_FIRST = {"role": "tool", "tool_call_id": "c0", "content": [image_part(png()), _text("shot")]}
TOOL_BETWEEN = {"role": "tool", "tool_call_id": "c0", "content": [_text("before"), image_part(png()), _text("after")]}


@pytest.mark.parametrize("row", [IMAGE_FIRST, INTERLEAVED, TOOL_FIRST, TOOL_BETWEEN])
def test_a_row_reads_through_stand_ins_wherever_its_images_were(row):
    # CCR r4868109124: Hermes replaces an image part in place, so a stand-in
    # can come before or between the row's text, not only after it.
    known, copies = _copies(row)
    assert known.get("images") and copies[0]["content"] != known["content"]
    for copy in copies:
        assert _same_rows([known], [copy])
    # Any other change to the text is another row.
    compressed = copies[0]["content"]
    for other in (compressed + "\nextra", compressed.replace("\n", " "), STRIPPED_TOOL + "\n" + compressed,
                  compressed.replace(known["content"].split("\n")[-1], "changed")):
        assert not _same_rows([known], [{**copies[0], "content": other}])


def test_a_typed_line_that_reads_like_a_stand_in_is_text():
    typed = "[Attached image \u2014 stripped after compression]"
    known, (compressed, *_) = _copies({"role": "user", "content": [_text(typed + "\nLook"), image_part(png())]})
    assert _same_rows([known], [compressed])
    assert not _same_rows([known], [{**compressed, "content": "Look\n" + typed}])


def test_an_image_first_retry_after_compression_fails_closed():
    # CCR r4868109124: compression stripped the image-first opening and the
    # accepted result's image. Still the settled turn: refused as lost
    # state, never imported statelessly as a new turn.
    known, (opening, *_) = _copies(IMAGE_FIRST)
    declaration, result = accepted = _round("d1")
    shot = _without_images(result, "shot\n[Attached image \u2014 stripped after compression]" + NUDGE)
    assert recovery(None, FUSION, [*COMPACTED_HEAD[:1], opening, declaration, shot],
                    _settled(accepted, [known])) == LOST


# --- stand-ins read through canonical() trimming and image URLs ------------------

URL_OPENING = {"role": "user", "content": [_text("Use the fixture"),
                                           {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}]}
INDENTED_FIRST = {"role": "user", "content": [image_part(png()),
                                              _text("  [Attached image \u2014 stripped after compression]\nLook")]}


def test_an_image_url_part_dropped_by_hermes_reads_as_the_same_row():
    # CCR r4868448972: canonical() records a non-data image as an
    # "[Image URL: ...]" line, with no images field. Hermes drops or replaces
    # that part like any image part; the row is still the same message.
    known, copies = _copies(URL_OPENING)
    assert not known.get("images") and known["content"].endswith("[Image URL: https://example.invalid/a.png]")
    assert all(copy["content"] != known["content"] for copy in copies)
    for copy in copies:
        assert _same_rows([known], [copy])
    # Its text still compares whole, and a second stand-in is another row.
    for other in ("Use the fixture again", "Use the fixture\n" + EVICTED_IMAGE + "\n" + EVICTED_IMAGE):
        assert not _same_rows([known], [{**copies[0], "content": other}])


def test_an_image_url_retry_after_compression_fails_closed():
    # CCR r4868448972: compression stripped the opening's URL image and the
    # accepted result's image. Still the settled turn: refused as lost state.
    known, (opening, *_) = _copies(URL_OPENING)
    declaration, result = accepted = _round("d1")
    shot = _without_images(result, "shot\n[Attached image \u2014 stripped after compression]" + NUDGE)
    assert recovery(None, FUSION, [*COMPACTED_HEAD[:1], opening, declaration, shot],
                    _settled(accepted, [known])) == LOST


def test_a_stand_in_reads_through_trimmed_indentation():
    # CCR r4868449019: canonical() trimmed the indentation off an image-first
    # opening's text; once compression puts a stand-in first, that text is
    # no longer first and keeps its indentation.
    known, copies = _copies(INDENTED_FIRST)
    assert known["content"] == "[Attached image \u2014 stripped after compression]\nLook"
    for copy in copies:
        assert _same_rows([known], [copy])
    compressed = copies[0]["content"]
    # Indentation anywhere else is still text, and so is a second stand-in.
    for other in (compressed.replace("\nLook", "\n  Look"), compressed + "\n" + EVICTED_IMAGE,
                  "  " + compressed):
        assert not _same_rows([known], [{**copies[0], "content": other}])


def test_an_indented_image_first_retry_after_compression_fails_closed():
    known, (opening, *_) = _copies(INDENTED_FIRST)
    declaration, result = accepted = _round("d1")
    shot = _without_images(result, "shot\n[Attached image \u2014 stripped after compression]" + NUDGE)
    assert recovery(None, FUSION, [*COMPACTED_HEAD[:1], opening, declaration, shot],
                    _settled(accepted, [known])) == LOST


# --- the sign-in check doesn't depend on reading the turn ------------------------

def test_the_sign_in_check_covers_a_request_ending_with_the_settled_round():
    # CCR round 4 (common root): every turn misread used to skip the
    # ledger's sign-in check. A request ending with the settled round, even
    # with its images stripped, is checked however the turn reads; a pass
    # keeps the classification.
    declaration, result = accepted = _round("d1")
    stripped = _without_images(result, "shot\n" + STRIPPED_TOOL + NUDGE)
    signed_out = replace(FUSION, fingerprint=EXPLICIT.fingerprint)
    grantless = (GRANTLESS.fingerprint, accepted, ([USER],))
    no_grant = replace(FUSION, fingerprint=GRANTLESS.fingerprint)
    for last in (result, stripped):
        new_turn = [USER, declaration, result, NEXT, declaration, last]
        assert recovery(None, FUSION, new_turn, _settled(accepted, [USER])) == (registry_module._NEW_TURN, None)
        assert recovery(None, signed_out, new_turn, _settled(accepted, [USER])) == (
            None, "the Copilot sign-in changed during a tool pause")
        assert recovery(None, no_grant, new_turn, grantless) == (None, registry_module._NO_GRANT)
    # A request that doesn't end with the round keeps the stateless path.
    elsewhere = [USER, declaration, result, NEXT, *ELSEWHERE]
    assert recovery(None, signed_out, elsewhere, _settled(accepted, [USER])) == (registry_module._NEW_TURN, None)
    # The resemblance is for the sign-in check only: images still decide the round.
    assert not _round_matches(accepted, [USER, declaration, stripped])
    assert recovery(None, FUSION, [USER, declaration, stripped], _settled(accepted, [USER])) == LOST
    assert recovery(None, signed_out, [USER, declaration, stripped], _settled(accepted, [USER])) == (
        None, "the Copilot sign-in changed during a tool pause")


# --- turn boundaries: compaction summaries, ambiguous declarations, deleted rows --

# Hermes v0.23.2's standalone compaction summary row (agent/context_compressor.py:
# SUMMARY_PREFIX ... _SUMMARY_END_MARKER), user-role when the roles around it ask for it.
SUMMARY_ROW = {"role": "user", "content": (
    "[CONTEXT COMPACTION \u2014 REFERENCE ONLY] Earlier turns were compacted into the summary below.\n\n"
    "## Goal\nfixture summary\n\n"
    "--- END OF CONTEXT SUMMARY \u2014 respond to the message below, not the summary above ---")}
EDITED = [{"role": "assistant", "content": "",
           "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fixture_lookup", "arguments": '{"q":1}'}}]},
          {"role": "tool", "tool_call_id": "c1", "content": "other"}]


def test_a_compaction_summary_after_the_opening_is_not_a_new_turn():
    # CCR r4868448842: compression keeps the opening and inserts its summary
    # as a user row after it. Hermes marks that row; it opens no turn.
    declaration, result = accepted = _round("d1")
    nudged = [declaration, dict(result, content="shot" + NUDGE)]
    assert recovery(None, FUSION, [USER, SUMMARY_ROW, *nudged], _settled(accepted, [USER])) == (
        registry_module._EMPTY_STOP_RETRY, None)
    assert recovery(None, FUSION, [USER, SUMMARY_ROW, *EDITED], _settled(accepted, [USER])) == LOST
    # A summary merged into a real row is that row; a real user row still opens a turn.
    merged = {"role": "user", "content": SUMMARY_ROW["content"] + "\n\nNext question"}
    for row in (merged, NEXT):
        assert recovery(None, FUSION, [USER, SUMMARY_ROW, row, *EDITED], _settled(accepted, [USER])) == (
            registry_module._NEW_TURN, None)


@pytest.mark.parametrize("role", ["user", "assistant"], ids=["merged", "standalone"])
def test_a_restated_opening_is_still_the_settled_turn(role):
    from agent.context_compressor import ContextCompressor, SUMMARY_PREFIX, _INFLIGHT_TASK_REPLAY_HEADER

    compressor = ContextCompressor.__new__(ContextCompressor)
    compressor.quiet_mode = True
    summary = {"role": role, "content": SUMMARY_PREFIX + "\nfixture summary\n" + registry_module._SUMMARY_END}
    rows = compressor._reappend_inflight_user_task([summary], deepcopy(IMAGE_FIRST))
    head = [canonical(row, {}) for row in rows]
    assert len(head) == (1 if role == "user" else 2)
    assert _INFLIGHT_TASK_REPLAY_HEADER in head[-1]["content"]

    declaration, result = accepted = _round("d1")
    settled = _settled(accepted, [canonical(IMAGE_FIRST, {})])
    # The retry no longer has the accepted result image. The marked user
    # row isn't a new opening that could authorize importing the change.
    changed = [declaration, _without_images(result)]
    assert recovery(None, FUSION, [*head, *changed], settled) == LOST
    assert recovery(None, FUSION, [*head, *EDITED], settled) == LOST
    assert recovery(None, FUSION, [*head, *accepted], settled) == (registry_module._EMPTY_STOP_RETRY, None)
    assert recovery(None, FUSION, [*head, NEXT, *EDITED], settled) == (registry_module._NEW_TURN, None)


def test_an_edited_declaration_after_an_identical_earlier_one_fails_closed():
    # CCR r4868448893: compression kept an earlier turn's copy of the
    # declaration; the settled turn's own declaration came back edited. The
    # last copy is the old one, and the user row after it is the settled
    # turn's opening: ambiguous, so the same turn, and the batch is lost state.
    declaration, result = accepted = _round("d1")
    head = [*COMPACTED_HEAD[:1], declaration, result]
    assert recovery(None, FUSION, [*head, USER, *EDITED], _settled(accepted, [USER])) == LOST
    # Another prompt after the old copy is still a new turn.
    assert recovery(None, FUSION, [*head, NEXT, *EDITED], _settled(accepted, [USER])) == (
        registry_module._NEW_TURN, None)


def test_an_edited_declaration_after_older_turns_and_an_identical_declaration_fails_closed():
    # CCR r4878184067: compression kept an earlier turn's copy of the
    # declaration and several user turns after it before the settled
    # turn's opening. The last user row is still that opening: the same
    # turn, its edited batch refused as lost state, never imported (even
    # after a sign-in change).
    declaration, result = accepted = _round("d1")
    answer = {"role": "assistant", "content": "Earlier answer."}
    other = {"role": "user", "content": "Check another fixture"}
    head = [*COMPACTED_HEAD[:1], declaration, result, NEXT, answer, other, answer]
    settled = _settled(accepted, [USER])
    assert recovery(None, FUSION, [*head, USER, *EDITED], settled) == LOST
    signed_out = replace(FUSION, fingerprint=EXPLICIT.fingerprint)
    assert recovery(None, signed_out, [*head, USER, *EDITED], settled) == LOST
    assert recovery(None, signed_out, [*head, USER, *accepted], settled) == (
        None, "the Copilot sign-in changed during a tool pause")
    # Another prompt last is still a new turn, after the opening or not.
    for tail in ([USER, answer, NEXT], [NEXT]):
        assert recovery(None, FUSION, [*head, *tail, *EDITED], settled) == (registry_module._NEW_TURN, None)


def test_a_deleted_image_only_opening_is_still_the_settled_turn():
    # CCR r4868448938: Hermes's image-rejection retry deletes a user row left
    # empty (agent/message_sanitization.py, _strip_images_from_messages), so
    # the row before the opening becomes the last user row.
    declaration, result = accepted = _round("d1")
    answer = {"role": "assistant", "content": "Earlier answer."}
    opening = {"role": "user", "content": "", "images": (("u1", "image/png", 3),)}
    origin = [USER, answer, opening]
    stripped = [declaration, _without_images(result, "shot" + NUDGE)]
    assert recovery(None, FUSION, [USER, answer, *stripped], _settled(accepted, origin)) == LOST
    assert recovery(None, FUSION, [USER, answer, *EDITED], _settled(accepted, origin)) == LOST
    # A different last user row is still another turn.
    assert recovery(None, FUSION, [NEXT, answer, *EDITED], _settled(accepted, origin)) == (
        registry_module._NEW_TURN, None)


IMAGE_ONLY = {"role": "user", "content": [image_part(png())]}
URL_ONLY = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}]}


@pytest.mark.parametrize("row", [IMAGE_ONLY, URL_ONLY], ids=["data", "url"])
def test_a_kept_image_only_opening_after_compression_is_still_the_settled_turn(row):
    # CCR r4876993665: compression rewrote the prefix but kept the
    # image-only opening, as it was or with its image replaced by a
    # stand-in. It is still the settled turn's opening, beside the user row
    # before it (the image-rejection retry's deletion): a changed result
    # image is refused as lost state, never imported as a new turn.
    known = canonical(row, {})
    compressed = canonical({**row, "content": _strip_images_from_content(row["content"])})
    assert compressed["content"] == "[Attached image \u2014 stripped after compression]"
    declaration, result = accepted = _round("d1")
    changed = [declaration, _round("d2")[1]]
    earlier = {"role": "user", "content": "Check the fixture"}
    older = [earlier, declaration, _without_images(result, "earlier shot")]
    settled = _settled(accepted, [*older, known])
    for kept in (known, compressed):
        assert recovery(None, FUSION, [*COMPACTED_HEAD[:1], kept, *changed], settled) == LOST
        # After an identical earlier declaration, the one user row after it
        # is still this turn's opening: the edited batch is lost state.
        assert recovery(None, FUSION, [*COMPACTED_HEAD[:1], *older, kept, *EDITED], settled) == LOST
    # The row before it still stands in for the deleted opening, and another
    # last user row is still another turn.
    assert recovery(None, FUSION, [*COMPACTED_HEAD[:1], *older, *changed], settled) == LOST
    assert recovery(None, FUSION, [*COMPACTED_HEAD[:1], NEXT, *changed], settled) == (registry_module._NEW_TURN, None)


# --- the stand-in walk is bounded -----------------------------------------------

def _url(n):
    return {"type": "image_url", "image_url": {"url": f"https://example.invalid/{n}.png"}}


STAND_IN = "[Attached image \u2014 stripped after compression]"
# 400 URL images, then text: each URL line can pair with each stand-in.
MANY_URLS = {"role": "user", "content": [*map(_url, range(400)), _text("Compare these")]}


def test_a_stand_in_walk_past_its_budget_is_refused():
    # CCR r4876993761: a run of stand-ins against a run of image-URL lines
    # pairs every way (400 of each: ~160,000 states). The walk stops at its
    # budget, undecided, and the request is refused under the ledger (its
    # sign-in first, then as lost state), never handled as a new turn.
    known = canonical(MANY_URLS, {})
    # One stand-in more than it had images: never that row, but its text agrees.
    copy = {"role": "user", "content": "\n".join([*[STAND_IN] * 401, "Compare these"])}
    with pytest.raises(registry_module._Undecided):
        _same_rows([known], [copy])
    declaration, result = accepted = _round("d1")
    changed = [copy, declaration, _round("d2")[1]]
    assert recovery(None, FUSION, changed, _settled(accepted, [known])) == LOST
    signed_out = replace(FUSION, fingerprint=EXPLICIT.fingerprint)
    assert recovery(None, signed_out, changed, _settled(accepted, [known])) == (
        None, "the Copilot sign-in changed during a tool pause")


def test_a_row_whose_text_differs_is_told_apart_before_the_walk(monkeypatch):
    # CCR r4876993761's case: 400 stand-ins and other text. The lines the
    # walk would keep (blanks, stand-ins and image-URL lines aside) must
    # agree first, so this row is told apart with no budget at all, and its
    # request is the new turn it reads as.
    monkeypatch.setattr(registry_module, "_WALK_STATES", 0)
    monkeypatch.setattr(registry_module, "_WALK_PER_LINE", 0)
    known = canonical(MANY_URLS, {})
    other = {"role": "user", "content": "\n".join([*[STAND_IN] * 400, "Compare those"])}
    assert not _same_rows([known], [other])
    declaration, result = accepted = _round("d1")
    assert recovery(None, FUSION, [other, declaration, _round("d2")[1]], _settled(accepted, [known])) == (
        registry_module._NEW_TURN, None)
    # With no budget, a row the walk must read is undecided.
    with pytest.raises(registry_module._Undecided):
        _same_rows([known], [{"role": "user", "content": "\n".join([*[STAND_IN] * 400, "Compare these"])}])


LINES = "\n".join(f"line {n}" for n in range(20_000))
HUNDRED_URLS = {"role": "user", "content": [_text("Compare these"), *map(_url, range(100))]}


@pytest.mark.parametrize("row", [
    HUNDRED_URLS,
    {"role": "user", "content": [*map(_url, range(100)), _text("Compare these")]},
    {"role": "user", "content": [*(image_part(png((n, 0, 0))) for n in range(100)), _text("Compare these")]},
    {"role": "user", "content": [_text(LINES), image_part(png())]},
    {"role": "tool", "tool_call_id": "c0", "content": [image_part(png()), _text(LINES)]},
], ids=["urls-last", "urls-first", "data-images", "long-user", "long-tool"])
def test_a_large_realistic_row_still_reads_through_its_stand_ins(row):
    # CCR r4876993761: the budget leaves real rows room to spare: a hundred
    # images in one message, or tens of thousands of lines, still compare.
    known, copies = _copies(row)
    for copy in copies:
        assert _same_rows([known], [copy])


def _near_miss(n):
    # Text, then 120 image URLs (each origin its own): a copy with one
    # stand-in too many agrees on its text, so it is walked through, and the
    # walk pairs every stand-in with every URL line (2k² ≈ 29,000 states).
    return canonical({"role": "user", "content": [_text("Compare these"), *(_url(n * 1000 + i) for i in range(120))]},
                     {})


def test_one_decision_shares_one_stand_in_walk_budget():
    # Each origin's opening is a near miss that alone decides (about 29,000
    # states, under the 65,536 one row used to get to itself). Read across
    # three origins, as kept prefixes and then as openings, the walks pass
    # the one budget the decision shares: refused under the ledger (its
    # sign-in first, then as lost state), never read as a new turn.
    copy = {"role": "user", "content": "\n".join(["Compare these", *[STAND_IN] * 121])}
    origins = [[_near_miss(n)] for n in range(3)]
    for origin in origins:
        assert not _same_rows(origin, [copy])
    declaration, result = accepted = _round("d1")
    changed = [copy, declaration, _round("d2")[1]]
    assert recovery(None, FUSION, changed, _settled(accepted, *origins)) == LOST
    signed_out = replace(FUSION, fingerprint=EXPLICIT.fingerprint)
    assert recovery(None, signed_out, changed, _settled(accepted, *origins)) == (
        None, "the Copilot sign-in changed during a tool pause")
    # One origin's two walks (kept prefix, opening) fit: the new turn it is.
    assert recovery(None, FUSION, changed, _settled(accepted, origins[0])) == (registry_module._NEW_TURN, None)


def test_a_decision_reads_each_row_once_against_many_openings(monkeypatch):
    # CCR r4878184162: an origin ending with many image-only rows offers
    # each as an opening (_openings). Each failed comparison split and
    # projected the whole prompt again, unbudgeted: history × prompt. One
    # decision reads each row's lines once (_Walk.read).
    seen = []
    project = registry_module._text_lines
    monkeypatch.setattr(registry_module, "_text_lines", lambda lines: seen.append(len(lines)) or project(lines))
    origin = [USER, *(canonical({"role": "user", "content": [_url(n)]}, {}) for n in range(200))]
    assert len(registry_module._openings(origin)) == 201
    prompt = {"role": "user", "content": LINES}
    declaration, result = accepted = _round("d1")
    changed = [prompt, declaration, _round("d2")[1]]
    assert recovery(None, FUSION, changed, _settled(accepted, origin)) == (registry_module._NEW_TURN, None)
    assert seen.count(20_000) == 1
    assert sum(seen) < 20_000 + 2 * len(origin)


def _pictured_history(turns):
    # A long conversation whose every user row had images, a data image and
    # an image URL; the request carries compression's copy of each (stand-ins).
    known, sent = [], []
    for n in range(turns):
        row = {"role": "user", "content": [_text(f"Look at shot {n}\n  with care"), image_part(png((n, 0, 0))),
                                           _url(n)]}
        original, (compressed, *_) = _copies(row)
        reply = {"role": "assistant", "content": f"Seen shot {n}."}
        known += [original, reply]
        sent += [compressed, reply]
    return known[:-1], sent[:-1]


def test_a_long_pictured_history_over_several_origins_still_decides():
    # Every row of every kept origin is read through its stand-ins: many
    # walks, each linear, so the decision stays far inside the budget it
    # shares (each walked row adds its own lines' share).
    known, sent = _pictured_history(80)
    heavy, (heavy_copy, *_) = _copies(HUNDRED_URLS)
    long_row, (long_copy, *_) = _copies({"role": "user", "content": [_text(LINES), image_part(png())]})
    known, sent = [*known, heavy, long_row], [*sent, heavy_copy, long_copy]
    origins = [known[:39], known[:119], known]
    declaration, result = accepted = _round("d1")
    nudged = [*sent, declaration, dict(result, content="shot" + NUDGE)]
    assert recovery(None, FUSION, nudged, _settled(accepted, *origins)) == (registry_module._EMPTY_STOP_RETRY, None)


def test_a_retry_after_a_large_opening_is_still_rebuilt():
    known, (compressed, *_) = _copies(HUNDRED_URLS)
    declaration, result = accepted = _round("d1")
    nudged = [compressed, declaration, dict(result, content="shot" + NUDGE)]
    assert recovery(None, FUSION, nudged, _settled(accepted, [known])) == (registry_module._EMPTY_STOP_RETRY, None)


# --- a turn's retained origins are bounded ------------------------------------

def _rewrite(n):
    # One rewrite of a turn's opening (its history through the user row).
    return [{"role": "assistant", "content": f"Summary {n}"}, {"role": "user", "content": f"Use the fixture {n}"}]


def _origins(count, tail):
    origins = ()
    for n in range(count):
        origins = registry_module._carry(origins, [*_rewrite(n), *tail])
    return origins


def test_a_turn_keeps_its_latest_origins():
    # Each rewrite of the opening (compression, again and again over a long
    # turn) adds an origin; Hermes caps neither, so the turn keeps the latest.
    limit = registry_module._ORIGIN_LIMIT
    origins = _origins(limit + 2, ELSEWHERE)
    assert list(origins) == [_rewrite(n) for n in range(2, limit + 2)]
    # A kept opening sent again adds nothing; the turn still has dropped ones.
    assert registry_module._carry(origins, [*_rewrite(3), *ELSEWHERE]) == origins
    assert registry_module._dropped(registry_module._carry(origins, [*_rewrite(3), *ELSEWHERE]))
    assert not registry_module._dropped(_origins(limit, ELSEWHERE))


def test_a_batch_only_a_dropped_origin_could_place_fails_closed():
    # The kept origins don't place the batch in the turn, but the dropped one
    # does: refused under the ledger (its sign-in first), never a new turn.
    accepted = _round("d1")
    origins = _origins(registry_module._ORIGIN_LIMIT + 1, accepted)
    batch = [*_rewrite(0), *ELSEWHERE]
    assert recovery(None, FUSION, batch, (FUSION.fingerprint, accepted, origins)) == LOST
    signed_out = replace(FUSION, fingerprint=EXPLICIT.fingerprint)
    assert recovery(None, signed_out, batch, (FUSION.fingerprint, accepted, origins)) == (
        None, "the Copilot sign-in changed during a tool pause")
    # Nothing dropped: the same kept origins read it as a new turn.
    assert recovery(None, FUSION, batch, _settled(accepted, *origins)) == (registry_module._NEW_TURN, None)
    # A kept origin still decides the retry.
    retry = [*_rewrite(registry_module._ORIGIN_LIMIT), *accepted]
    assert recovery(None, FUSION, retry, (FUSION.fingerprint, accepted, origins)) == (
        registry_module._EMPTY_STOP_RETRY, None)


@pytest.mark.asyncio
async def test_a_retry_of_a_dropped_origin_keeps_the_waiting_pause():
    reg, wire = make_registry(_single_pause(route=True), ANSWER)
    limit = registry_module._ORIGIN_LIMIT
    opening, latest = _rewrite(0), _rewrite(limit)
    paused = await run(reg, latest, config=FUSION, tools=TOOLS, ticket=_fusion())
    handback = results(paused, content="executed")
    state = reg.sessions["sid"]
    # Model the origins carried into this pause. All retained rewrites have
    # a different last user row from the first opening.
    state.origins = _origins(limit + 1, [])
    assert opening not in state.origins and latest in state.origins
    before = list(wire.calls)
    try:
        with pytest.raises(CopilotError) as caught:
            await run(reg, opening, config=FUSION, tools=TOOLS, ticket=_fusion())
        assert caught.value.code == "copilot_tool_pause_waiting"
        assert wire.calls == before and not wire.replies
        assert reg.sessions["sid"] is state and state.pending
        done = await run(reg, [*latest, *handback], config=FUSION, tools=TOOLS, ticket=_fusion())
        assert done.choices[0].message.content == "Done."
        assert len(wire.replies) == 1 and _creates(wire) == 1
    finally:
        await reg.close()


@pytest.mark.asyncio
async def test_a_ledger_live_at_admission_outlasts_the_cleanup_wait(monkeypatch):
    # CCR r4878183776: the request waits for an evicted handle's cleanup
    # (_settled) after admission. A ledger live when the request was admitted
    # stays live for its decision however long that wait: a changed sign-in
    # is still refused under it, never rebuilt statelessly.
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")], ANSWER)
    clock = [registry_module.monotonic()]
    monkeypatch.setattr(registry_module, "monotonic", lambda: clock[0])
    reg._ledgers["sid"] = (*reg._ledgers["sid"][:3], clock[0] - reg.ttl + 1)
    settled = reg._settled

    async def slow(key, ticket):
        await settled(key, ticket)
        clock[0] += 2  # the TTL passes during the wait

    reg._settled = slow
    signed_out = replace(FUSION, fingerprint=EXPLICIT.fingerprint)
    with pytest.raises(CopilotError) as caught:
        await run(reg, [USER, assistant, *_nudged(replies)], config=signed_out, tools=TOOLS, ticket=_fusion())
    assert "sign-in changed" in str(caught.value)
    assert len(wire.replies) == 1 and _creates(wire) == 1
