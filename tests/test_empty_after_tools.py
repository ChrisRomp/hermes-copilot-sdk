"""An empty ending after a tool round is a model outcome, not a failure
(docs/DESIGN.md#an-empty-ending-after-a-tool-round): a model may end a
round with no text (an emoji reaction can be the reply). A fixed model or
Fusion Single returns an empty stop for Hermes's own empty-response handling
and keeps no record of the round: Hermes's nudged retry is rebuilt from its
own history like any stateless request, and no tool runs again. An empty
first round with no tools stays a retryable 503, and a live batch the SDK
never resolved stays an error."""
from dataclasses import replace

import pytest

from copilot_sdk.errors import CopilotError, classify
from copilot_sdk.facade import _Ticket
from copilot_sdk.registry import _settled_round
from test_handback import (CONFIG, CRED, FUSION, GRANTLESS, NUDGE, USER, _single_pause, event, fixed,
                           make_registry, results, run)

SINGLE = replace(FUSION, model=("fusion", "high"))
SETTINGS = {"fixed": CONFIG, "fusion-single": SINGLE}
IDLE_EMPTY = [event("assistant.message", content=""), event("session.idle")]


def _ticket(name):
    return _Ticket("fusion" if name == "fusion-single" else "fixed", None, False)


def _pause(name):
    """One tool round, paused on Hermes (a Fusion turn first resolves to Single)."""
    trace = list(fixed("single"))
    split = max(i for i, row in enumerate(trace) if row["type"] == "external_tool.requested") + 1
    head = ([event("session.fusion_resolved", pattern="single", phasePlan=[], fusionId="f1")]
            if name == "fusion-single" else [])
    return [*head, *trace[:split]]


COMPLETED = [event("session.fusion_completed", pattern="single", outcome="completed", commitId="c1"),
             event("session.idle")]


def _settled(name):
    """How the round ends after its hand-back: no text, no tools."""
    return COMPLETED if name == "fusion-single" else IDLE_EMPTY


async def _empty_stop(name, *after, ending=None, cred=CRED):
    reg, wire = make_registry(_pause(name), ending or _settled(name), *after)
    config = replace(SETTINGS[name], fingerprint=cred.fingerprint)
    paused = await run(reg, config=config, cred=cred, tools=("fixture_lookup",), ticket=_ticket(name))
    assert paused.choices[0].finish_reason == "tool_calls"
    assistant, *replies = results(paused, content="reacted")
    stop = await run(reg, [USER, assistant, *replies], config=config, cred=cred, tools=("fixture_lookup",),
                     ticket=_ticket(name))
    return reg, wire, stop, assistant, replies


def _creates(wire):
    return [n for n, _ in wire.calls].count("create")


def _kept_nothing(reg):
    # No ledger and no settled round: a retry of this turn is stateless.
    return "sid" not in reg._ledgers and "sid" not in reg.held() and _settled_round(reg.sessions.get("sid")) is None


def _nudged(replies):
    return [*replies[:-1], dict(replies[-1], content=replies[-1]["content"] + NUDGE)]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
async def test_idle_with_no_text_after_a_tool_round_is_an_empty_stop(name):
    reg, wire, stop, *_ = await _empty_stop(name)
    choice = stop.choices[0]
    assert choice.finish_reason == "stop" and choice.message.content == "" and not choice.message.tool_calls
    assert len(wire.replies) == 1  # the one live hand-back
    assert _kept_nothing(reg)


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [COMPLETED, IDLE_EMPTY, [event("session.idle")]],
                         ids=["completed", "empty-message", "bare-idle"])
async def test_fusion_single_empty_ending_after_tools_is_an_empty_stop_with_or_without_a_commit(ending):
    # The live case: Fusion Single on a tier reacts with a tool, then settles
    # with no text, whether or not the runtime reports fusion_completed.
    reg, wire, stop, *_ = await _empty_stop("fusion-single", ending=ending)
    choice = stop.choices[0]
    assert choice.finish_reason == "stop" and choice.message.content == "" and not choice.message.tool_calls
    assert len(wire.replies) == 1 and _kept_nothing(reg)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("cred", [CRED, GRANTLESS], ids=["granted", "grantless"])
async def test_hermes_nudge_after_the_empty_stop_is_rebuilt_statelessly(name, cred):
    # Nothing of the settled round is kept, so the nudged retry is a request
    # like any stateless provider's: rebuilt from its own history under its
    # own credential (no grant carried), with an empty send. No tool runs again.
    reg, wire, _, assistant, replies = await _empty_stop(
        name, [event("assistant.message", content="Noted."), event("session.idle")], cred=cred)
    nudged = _nudged(replies)
    done = await run(reg, [USER, assistant, *nudged], config=replace(SETTINGS[name], fingerprint=cred.fingerprint),
                     cred=cred, tools=("fixture_lookup",), ticket=_ticket(name))
    assert done.choices[0].message.content == "Noted." and done.choices[0].finish_reason == "stop"
    assert len(wire.replies) == 1  # neither handed back again nor re-dispatched
    assert _creates(wire) == 2
    imported = [p for n, p in wire.calls if n == "session.history.importConversation"][-1]
    last = imported["events"][-1]
    assert last["type"] == "tool.execution_complete" and last["data"]["result"]["content"] == nudged[-1]["content"]
    assert wire.calls[-1][0] == "session.sendMessages" and wire.calls[-1][1]["messages"] == []
    assert _kept_nothing(reg)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
async def test_a_nudged_retry_that_ends_empty_again_stays_on_hermes_ladder(name):
    # The nudged continuation settles empty too: another empty stop (not a 503
    # or a 400). Hermes's next retry, with another reminder or none, is
    # rebuilt from its own history again, running nothing.
    reg, wire, _, assistant, replies = await _empty_stop(
        name, [event("session.idle")], [event("assistant.message", content="Done."), event("session.idle")])
    again = await run(reg, [USER, assistant, *_nudged(replies)], config=SETTINGS[name], tools=("fixture_lookup",),
                      ticket=_ticket(name))
    assert again.choices[0].finish_reason == "stop" and again.choices[0].message.content == ""
    assert _kept_nothing(reg)
    done = await run(reg, [USER, assistant, *replies], config=SETTINGS[name], tools=("fixture_lookup",),
                     ticket=_ticket(name))
    assert done.choices[0].message.content == "Done."
    assert len(wire.replies) == 1 and _creates(wire) == 3


# A later user turn that ran on another provider (it executed its own tool
# batch there), then fell back to this one.
NEXT = {"role": "user", "content": "Now label it"}
ELSEWHERE = [{"role": "assistant", "content": "", "tool_calls": [
    {"id": "call_elsewhere", "type": "function", "function": {"name": "fixture_lookup", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "call_elsewhere", "content": "labelled elsewhere"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("history", ["full", "compressed"])
async def test_a_later_batch_after_the_empty_stop_is_rebuilt_statelessly(name, history):
    # With no record of the settled round there is nothing to match a later
    # batch against: it is imported as history and continued with an empty
    # send, and no tool runs again.
    reg, wire, _, assistant, replies = await _empty_stop(
        name, [event("assistant.message", content="Labelled."), event("session.idle")])
    head = ([USER, assistant, *replies] if history == "full"
            else [{"role": "user", "content": "[CONTEXT COMPACTION] Summary: the fixture was used."}])
    done = await run(reg, [*head, NEXT, *ELSEWHERE], config=SETTINGS[name], tools=("fixture_lookup",),
                     ticket=_ticket(name))
    assert done.choices[0].message.content == "Labelled." and done.choices[0].finish_reason == "stop"
    assert len(wire.replies) == 1 and _creates(wire) == 2
    imported = [p for n, p in wire.calls if n == "session.history.importConversation"][-1]
    assert imported["events"][-1]["data"]["result"]["content"] == "labelled elsewhere"
    assert wire.calls[-1][0] == "session.sendMessages" and wire.calls[-1][1]["messages"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
async def test_an_empty_first_round_with_no_tools_stays_a_retryable_503(name):
    head = ([event("session.fusion_resolved", pattern="single", phasePlan=[], fusionId="f1")]
            if name == "fusion-single" else [])
    reg, wire = make_registry([*head, *IDLE_EMPTY])
    with pytest.raises(CopilotError) as caught:
        await run(reg, config=SETTINGS[name], ticket=_ticket(name))
    assert caught.value.status_code == 503 and caught.value.body["code"] == "empty_response"
    assert classify(caught.value) is None  # Hermes applies its own recovery
    assert "sid" not in reg._ledgers


@pytest.mark.asyncio
async def test_a_live_batch_the_sdk_never_resolved_is_still_an_error():
    # The round's sibling request arrives, but its declared batch never
    # completes before the root goes idle: a genuine failure, not an empty stop.
    trace = list(fixed("parallel"))
    first = next(i for i, row in enumerate(trace) if row["type"] == "external_tool.requested") + 1
    reg, _ = make_registry([*trace[:first], event("session.idle")])
    with pytest.raises(CopilotError, match="did not resolve its live tool batch"):
        await run(reg, tools=("fixture_lookup", "fixture_label"))


def _declared(cid="id9", *after, slot=2):
    """A later round that declares a tool call: the runtime then requests it,
    settles it itself, or never does anything about it."""
    return [event("assistant.message", content="",
                  toolRequests=[{"toolCallId": cid, "name": "fixture_lookup", "arguments": {"slot": slot}}]), *after]


def _ending(name, *rows):
    return [*rows, *(COMPLETED if name == "fusion-single" else [event("session.idle")])]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
async def test_an_empty_stop_never_drops_a_declared_call_the_sdk_left_unresolved(name):
    # After a completed hand-back, the model declares another call, and the
    # runtime goes idle with no request or completion for it: an error, never
    # a successful empty stop that silently drops the call.
    with pytest.raises(CopilotError, match="did not resolve its declared tool calls") as caught:
        await _empty_stop(name, ending=_ending(name, *_declared()))
    assert caught.value.code == "copilot_tool_state_lost" and caught.value.terminal


@pytest.mark.asyncio
async def test_a_fusion_routing_no_answer_never_drops_an_unresolved_declared_call():
    # The documented routing-mode empty stop (the route never resolves) is an
    # empty stop too: a declared call the runtime left unresolved fails it.
    reg, wire = make_registry(_single_pause(route=False),
                              [*_declared(), event("assistant.message", content="unattributed"), event("session.idle")])
    paused = await run(reg, config=FUSION, tools=("fixture_lookup",), ticket=_Ticket("fusion", None, False))
    assistant, *replies = results(paused, content="executed")
    with pytest.raises(CopilotError, match="did not resolve its declared tool calls"):
        await run(reg, [USER, assistant, *replies], config=FUSION, tools=("fixture_lookup",),
                  ticket=_Ticket("fusion", None, False))


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("settled", [
    _declared("id9", event("tool.execution_complete", toolCallId="id9", success=True)),
    _declared("id9", event("tool.execution_complete", toolCallId="id9", success=False)),
    _declared("id1", slot=1),  # the handed-back call's declaration, seen again
], ids=["runtime-completed", "runtime-denied", "handed-back"])
async def test_an_empty_stop_over_declarations_the_runtime_settled_still_stands(name, settled):
    reg, wire, stop, *_ = await _empty_stop(name, ending=_ending(name, *settled))
    choice = stop.choices[0]
    assert choice.finish_reason == "stop" and choice.message.content == "" and not choice.message.tool_calls
    assert len(wire.replies) == 1 and _kept_nothing(reg)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
async def test_a_continuation_that_declares_a_call_it_never_requests_is_an_error(name):
    # The nudged retry (a rebuilt continuation, no live hand-back this turn)
    # declares a call and settles idle without requesting it.
    reg, wire, _, assistant, replies = await _empty_stop(name, _ending(name, *_declared()))
    with pytest.raises(CopilotError, match="did not resolve its declared tool calls"):
        await run(reg, [USER, assistant, *_nudged(replies)], config=SETTINGS[name], tools=("fixture_lookup",),
                  ticket=_ticket(name))
    assert len(wire.replies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("changed", [
    [event("assistant.message", content="",
           toolRequests=[{"toolCallId": "id1", "name": "fixture_lookup", "arguments": {"slot": 2}}])],
    [event("assistant.message", content="",
           toolRequests=[{"toolCallId": "id1", "name": "fixture_label", "arguments": {"slot": 1}}])],
], ids=["arguments", "name"])
async def test_a_reused_call_id_with_a_changed_declaration_is_not_a_replay(name, changed):
    # The handed-back call's ID, declared again with other arguments or another
    # tool: one ID as two calls, never dropped as a replay.
    with pytest.raises(CopilotError, match="declared one tool call ID as different calls") as caught:
        await _empty_stop(name, ending=_ending(name, *changed))
    assert caught.value.code == "copilot_tool_state_lost"


def _mixed_pause(name, sibling):
    """A mixed batch paused on Hermes: id1 is Hermes's call, and the runtime
    denied (or completed) its sibling id2 itself before the hand-back."""
    trace = list(fixed("permission"))
    split = max(i for i, row in enumerate(trace) if row["type"] == "external_tool.requested") + 2
    first = trace[:split]
    assert first[-1]["type"] == "tool.execution_complete" and first[-1]["data"]["toolCallId"] == "id2"
    first[-1] = event("tool.execution_complete", toolCallId="id2", success=sibling == "completed")
    head = ([event("session.fusion_resolved", pattern="single", phasePlan=[], fusionId="f1")]
            if name == "fusion-single" else [])
    return [*head, *first]


def _replay(id2_slot=2):
    """The mixed batch's declaration, seen again after the hand-back."""
    return event("assistant.message", content="", toolRequests=[
        {"toolCallId": "id1", "name": "fixture_lookup", "arguments": {"slot": 1}},
        {"toolCallId": "id2", "name": "fixture_label", "arguments": {"slot": id2_slot}}])


async def _mixed_empty_stop(name, sibling, *rows):
    reg, wire = make_registry(_mixed_pause(name, sibling), _ending(name, *rows))
    paused = await run(reg, config=SETTINGS[name], tools=("fixture_lookup",), ticket=_ticket(name))
    assert [c.id for c in paused.choices[0].message.tool_calls] and paused.choices[0].finish_reason == "tool_calls"
    assistant, *replies = results(paused, content="reacted")
    return reg, wire, await run(reg, [USER, assistant, *replies], config=SETTINGS[name], tools=("fixture_lookup",),
                                ticket=_ticket(name))


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("sibling", ["denied", "completed"])
async def test_a_replayed_mixed_batch_keeps_its_runtime_settled_sibling_settled(name, sibling):
    # The replay repeats the sibling the runtime denied or ran itself in the
    # earlier round: it is settled, not an unresolved call.
    reg, wire, stop = await _mixed_empty_stop(name, sibling, _replay())
    choice = stop.choices[0]
    assert choice.finish_reason == "stop" and choice.message.content == "" and not choice.message.tool_calls
    assert len(wire.replies) == 1 and _kept_nothing(reg)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("sibling", ["denied", "completed"])
async def test_a_settled_siblings_id_with_a_changed_declaration_is_not_a_replay(name, sibling):
    with pytest.raises(CopilotError, match="declared one tool call ID as different calls"):
        await _mixed_empty_stop(name, sibling, _replay(id2_slot=3))


def test_a_settled_sibling_with_unparsable_arguments_never_breaks_the_hand_back():
    # The runtime denied a call whose arguments aren't a JSON object: the next
    # round still begins, and only the same raw declaration replays it.
    from copilot_sdk.turn import Turn

    def declare(args):
        return {"type": "assistant.message", "data": {"content": "", "toolRequests": [
            {"toolCallId": "x1", "name": "fixture_lookup", "arguments": args}]}}

    turn = Turn(("fixture_lookup",))
    turn.observe(declare("not json"))
    turn.observe({"type": "tool.execution_complete", "data": {"toolCallId": "x1", "success": False}})
    turn.begin_round()
    turn.observe(declare("not json"))
    assert turn.unresolved() == []
    turn.begin_round()
    turn.observe(declare("other"))
    assert turn.unresolved() == ["x1"]
    assert turn.conflicted == {"x1"}


# A tool-call ID declared with more than one (name, arguments) identity in a
# turn is contradictory: the turn fails closed instead of ending in an empty
# stop that could drop one of them. Exact replays stay accepted.
def _declare(*rows):
    return event("assistant.message", content="", toolRequests=[
        {"toolCallId": cid, "name": "fixture_lookup", "arguments": args} for cid, args in rows])


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("rows", [
    [_declare(("id1", {"slot": 1})), _declare(("id1", {"slot": 2}))],
    [_declare(("id1", {"slot": 1}), ("id1", {"slot": 2}))],
    [_declare(("id9", {"slot": 2}), ("id9", {"slot": 3})),
     event("tool.execution_complete", toolCallId="id9", success=True)],
    [_declare(("id9", {"slot": 2})), event("tool.execution_complete", toolCallId="id9", success=True),
     _declare(("id9", {"slot": 3}))],
    [_declare(("id9", {"slot": 2})), event("tool.execution_complete", toolCallId="id9", success=False),
     _declare(("id9", {"slot": 2})), _declare(("id9", {"slot": 3}))],
], ids=["replay-then-conflict", "conflict-in-one-message", "conflict-in-one-message-then-completion",
        "completion-then-conflict", "denial-replay-then-conflict"])
async def test_a_call_id_declared_with_two_identities_fails_closed(name, rows):
    with pytest.raises(CopilotError, match="declared one tool call ID as different calls") as caught:
        await _empty_stop(name, ending=_ending(name, *rows))
    assert caught.value.code == "copilot_tool_state_lost" and caught.value.terminal


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("sibling", ["denied", "completed"])
async def test_a_settled_siblings_replay_then_conflict_fails_closed(name, sibling):
    # The earlier round's settled identity never masks a later conflicting
    # declaration of the same ID, even after an exact replay this round.
    with pytest.raises(CopilotError, match="declared one tool call ID as different calls"):
        await _mixed_empty_stop(name, sibling, _replay(), _replay(id2_slot=3))


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("rows", [
    [_declare(("id1", {"slot": 1}), ("id1", {"slot": 1}))],
    [_declare(("id1", {"slot": 1})), _declare(("id1", '{"slot": 1}'))],
    [_declare(("id9", {"slot": 2, "b": 1})), event("tool.execution_complete", toolCallId="id9", success=True),
     _declare(("id9", '{"b": 1, "slot": 2}'))],
], ids=["duplicate-in-one-message", "string-arguments", "completion-then-replay"])
async def test_exact_replays_of_a_call_id_are_still_accepted(name, rows):
    reg, wire, stop, *_ = await _empty_stop(name, ending=_ending(name, *rows))
    choice = stop.choices[0]
    assert choice.finish_reason == "stop" and choice.message.content == "" and not choice.message.tool_calls
    assert len(wire.replies) == 1 and _kept_nothing(reg)


def test_a_conflicting_redeclaration_never_enters_the_settled_identities():
    # The runtime settled x1 as one call; a conflicting redeclaration of x1 in
    # the same round poisons the turn, so no later round can replay either.
    from copilot_sdk.turn import Turn

    turn = Turn(("fixture_lookup",), after_tools=True)
    turn.observe({"type": "assistant.message", "data": _declare(("x1", {"slot": 1}))["data"]})
    turn.observe({"type": "tool.execution_complete", "data": {"toolCallId": "x1", "success": True}})
    turn.observe({"type": "assistant.message", "data": _declare(("x1", {"slot": 2}))["data"]})
    turn.begin_round()
    assert turn.settled == set()
    turn.observe({"type": "assistant.message", "data": _declare(("x1", {"slot": 1}))["data"]})
    with pytest.raises(CopilotError, match="declared one tool call ID as different calls"):
        turn.finish("m", idle=True)


# Fusion routing mode (the route never resolves): after a hand-back, the
# round's no-answer ending keeps its ledger however the runtime goes idle,
# so Hermes's nudged retry passes the grant and result checks.
ROUTING_ENDINGS = {"bare-idle": [event("session.idle")], "empty-message": IDLE_EMPTY,
                   "unattributed": [event("assistant.message", content="unattributed"), event("session.idle")]}


async def _routing_stop(ending, *after, cred=CRED):
    reg, wire = make_registry(_single_pause(route=False), ending, *after)
    config = replace(FUSION, fingerprint=cred.fingerprint)
    paused = await run(reg, config=config, cred=cred, tools=("fixture_lookup",), ticket=_Ticket("fusion", None, False))
    assistant, *replies = results(paused, content="executed")
    stop = await run(reg, [USER, assistant, *replies], config=config, cred=cred, tools=("fixture_lookup",),
                     ticket=_Ticket("fusion", None, False))
    return reg, wire, stop, assistant, replies


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ROUTING_ENDINGS.values(), ids=ROUTING_ENDINGS.keys())
async def test_a_routing_no_answer_after_tools_keeps_its_ledger(ending):
    reg, wire, stop, assistant, replies = await _routing_stop(ending, cred=GRANTLESS)
    choice = stop.choices[0]
    assert choice.finish_reason == "stop" and choice.message.content == "" and not choice.message.tool_calls
    assert reg.sessions["sid"].turn.no_answer and "sid" in reg._ledgers
    # The nudged retry is checked against the kept round: no recorded grant.
    with pytest.raises(CopilotError, match="no recorded grant"):
        await run(reg, [USER, assistant, *_nudged(replies)], config=replace(FUSION, fingerprint=GRANTLESS.fingerprint),
                  cred=GRANTLESS, tools=("fixture_lookup",), ticket=_Ticket("fusion", None, False))
    assert len(wire.replies) == 1 and _creates(wire) == 1


@pytest.mark.asyncio
async def test_a_routing_bare_idle_nudged_retry_with_a_changed_call_fails_closed():
    reg, wire, _, assistant, replies = await _routing_stop([event("session.idle")])
    call = assistant["tool_calls"][0]
    changed = dict(assistant, tool_calls=[dict(call, function=dict(call["function"], arguments="{}"))])
    with pytest.raises(CopilotError, match="do not match a live SDK pause"):
        await run(reg, [USER, changed, *_nudged(replies)], config=FUSION, tools=("fixture_lookup",),
                  ticket=_Ticket("fusion", None, False))
    assert len(wire.replies) == 1 and _creates(wire) == 1


@pytest.mark.asyncio
async def test_a_routing_first_round_that_goes_straight_to_idle_stays_a_retryable_503():
    reg, _ = make_registry([event("session.idle")])
    with pytest.raises(CopilotError) as caught:
        await run(reg, config=FUSION, ticket=_Ticket("fusion", None, False))
    assert caught.value.status_code == 503 and caught.value.body["code"] == "empty_response"
    assert "sid" not in reg._ledgers
