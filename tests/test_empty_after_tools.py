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
from test_handback import CONFIG, CRED, FUSION, GRANTLESS, NUDGE, USER, event, fixed, make_registry, results, run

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
