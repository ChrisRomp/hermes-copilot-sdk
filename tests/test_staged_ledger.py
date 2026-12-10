"""The staged/routing Fusion no-answer ledger (docs/DESIGN.md#fusion-turns-without-a-final-text-answer):
a nudge that ends empty again keeps the accepted round (#7), a new turn or a
fork supersedes a stale ledger (#5), ledgers are bounded (#6), and a retry's
images are part of the round (#4). No tool runs again in any of them."""
import pytest

from copilot_sdk.facade import _Ticket
from copilot_sdk.registry import _round_matches
from test_empty_after_tools import _nudged, _routing_stop
from test_handback import FUSION, USER, event, run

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
