"""Characterize the read-evidence boundary on the pinned Hermes core."""
from dataclasses import replace
import json
from uuid import uuid4

import pytest
try:  # Hermes v1.0.x
    from tools.builtin.files.tool import read_file_tool
except ImportError:  # Hermes v0.23.2
    from tools.file_tools import read_file_tool

from test_handback import CONFIG, FIXTURES, USER, event, make_registry, results, run


def repair_rounds():
    batch = []
    for line in (FIXTURES / "cascade-repair.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["type"] == "external_tool.requested":
            # The disk log retains the external requests but only the *committed*
            # assistant messages. Supply the live SDK declaration for each pause.
            req = row["data"]
            decl = {"toolCallId": req["toolCallId"], "name": req["toolName"], "arguments": req["arguments"]}
            yield [*batch, event("assistant.message", toolRequests=[decl]), row]
            batch = []
        else:
            batch.append(row)
    yield [*batch, event("session.idle")]


@pytest.mark.asyncio
async def test_repair_gets_its_own_tool_results(tmp_path):
    reg, wire = make_registry(*repair_rounds())
    config = replace(CONFIG, model=("fusion", "high"))
    tools = ("read_file", "delegate_task")
    nonce, task_id = uuid4().hex, uuid4().hex
    (tmp_path / "fixture.txt").write_text(nonce)
    incoming, transcripts, ids = [USER], [], set()
    child_count = 0
    for name in (*tools, *tools):
        response = await run(reg, incoming, config=config, tools=tools)
        call, = response.choices[0].message.tool_calls
        assert call.function.name == name and call.id not in ids
        ids.add(call.id)
        if name == "read_file":
            path = tmp_path / json.loads(call.function.arguments)["path"]
            payload = read_file_tool(str(path), task_id=task_id)
        else:
            child_count += 1  # Count effects without dispatching a real child.
            payload = json.dumps({"receipt": child_count})
        transcripts.append(payload)
        incoming.extend(results(response, content=payload))

    final = await run(reg, incoming, config=config, tools=tools)
    assert final.choices[0].finish_reason == "stop"  # no dispatch from committed replay
    assert final.choices[0].message.content == "Committed repair answer"
    assert [r["requestId"] for r in wire.replies] == ["r1", "r2", "r3", "r4"]
    delivered = [r["result"]["textResultForLlm"] for r in wire.replies]
    assert delivered == transcripts  # in particular, don't substitute the solver's result
    first, child1, repair, child2 = map(json.loads, delivered)
    assert nonce in first["content"]
    assert repair["status"] == "unchanged" and repair["content_returned"] is False
    assert nonce not in delivered[2]
    assert (child1["receipt"], child2["receipt"]) == (1, 2)


def test_unchanged_stub_does_not_identify_earlier_bytes(tmp_path):
    # The stub names the requested path, not the resolved file/version that
    # matched core's tracker. Same arguments + an unchanged stub aren't proof.
    a, b, link = (tmp_path / name for name in ("a", "b", "link"))
    a.write_text("first")
    b.write_text("second")
    try:
        link.symlink_to(a)
    except (OSError, NotImplementedError):
        pytest.skip("requires symlink support")
    task_id = uuid4().hex

    def read(path):
        return json.loads(read_file_tool(str(path), task_id=task_id))

    assert "second" in read(b)["content"]  # previously seen by this task
    assert "first" in read(link)["content"]
    link.unlink()
    link.symlink_to(b)
    stub = read(link)
    assert stub["path"] == str(link) and stub["dedup"] is True
    assert stub["content_returned"] is False and link.read_text() == "second"
