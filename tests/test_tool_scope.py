"""Hermes owns every tool: runtime built-ins stay off, and a call the runtime
ran itself never blocks or joins the Hermes tool batch."""
import logging

import pytest

from copilot_sdk.errors import CopilotError
from copilot_sdk.facade import LazyFacade
from copilot_sdk.profile import profile
from copilot_sdk.sdk_compat import BUILTIN_MCP_SERVERS, _scope_options, _tool_options
from copilot_sdk.turn import Turn

HERMES = ("skill_view", "terminal", "web_search")


def event(kind, **data):
    return {"type": kind, "data": data}


def mixed_batch(native_success):
    """Redacted projection of a live turn: five declared calls, four handed to
    Hermes, one MCP tool run by the runtime (same name as a Hermes tool)."""
    declared = [{"toolCallId": f"c{i}", "name": "skill_view", "arguments": {"name": f"s{i}"}} for i in range(3)]
    declared.append({"toolCallId": "c3", "name": "terminal", "arguments": {"command": "true"}})
    declared.append({"toolCallId": "c4", "name": "web_search", "arguments": {"query": "q"},
                     "mcpServerName": "github-mcp-server", "mcpToolName": "web_search"})
    yield event("assistant.message", content="", toolRequests=declared)
    yield event("tool.execution_start", toolCallId="c4", toolName="web_search", mcpServerName="github-mcp-server")
    for row in declared[:4]:
        yield event("external_tool.requested", toolCallId=row["toolCallId"], requestId=f"r-{row['toolCallId']}",
                    toolName=row["name"], hasHandler=False, arguments=row["arguments"])
        yield event("tool.execution_start", toolCallId=row["toolCallId"], toolName=row["name"])
    yield event("tool.execution_complete", toolCallId="c4", success=native_success)


@pytest.mark.parametrize("native_success", [True, False])
def test_native_completion_releases_hermes_calls(native_success, caplog):
    turn = Turn(HERMES)
    events = list(mixed_batch(native_success))
    for row in events[:-1]:
        turn.observe(row)
    assert turn.batch() == []  # still waiting on the runtime's own call
    with caplog.at_level(logging.INFO, logger="copilot_sdk.turn"):
        turn.observe(events[-1])
    batch = turn.batch()
    assert [r.call_id for r in batch] == ["c0", "c1", "c2", "c3"]
    assert "web_search" not in {r.name for r in batch}
    response, released = turn.finish("fusion-high", idle=False)
    calls = response.choices[0].message.tool_calls
    assert len(calls) == 4 and response.choices[0].finish_reason == "tool_calls"
    assert released == batch
    lines = [r.getMessage() for r in caplog.records]
    assert any("web_search" in m and "github-mcp-server" in m for m in lines)
    assert all("query" not in m for m in lines)  # tool and owner names only


def test_tool_options_are_custom_qualified():
    cfg, _ = _tool_options([{"name": n, "description": "d", "parameters": {"type": "object"}} for n in HERMES])
    assert cfg["available_tools"] == [f"custom:{n}" for n in sorted(HERMES)]


def test_scope_options_disable_runtime_extras():
    opts = _scope_options()
    assert opts["mcp"] == {"servers": {}, "disabled_servers": list(BUILTIN_MCP_SERVERS)}
    assert "github-mcp-server" in BUILTIN_MCP_SERVERS
    assert opts["skills"]["enabled"] is False and opts["agents"]["included_builtin_agents"] == []
    assert _scope_options() is not opts  # fresh per session


@pytest.mark.parametrize("model", ["gpt-5.6-luna", "gpt-6-luna", "claude-sonnet-5"])
def test_delegated_child_uses_chat_completions(model):
    """A delegated child with no explicit api_mode derives chat_completions,
    including GPT-5+ names that other providers upgrade to Responses."""
    from run_agent import AIAgent

    assert profile.api_mode_for_model(model) == "chat_completions"
    assert AIAgent._provider_model_requires_responses_api(model, provider="copilot-sdk") is False


def test_responses_wire_fails_terminal_with_guidance():
    facade = LazyFacade("offline")
    with pytest.raises(CopilotError) as err:
        facade.responses.create(model="gpt-6-luna", input=[])
    assert err.value.terminal and "chat_completions" in str(err.value)
