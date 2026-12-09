# Tool scope: Hermes executes every tool

The provider hands the Copilot runtime only Hermes's tool definitions and
expects every model tool call to come back as `external_tool.requested`.
The runtime also ships its own tools (built-ins, a bundled GitHub MCP server,
skills, sub-agents). If any of them stays visible, the model can call it in
the same batch as Hermes tools; the runtime then runs it itself and never
hands it back.

## What each session sets (SDK 2.0.9)

| Option | Value | Effect |
| --- | --- | --- |
| `tools.available_tools` | `custom:<name>` per Hermes tool | Allow-list by source. A bare name also matches a built-in or MCP tool of the same name (such as the bundled `web_search`). |
| `mcp.servers` | `{}` | No extra MCP servers. |
| `mcp.disabled_servers` | `["github-mcp-server"]` | The bundled GitHub MCP server is not started or authenticated. |
| `skills.enabled` / `included_builtin_skills` | `False` / `[]` | No runtime skills (Hermes has its own). |
| `agents.included_builtin_agents` / `local_discovery_only` | `[]` / `True` | No built-in sub-agents; agent discovery stays local. |
| `enable_config_discovery` | `False` | No repo/user config, instructions, MCP or plugin discovery. |
| permission handler | approve registered custom tools that don't require managed approval | Anything else is rejected even if it slipped through. |

Verified live: the `session.tool_baseline` event lists only Hermes tools, and
no event carries `mcpServerName`.

## What cannot be disabled

- The runtime's own model-side features that are not tools (Fusion routing,
  reasoning, compaction) are not affected by these options.
- `mcp.disabled_servers` cannot stop a server already running in a resident
  session that is resumed.
- Server names are matched exactly. A future runtime that renames or adds a
  bundled MCP server is still excluded by the `custom:` allow-list, but would
  be started until it is added to `BUILTIN_MCP_SERVERS`.

## Safety net

If the runtime runs a declared call itself (`tool.execution_complete` with no
`external_tool.requested` for that `toolCallId`), the turn treats the call as
settled, success or failure, and releases the remaining Hermes calls
immediately instead of waiting for a hand-back that never arrives. The native
call is never dispatched or replayed as a Hermes tool. Native completions and
MCP calls are logged at INFO with only the tool and owner names.

## API mode

The facade serves only `chat_completions`; `api_mode_for_model` returns it for
every model, so a delegated child with no explicit `api_mode` derives it even
for `gpt-5*` names. Core lets an explicit `api_mode` in config win over every
profile hook, so a route that pins `api_mode: codex_responses` (or a copied
`base_url`) for `copilot-sdk` is a config error. Calls to `client.responses`
fail immediately with a terminal 400 (`unsupported_request`) saying to remove
`api_mode` (and `base_url`) from the route's config.
