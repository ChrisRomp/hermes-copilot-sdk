# Known limitations (Hermes v0.23.2 and v1.0.x)

These are mostly Hermes core seams that a provider plugin cannot change. Workarounds are listed where they exist.

Entries that name v0.23.2 describe core behavior verified on v0.23.2. The offline suite also runs against v1.0.3, but those core seams have not been re-audited there; treat them as likely, not confirmed, on v1.0.x.

## Model pickers

- **Cold or stale catalog.** Normal picker opens in Ink and Desktop read Hermes's on-disk catalog cache (`provider_models_cache.json`) and refresh it in the background. On a miss the provider shows zero models, or "needs setup", even when signed in, and the open picker is not updated when discovery finishes. The cache key also hashes unrelated process-environment tokens, so a gateway and a CLI with different environments can each see the other's row as stale.
  **Workaround:** reopen the picker, or use `/model --refresh` (Ink) / **Refresh Models** (Desktop). Refresh rebuilds every provider's catalog, not only this one.
- **Wrong Hermes runtime.** If the picker never shows the provider, check that the Hermes process (`type -a hermes`, or the launcher's interpreter) is v0.23.2 or v1.0.x. Older cores don't load this plugin.
- **Hidden IDs can be typed.** Pickers omit legacy `auto`, `fusion-standard` when `fusion` defaults to `standard`, and `fusion/<tier>` aliases, but `/model` may still soft-accept them with a validation note. Entitlement is checked against your account's catalog at inference time.
- **Saved slash-form selections.** A saved `fusion/high` may appear as an extra row. Reselect the canonical `fusion-high`; select it in `hermes model` to change the saved default.

## Labels

Pickers receive model **IDs** only; v0.23.2 has no per-model label field for provider plugins. Ink shows raw IDs, Desktop formats them locally (`fusion-high` → "Fusion High"), and the status bar shortens the ID. Classic `hermes model` adds notes such as **Default Fusion tier: Standard** from SDK metadata. Account-specific tier names from the SDK do not reach Desktop or Ink.

## Cost display

- Cost is recorded per session from provider-reported AI credits and stored in `estimated_cost_usd` with `cost_status=actual` and `cost_source=provider_cost_api` (v0.23.2 has no separate actual column path for this hook).
- **Desktop sidebar:** enable **Filters → Show → Cost** (Advanced interface mode). Rows show amounts of **$0.01 or more**; smaller sessions stay blank.
- **Context Usage popover and live usage events:** v0.23.2 doesn't project cost into `session.usage`, `session.info` or `message.complete`, so no cost row appears there for any provider.
- **Mixed-provider sessions:** if a session also uses another provider (for example a fallback), `cost_status`/`cost_source` follow the last call while `billing_provider`/`model` keep the first, so provenance can be contradictory. Tracked upstream in [hermes-agent#67764](https://github.com/NousResearch/hermes-agent/issues/67764).
- `/usage` shows plan quota only as reported by GitHub. Unlimited premium interactions do not imply unlimited AI credits; plan tier and metered balances show as unavailable when GitHub doesn't return them. `/usage` does not refresh a grant: if 65 minutes or less remain on an expiring grant, run a model turn to refresh it, then check `/usage` again.

## Fusion status rows

Hermes has no request-scoped provider status hook. The classic CLI prints Fusion status rows (`Fusion used <model>`, staged phase rows with elapsed time) inline. Desktop, Ink and messaging use existing out-of-band notices where supported, so you may not see one row per phase there. Status rows are never part of the answer, reasoning or model-visible history. A tool round that rebuilds its SDK session as a continuation runs over imported history and gets no new Fusion route event, so that round may show no `Fusion used` or phase rows; the answer is unaffected. Proposal: [hermes-agent#165775](https://github.com/NousResearch/hermes-agent/issues/165775).

## Fusion Cascade: repeated actions and missing read results

If the judge rejects a draft, the repair model can issue the solver's tool calls again **within the same turn**, even without a crash or retry. These are new live requests, not a replay of committed history. The first call's effects remain. For example, `delegate_task` can start and bill two children even when the SDK commits only the repair's call. After a rebuild (compression, a restart, a fallback model), a Cascade repair may restart without the judge's handoff and repeat the solver's work; the plugin has no workaround. A fixed model avoids Cascade repair, but does not guarantee exactly-once execution. For an action that must not repeat, use an idempotency key enforced by the destination, or keep the action out of the model's tool loop.

The repair model can see the draft summary without seeing the `read_file` result that supports it. If it asks for the same page, Hermes may return `status: unchanged, content_returned: false` and point to a result outside that phase's history. The final answer can then mark a value unverified even though the solver read it. Check the first tool result in the Hermes transcript; if you need current contents, start a fresh session with a fixed model and repeat **only the read**, not the action.

Hermes v0.23.2 advances the read-dedup generation after compression with `reset_file_dedup(task_id)`, but a provider never receives the Hermes `task_id`, so it can't target that reset at `session.fusion_handoff`. Calling it with no `task_id` would reset every session in the process (gateway-wide), and reaching into turn context for the ID is a private reach-in. `read_file` has no force-refresh argument either. The stub carries neither a file version nor the ID of the earlier result. Even the same absolute path can be a symlink with a different target. The plugin therefore forwards the actual tool result, rather than substituting potentially stale bytes or suppressing a new action by matching its arguments.

There is no supported SDK way to hand the draft's tool results to the repair phase: repair gets a handoff, not the draft's tool exchanges. There is also no flag marking a call as "a repeat of call X"; request and tool-call IDs identify invocations, not operations. Idempotency and result caching therefore belong in the tools on the Hermes side, not in the provider. A rejected draft's side effects are not rolled back.

## Model switching syntax

Use `/model fusion-high --provider copilot-sdk`. The v0.23.2 parser doesn't treat `copilot-sdk:fusion-high` as an explicit provider.

If a newly selected Fusion tier is rejected by policy, the provider restores the previous SDK session, but Hermes keeps the new row selected (there is no provider rollback hook). Reselect the previous model in `/model`.

`/reasoning <level>` is accepted on Fusion rows but ignored; Fusion manages effort per step. `/reasoning show|hide` still work.

## Updating a running gateway

An upgrade means a gateway restart: install, then restart the gateway (and dashboard). `hermes plugins install --force` hot-reloads the provider, but v0.23.2 has no hook to retire the superseded provider instance, and the plugin doesn't hand sessions from one loaded copy to another. Until the restart:

- The old SDK runtime child process stays alive (each reload adds ~120–150 MB).
- A turn the old copy holds (running, waiting on tools, or still cleaning up) gets the retryable `copilot_session_held` (503) from the new copy. The new copy refuses to start its runtime at all while an older or different copy holds sessions of the same profile: chat requests get `copilot_restart_required` (503), and metadata lookups (model list, context length, account quota) fall back to their answers without the runtime. Nothing in the old copy's sessions is touched. Hermes retries a 503, and turns waiting on tools continue after the restart: they're rebuilt from Hermes's history with the executed results (not resumed), and no tool runs again.
- A copy from before this release can't see a newer copy. The newer copy still sees the older one and leaves its sessions alone.

See [upgrades restart the gateway](DESIGN.md#upgrades-restart-the-gateway).

## Sessions and requests

- SDK sessions are process-local (30-minute idle TTL, up to 64). If the runtime process dies while Hermes stays up, a waiting tool pause is resumed in the next runtime and its results go to the original pending call ([resume](DESIGN.md#resume-after-a-runtime-loss)). That is the only case that resumes.
- **A gateway restart rebuilds a turn waiting on a tool.** After a gateway (Hermes) restart, a turn that was waiting on Hermes's tools is rebuilt from the results Hermes recorded: they're imported as history and continued with an empty send, so no tool runs again, but Fusion's mid-turn state is lost and the round may be re-routed and billed again. It isn't resumed: the pause record lives in the Hermes process, and the old process's runtime home is swept at the next start.
- **Two Hermes processes driving one Hermes session aren't coordinated.** If two Hermes processes (for example a gateway and a CLI on the same profile) send requests for the same Hermes session at the same time, each process's plugin decides on its own, and both can run a turn for it. Hermes doesn't guard that for any provider. Within one process, a session is only ever driven by one request at a time, and a waiting pause another runtime process positively holds is never resumed, abandoned or rebuilt beside (see below).
- **Resume falls back to a rebuild** (with the Fusion and billing costs below) when: a staged Fusion phase was in progress, the runtime would have to repair a damaged transcript, its pending calls differ in any way from the recorded pause, it refuses a result, or the hand-back changed settings (for example Hermes's fallback model). A turn that was running (not paused) when the runtime died isn't resumed: it fails with a retryable 503 and the retry rebuilds. If `sessions.checkInUse` reports that another process holds the session (at any point, including the check just before the paused session would be deleted), or the runtime doesn't confirm that deletion (it refuses or doesn't answer, or no runtime is up), nothing is resumed, deleted or rebuilt beside it, and the pause is kept as it is: the request fails with the retryable `copilot_session_held` (503) until that process lets go or a later deletion is confirmed. The deletion is retried on the session's next request, by the interrupt watcher, and by the next runtime after a runtime loss; `/new` starts a fresh conversation meanwhile.
- **Plaintext session logs on disk.** While a session lives, the runtime stores its transcript (system prompt, messages, tool arguments and results, images) unencrypted under the Hermes home, readable only by your user. It's deleted with the session, pruned after a day if a delete failed, removed at a graceful shutdown, and swept at the next start after a crash. Deletion is not a secure erase. See [what is stored on disk](DESIGN.md#what-is-stored-on-disk).
- **Long-running tools.** A session paused on Hermes's tool results is never expired or evicted, however long the tool runs (the runtime itself never expires a pending tool call), so the results go back to the live turn. If all 64 sessions are running turns or waiting on tools, a request that needs a new session gets a retryable `copilot_session_limit` (503) and Hermes retries it. Hermes gives model-provider plugins no session-end hook, so a pause whose Hermes session ends without handing results back stays open (and on disk) until that session sends again or the gateway exits. Re-sending the exact request that opened a pause still waiting on tools is refused with the terminal `copilot_tool_pause_waiting` (400) instead of starting a second tool batch, also after the turn was rebuilt (for example after compression or a fallback model); send the tool results, a new message, or cancel the turn.
- **Lost live state is handled statelessly.** When the live session is gone and can't be resumed (a Hermes restart, a cancelled or failed turn, a refused hand-back, a collected idle session, a failed resume), the next request is rebuilt from Hermes's history like any stateless provider: tool results in it are imported as history and continued with an empty send, so no tool runs again, but Fusion's mid-turn state is lost and the round may be re-routed and billed again at a full-prompt cost. A re-sent request runs again, as a retry does on any other provider; there is no lasting retry fence.
- **Hung runtime.** A runtime that stops answering liveness pings for `turn_idle_timeout_seconds` fails the turn, but the plugin doesn't restart it; restart the gateway.
- **Token refresh and resumed sessions.** Hermes keeps the token an agent was created with, so a session resumed after its sign-in's token was refreshed hands the plugin an old token. The plugin recognises the last 32 tokens a sign-in replaced (digests only) and uses the current one. Older keys, keys from before a re-sign-in, and sessions whose token was replaced before this release still fail with "Copilot SDK credential no longer matches a local sign-in"; start a new session or restart the gateway to pick up the current token.
- Tool hand-back is not exactly-once across a Hermes process crash or restart: the plugin never runs or replays a tool itself, and the retry is rebuilt from the results Hermes recorded. Only a runtime crash during a pause, with Hermes still running, resumes the pause instead.
- Inputs are text, plus images in user messages and tool results (see [Image input](#image-input)). Other attachments, structured responses, `n > 1`, required or named tool choice and logprobs are unsupported. `max_tokens`, `max_completion_tokens`, `temperature`, `top_p`, `seed` and `stop` are ignored.
- Models without an advertised context window (including Fusion on SDK 2.0.9) use a 200,000-token default. That's a fixed number, not a guarantee: the runtime may compact, truncate or clear what an individual Fusion model call sees (for example when the route picks a smaller-window model) while Hermes's transcript is unchanged. For exact prompt control, use a fixed model. See [context ownership](DESIGN.md#context-ownership).
- Cancelling a turn aborts the SDK session and waits up to 10 seconds for the runtime to report root idle before disconnecting or rebuilding (the [cancellation contract](DESIGN.md#cancellation-contract)). If idle doesn't arrive in time, or the runtime rejects the abort, the plugin logs a warning and continues; it doesn't hang.
- A Fusion turn can end without a final text answer. Cancelled and failed turns surface as `copilot_aborted` or the runtime error, and other no-text endings return an empty assistant message (see the [contract](DESIGN.md#fusion-turns-without-a-final-text-answer)). `copilot_fusion_missing_commit` (422) is reserved for an inconsistent commit (a committed message rewritten, or IDs that contradict `fusion_completed`); several committed messages are normal, and the last one decides the answer, as in the runtime. Don't resend automatically after a 422, because tools may already have run.
- GitHub.com only; GitHub Enterprise Server/data-residency hosts are untested.
- **Headless token without the opt-in.** v0.23.2 needs a registry env var to list an `api_key` provider, so `COPILOT_GITHUB_TOKEN` is declared to core, and core reads it from `.env` itself (startup and its per-turn credential refresh). There is no hook to stop core reading it. With `copilot_sdk.allow_headless_token` off and no native sign-in, the plugin rejects that key (whether it came from the profile's `.env` or the environment), and the turn fails with a sign-in message naming the setting. With a native sign-in, that sign-in is used instead. Unset the variable or sign in to clear the message.

## Diagnostic redaction

Plugin logs and upstream error details use pattern-based redaction, not a guarantee that every secret is removed. For example, query strings on relative URLs, home paths outside the recognized forms, and some bare base64 can survive it. Fusion status rows display model labels rather than exception text. The SDK writes runtime stderr through its own logger, outside the plugin's redactor. Review logs and error messages before sharing them.

## Image input

Vision-capable models (from the Copilot catalog, plus the verified Fusion tiers below) receive images in user messages and live tool results, and user-message images in rebuilt history ([design](DESIGN.md#image-input)). Limits:

- **First image in a fresh process.** For fixed models, vision support is advertised only after the process has loaded the model catalog. Building a Hermes agent for a Copilot SDK model loads it (through the context-length lookup), so agent turns see vision from the first message. Image routing that Hermes decides before it builds the agent doesn't, such as the gateway's routing of the first image after a restart. That path treats the model as non-vision and describes the image with Hermes's auxiliary vision model instead.
- **Fusion.** `fusion`, `fusion-standard`, `fusion-high` and `fusion-max` advertise vision: in live checks each tier routed an image turn to a single vision model and read the image. A multi-phase route (draft, judge, repair) with an image hasn't been observed, so a later phase model may not see it. Other Fusion tiers and the legacy `auto` ID use Hermes's text path.
- **Tool-result images** (browser or computer-use screenshots, `vision_analyze` results, MCP images) go to vision models with the tool result, live-verified on GPT and Claude models. Not verified on Fusion. Non-vision and unknown models get Hermes's text summary.
- **Tool-result images after a rebuild.** The SDK's history import has no tool-result attachments, so after a rebuild (restart, model or tier switch, compression) the model sees `[Image from this tool result not shown: …]` in place of each earlier tool image. That includes the batch being handed back when compression or a token refresh lands during a tool pause. Hermes's routine eviction of older screenshots from each request doesn't trigger a rebuild. A tool image in history doesn't count toward the 3-image history cap.
- **Non-`data:` image URLs** are passed verbatim as the text `[Image URL: …]` and never fetched. Don't include signed URLs or local paths you don't want sent to the model.
- **Layout.** A message's text parts are joined and its images attached after them, so interleaving of text and images within one message is lost.
- **History.** When a session is rebuilt (model switch, compression, restart), only the newest 3 user-message images are re-sent, whatever the model's `max_prompt_images`. Older ones become an `[Earlier image omitted]` (or `[N earlier images omitted]`) note.
- **Per-message image count.** The current message isn't capped at `max_prompt_images` (many models list 1). In live checks the runtime accepted two images in one message on `max_prompt_images: 1` models (`gpt-5.6-sol`, `claude-opus-5.5`), and the model read both. If the runtime does reject a turn, Hermes's normal error handling applies.
- **Size.** Images over 20 MiB, or over 64 MiB in total per request, are rejected as `image too large`, so Hermes shrinks them and retries.
- A model the catalog marks as non-vision rejects images with `does not support image input`. Hermes then retries without them and remembers the model.

## Context compression during a tool pause

Hermes gives providers no signal that it compressed the history, so the plugin
infers it from the history's shape. If a request ends with exactly the results
for the paused tool batch, and the assistant message that asked for them is
unchanged, while the earlier history differs from what the session saw, the plugin treats it as a
compression. It drops the paused SDK session and starts a fresh one from the
compressed history, with the executed results imported as history. Tools are
never re-run or replayed. The rebuilt session loses SDK-side cache, so the next
call costs a full prompt. Results that are partial, for an unknown call, or for
a changed call fail with `copilot_tool_state_lost` ("results or retry do not match a live SDK pause").

The same rebuild happens when the GitHub token is refreshed while a tool runs
(a long tool that crosses the token's 65-minute minimum lifetime): the hand-back
continues in a fresh session on the new token, with the same full-prompt cost.
If the sign-in changed during the pause (another account, or signing in again
as the same user), the turn stops with
"the Copilot sign-in changed during a tool pause". The same rebuild continues a
round that Hermes's fallback model re-sends after a hand-back timeout (see
[long turns and timeouts](#long-turns-and-timeouts)).

Hermes also rewrites the newest assistant turn when a model bundles several
deferred tools into one `tool_call` (seen with a Gemini model in a subagent
that uses tool search): it splits the call into one call per tool before running
them. The plugin recognizes that exact split by shape, too, and continues in a
fresh session with the results imported as history, at the same full-prompt
cost ([design](DESIGN.md#bundled-tool_call-split-by-hermes)). A split that
doesn't match the paused call exactly fails with "results or retry do not match
a live SDK pause (after Hermes split a bundled tool_call)". Hermes's other
rewrites of that turn, dropping a duplicate call or capping `delegate_task`
calls, still fail closed, because a paused call would have no result.

Under `auxiliary.compression.provider: auto`, Hermes writes the summary with
the main model. On Fusion that's a full cascade, which can take minutes and
keeps a paused turn waiting longer. Pinning compression to a lightweight model
shortens the wait (the rebuild still happens): see
[recommended configuration with Fusion](INSTALL.md#recommended-configuration-with-fusion).

Compression summaries and other auxiliary calls run on short-lived sessions
with no tools. Historical tool calls and results in their input are imported as
read-only history. An auxiliary request must end with a user message, and any
request that offers tools requires a Hermes session ID.

## Slow first output at high reasoning effort

Some models think for a long time before they emit anything. For example, gemini-4-carbon at `reasoning_effort: high` on a dense review prompt took 87–102 s over the plain Copilot API and gave no output at all within 200–300 s through the SDK runtime. The same prompt finishes in about 10 s at `medium` or `low`.

Silence alone doesn't end a turn while the runtime answers its liveness pings, so such a turn now waits until the turn cap (`copilot_sdk.turn_timeout_seconds`, default 1200 s). If it produced no progress at all by then, it fails as a terminal `copilot_no_progress` timeout (504, Hermes reason `timeout`, not retryable, fallback allowed), because an identical resend stalls the same way. If a route hits this, lower its reasoning effort, pick another model, or lower `turn_timeout_seconds` to fail sooner.

## Long turns and timeouts

Silence isn't treated as a stall: a Fusion judge, a long prefill or the runtime's own context compaction can send nothing for minutes. After about 20 s of quiet the plugin pings the runtime (one probe per runtime at a time). A turn fails early only when the runtime sends nothing and answers no ping for `copilot_sdk.turn_idle_timeout_seconds` (default 150 s), or its process or connection is gone. Otherwise it runs up to the per-turn cap `copilot_sdk.turn_timeout_seconds` (default 1200 s). See [INSTALL.md](INSTALL.md#configuration-reference).

- A prompt turn that made progress and then hit the cap, or whose runtime stopped answering, fails with Hermes's ordinary retryable timeout (504 `timeout`). A runtime that exited fails with a retryable 503.
- A turn that times out during a tool round (after Hermes sent tool results, including a turn rebuilt after compaction or a token refresh) fails with the terminal `copilot_handback_timeout` (504, reason `timeout`, not retryable, fallback allowed). The round is aborted and never resent as is. A configured fallback model re-sends the same messages, and the plugin continues the turn from the executed results under that model; no tool runs again. Without a fallback, start a new turn; for long turns, raise `copilot_sdk.turn_timeout_seconds`.
- Hermes re-sends a stream that failed with a server error once, without streaming, to look for a clearer error. The plugin answers that re-send with the same error and sends nothing to Copilot: for `copilot_handback_timeout` and `copilot_no_progress` (and any identical re-send in the next 120 s), and for a retryable prompt-turn timeout or runtime failure (only that one re-send, so Hermes's normal retries still run). Without this the re-send would run the stalled round or prompt a second time outside Hermes's retry budget.
- Hermes has its own stale-stream detector. In v0.23.2 this provider's synthetic endpoint uses Hermes's local-stream default (900 s unless configured otherwise). While the runtime makes progress or answers pings, the plugin sends empty keepalive chunks (at most every 5 s), so that detector stays quiet through silent stretches. If you raise `turn_idle_timeout_seconds` above Hermes's stale timeout, also raise `providers.copilot-sdk.stale_timeout_seconds`.
- Non-streaming calls get no keepalive chunks. They are bounded only by the plugin's limits and the caller's own timeout.
