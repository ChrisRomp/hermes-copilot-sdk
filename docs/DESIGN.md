# Design

How the `copilot-sdk` provider fits Hermes v0.23.2 and v1.0.x and the Copilot Python SDK 2.0.9, and which SDK behaviors the code relies on. Read this before changing turn handling, auth or accounting.

## Layout

```
plugin/                      # the installable plugin (what `#plugin` installs)
  plugin.yaml                # manifest: kind model-provider, microsoft-copilot-sdk==2.0.9
  __init__.py                # registers the provider via Hermes discovery; refuses cores without required hooks
  copilot_sdk/
    profile.py               # ProviderProfile hooks: create_client, picker_catalog, auth, usage, setup
    auth.py, device.py       # profile-pool grants, GitHub device flow and refresh
    catalog.py               # credential-scoped SDK catalog (60 s cache), Fusion tiers, policy
    facade.py                # OpenAI-shaped client Hermes calls; stateful turns
    runtime.py               # lazy, process-local SDK worker thread + asyncio loop + runtime child
    registry.py              # session ownership per (profile, Hermes session); idle TTL 30 min, max 64; pauses waiting on Hermes's tools never evicted; resume after a runtime loss, else rebuild-with-results recovery
    copies.py                # sees other loaded copies of the plugin (hot reload) so a session one holds is never touched; upgrade = restart
    reconcile.py             # canonical transcript; decides append / deliver tool results / rebuild
    turn.py, output.py       # event projection: live tool requests, committed root answer
    stream.py                # bridges an SDK attempt to Hermes's synchronous stream consumer
    limits.py                # turn idle and total timeout budgets
    usage.py                 # per-call AI-credit accounting
    account_usage.py         # /usage Account limits via account.getQuota
    notices.py, hermes_status.py  # Fusion status rows and the private UI adapter
    errors.py                # sanitized, OpenAI-shaped errors and recovery hints
    redact.py                # bounded, redacted rendering of upstream text for logs and errors
    sdk_compat.py            # the only module that touches SDK internals (imported lazily)
tests/                       # offline suite; fixtures/ are redacted projections of real SDK output
scripts/                     # dev harness, public-tree check
```

Importing the plugin never imports the SDK or starts a runtime; discovery, `hermes plugins list` and pickers stay cheap. The first request starts one SDK client per process, in a run directory under the Hermes home protected by a lease lock and swept on later startups. The run directory belongs to the process's runtime manager, not to one runtime: a runtime that crashes or exits is replaced in the same directory, so a waiting pause survives it ([resume after a runtime loss](#resume-after-a-runtime-loss)). Only a graceful shutdown removes it ([what is stored on disk](#what-is-stored-on-disk)).

## Authentication

- **Native grants live only in the Hermes profile's credential pool**, keyed by GitHub user ID, one row per account, with the client ID that created them. Login name is display only. There is no second token store; the SDK's own login store and the GitHub CLI are never read.
- **Device flow** (`device.py`) uses `github.com` to start and poll at GitHub's interval (honoring `slow_down`), handles denial, expiry and cancel, then uses `GET /user` on `api.github.com` for a stable ID. Only completed consent writes a row; a late poll after cancel or logout cannot recreate it. No OAuth scope is requested.
- **Client ID**: env `COPILOT_SDK_CLIENT_ID` → env `COPILOT_SDK_OAUTH_CLIENT_ID` → `copilot_sdk.oauth_client_id` → built-in `DEFAULT_CLIENT_ID` in `auth.py` (the project's public GitHub App, `Iv23ctnIT510aelITTn0`; not a secret). The placeholder or `none` means "not configured", and every sign-in surface shows `NOT_CONFIGURED`. A grant whose client ID differs from the current one is not used.
- **Token shapes**: `ghu_` (GitHub App, expiring and refreshable) and `gho_` (OAuth App, expiring or not). Refresh uses the client ID only (no secret) and replaces both tokens atomically under the pool lock; concurrent refreshes coalesce, and a peer's rotation is re-read and re-checked.
- **Minimum TTL**: the SDK validates a token for strictly more than one hour, so a session is (re)built only with a token that has more than 65 minutes left; otherwise the grant is refreshed first. Non-expiring `gho_` tokens have no TTL; a `401` means sign in again.
- **Session binding**: each SDK session gets an explicit token for its bound account, passed over the SDK's stdio channel, never on argv or in the child environment. After a refresh or account change the SDK session starts fresh; a refresh during a tool pause carries the executed batch over (see [token refresh during a pause](#token-refresh-during-a-pause)). Quota, policy and rate-limit errors never rotate to another account; an expired or rejected refresh token requires sign-in, never fallback.
- **Sign-in identity**: every sign-in writes a fresh random `grant_id` into its row's `extra`, next to the app's client ID. The row ID is the GitHub user ID, so a same-user re-sign-in keeps the row but gets a new `grant_id`; a refresh keeps both. A resolved native credential carries `(client ID, grant_id)` (`auth.grant_of`), and its fingerprint is `(row ID, grant, token digest)`. A binding is pinned to the row, app and grant it first resolved (a refresh keeps all three) and refuses the row once a re-sign-in replaces its grant. Carrying a live tool pause forward (delivered to it, or rebuilt from it; see [hand-back](#tool-hand-back)) requires the same row **and** a recorded, identical grant (`registry._same_grant`): a refreshed token of one sign-in continues; a re-sign-in, another app or another account does not. A native credential without a recorded grant (a row whose `client_id` matches the current app but that has no `grant_id`) never carries a pause into a replacement SDK session, not even with an unchanged token, because its sign-in can't be verified: the hand-back, or a Fusion empty-stop recovery (see [Fusion turns without a final text answer](#fusion-turns-without-a-final-text-answer)), fails closed with "the Copilot sign-in has no recorded grant" and asks for a new sign-in, and nothing is dispatched. Such a row still serves ordinary new turns, and an unchanged credential still delivers results to its own live SDK session (no session or sign-in is crossed). A row with no `client_id`, or another app's, isn't used at all (see Client ID above). Every sign-in since the first release records a grant. Explicit tokens carry no grant and must match exactly. These gates apply to a *live* tool round only: once no live round remains, a request is handled like any stateless provider's, under its own credential (see [lost live state](#lost-live-state)).
- **Stale keys from core**: Hermes v0.23.2 builds an agent with the pool token current at that moment and doesn't update `agent.api_key` when the pool row is refreshed (only its error recovery rebinds). A resumed session, such as a Desktop follow-up, then builds the facade from a token its own row has since replaced. So `refresh_credential` returns, and core stores in the row's `extra`, `prior_token_digests`: SHA-256 digests of the replaced tokens, each tagged with the row's `grant_id`, newest last, at most 32 (over a week of GitHub's ~8-hour tokens). `auth.owns_token` matches a key against the current token or that history, and the facade binding and account usage use it, so a replaced token of the same sign-in resolves to the row's current token. A re-sign-in writes a new `grant_id` and no history, so its predecessor's tokens, another account's tokens and unknown keys still fail with a terminal 401 ("no longer matches a local sign-in" or "no longer usable"). The history never stores a token.
- **Headless**: `COPILOT_GITHUB_TOKEN` is used only with `copilot_sdk.allow_headless_token: true`, via Hermes's scoped secrets, and only when no native grant exists. It isn't stored or refreshed. Ambient `GH_TOKEN`/`GITHUB_TOKEN` are stripped from the runtime environment. The opt-in is enforced where the plugin accepts a credential (`auth.explicit_token` for the facade binding and account usage; status and catalog checks read the variable only through the same gate), not only where it reads the variable: Hermes v0.23.2 declares the provider's registry env var to core, and core's per-turn `.env` credential refresh (`agent/client_lifecycle.py`) can hand that value to the facade itself. With the flag off, a profile without native rows rejects every non-native key with a terminal 401 that names the setting, before anything is submitted to the SDK; native rows still win over any env key (the managed-worker case). To tell an ambient key from a removed device login, `auth.ambient_tokens` reads `COPILOT_GITHUB_TOKEN` both as the profile's scoped secret and through core's own `agent.credential_pool.get_env_prefer_dotenv` (the active profile's `.env` first), so whichever value core hands the facade, including a `ghu_`/`gho_` value that is only in `.env` or differs from the shell, is recognised as ambient: it binds the native row when one exists, and otherwise gets the opt-in message. The `.env` read follows the active Hermes home, so another profile's file is never ambient here. It only identifies provenance; authorizing the headless token still goes through `fallback_secret` and the opt-in. The registry declares only `COPILOT_GITHUB_TOKEN` (core needs one env var to list an `api_key` provider at all). There is no developer token in the shipped path: `scripts/dev-harness.sh` reads its own `COPILOT_SDK_DEV_TOKEN` (or `gh auth token`) and hands it to a throwaway home as `COPILOT_GITHUB_TOKEN` with the opt-in set.
- SDK init or auth failure is terminal for the route; the provider never falls through to plain HTTP.

## Catalog and model IDs

`models.list` is fetched per credential (cached 60 s) and shared by pickers, setup and inference. A cache miss joins the credential's in-flight fetch and gets its result or error, so a burst of misses costs one RPC. A forced refresh, or the first miss after invalidation, starts a new fetch instead. Only the most recently started fetch may update the shared catalog and vision flags, so invalidation also stops an in-flight fetch from repopulating the cache. A failed fetch publishes nothing. Cancelling a caller that joined doesn't cancel the fetch. If the caller that started the fetch is cancelled, the RPC is cancelled too and the callers waiting on it retry. Production callers all run on the runtime manager's single loop. A miss on another loop fetches for itself without joining or replacing that loop's fetch; only if that loop has stopped does the miss start a new fetch.

Policy is kept as reported: explicit `enabled`, explicit blocked, and *missing* policy are distinct; blocked rows are disabled in CLI setup and omitted from pickers. Tier IDs, the default tier and names are discovered, never hardcoded.

Discovery resolves its account with `choose_pool_key(..., mode="choose")`: the pick inference would make, without counting it. A counted pool `select` writes `request_count` to `auth.json`, and Hermes v1.0.x hashes `auth.json` into the provider-models cache fingerprint, so a counted pick would make every refresh's cache row unreadable to the next non-blocking picker read (an empty Desktop picker).

- `fusion` → `model="fusion"` with the account's advertised default `fusionTier`.
- `fusion-<tier>` → explicit tier; `fusion/<tier>` is an input alias only.
- `auto` (legacy) stays legacy Auto; it is not rewritten to Fusion and is omitted from choices.

A requested ID is checked against the actual catalog at inference, so a soft-accepted typed ID is not an entitlement bypass. Fusion has no advertised context window in SDK 2.0.9; models without one use 200,000 tokens.

## Turns and session pinning

Main-agent calls reuse an SDK session keyed by Hermes profile and session ID (30-minute idle TTL, at most 64 live; a pause waiting on Hermes's tool results is never evicted or expired, see [waiting pauses](#waiting-pauses)). `reconcile.py` compares Hermes's canonical history with what the SDK session has seen and does exactly one of: append the new user message, deliver an exact batch of pending tool results, or rebuild a fresh session from the complete history. Anything ambiguous rebuilds or fails; it never guesses. Auxiliary calls without a session ID are tool-free and ephemeral. Sessions are process-local. A runtime crash or replacement during a tool pause resumes the same SDK session ([resume after a runtime loss](#resume-after-a-runtime-loss)); a Hermes restart rebuilds from history (see [lost live state](#lost-live-state)).

Model and Fusion tier switches apply only at user-turn boundaries, never during a tool pause. Catalog and context-length rejections leave an idle session intact; a Fusion tier switch stages a candidate session and confirms it on the next final answer, restoring the previous confirmed SDK session on rejection or cancellation without replay or fallback.

## Tool hand-back

Hermes, not the SDK, executes tools.

- The SDK session gets **handler-less** definitions for exactly the tool names Hermes exposes; only those custom names are approved at the SDK permission layer, and managed approvals are not overridden.
- A handler-less call yields `external_tool.requested` with full arguments, the tool-call ID and a request ID, then pauses. The provider returns those as OpenAI `tool_calls`; Hermes runs them (approvals, delegation, transcripts) and the next request delivers the results by request ID.
- **Parallel batches**: join by tool-call ID; permission and external request IDs differ. The assistant message's `toolRequests` describes the proposed batch, not the executable set: a denied sibling produces no external request, so don't wait for every declared ID.
- **Cascade repair** can re-issue the same slots with **new** IDs. Never dedupe by name and arguments. See [repeated actions and missing read results](KNOWN-LIMITATIONS.md#fusion-cascade-repeated-actions-and-missing-read-results) for why a repair read cannot safely use a cached solver result.

### Compression during a pause

Hermes can compress history between a hand-back and the next request (for
example post-tool compression in a long cron run). The registry then sees the
results it is waiting for after a rewritten prefix. `registry.compacted_handback`
accepts this only when the request ends with exactly the pending results, the
assistant message before them carries the same tool calls as the paused one,
and the credential is the same sign-in (same pool row and `grant_id`; a
refreshed token counts, a re-sign-in doesn't). The paused SDK session is aborted and a new
one is opened from the full compressed history (results imported as completed
`tool.execution_complete` events), then advanced with an empty send. Nothing is
handed back to the stale pause, so no tool runs twice. Hermes has no
compression hook or flag for providers in v0.23.2, so shape detection is the
only option. Anything else fails closed.

### Token refresh during a pause

A tool can run past the point where the bound token drops to the 65-minute
minimum TTL, so the hand-back request resolves a refreshed token for the same
pool row. The paused SDK session holds
the old token, and a refresh always starts a fresh session (see [session
binding](#authentication)). `registry.exact_handback` accepts the hand-back
when the credential is the same sign-in (same pool row and the same grant:
client ID and `grant_id`; never a changed explicit token), the history prefix
is unchanged, and the request ends with exactly the pending results. It is
handled like compression: the pause is aborted and the batch is imported as
history into a session on the new token. The same check accepts a hand-back
whose model or other request settings changed (system prompt, tools, effort,
parallel). That is how Hermes's fallback model re-sends a round after a
[hand-back timeout](#progress-and-timeouts): the runtime continues imported
history on any model, so the batch is rebuilt under the new settings. A pause whose
sign-in actually changed fails closed with "the Copilot sign-in changed during
a tool pause", and nothing is dispatched: another account, an explicit token,
or a same-user re-sign-in. A re-sign-in keeps the row ID but writes a new
`grant_id`, so it is a new sign-in even when a fresh binding resolves it for
the same account (by its own key, or an ambient key adopting the native row).
The same rule holds for a pause in a session that was
itself rebuilt from an earlier hand-back: that session's configuration holds
the credential it was rebuilt on, so its next hand-back needs that grant.

### Waiting pauses

A Hermes tool can run for a long time (a `delegate_task` subagent, a long
terminal job), and the runtime never expires a pending external-tool call: it
waits as long as needed for the result. The registry does the same. A session
paused on Hermes's tool results (`Live.pending`) is never expired by the idle
TTL and never evicted for room. It stays until Hermes hands the results back,
cancels the turn (an interrupt seen by the watchdog or the next request), a
request supersedes it (a genuine new user turn, or results that don't match),
or the plugin closes. The 30-minute TTL and the 64-session limit apply only to idle
sessions (`registry._collectable`: not running and not paused). When all 64
slots hold running turns or waiting pauses, a request that needs a *new*
session fails with the retryable `copilot_session_limit` (503; Hermes backs off
and retries) before anything is sent. Requests for existing sessions are still
admitted. Delivering results to the live pause keeps Fusion's mid-turn state
and avoids re-routing and re-billing the round, so it is always preferred to a
rebuild.

Model-provider plugins get no session-end hook in Hermes v0.23.2, so a pause
whose Hermes session ends without a hand-back stays open until the same Hermes
session sends again or the plugin closes. If the runtime dies meanwhile, the
pause is carried to the next runtime as a suspended session
([resume after a runtime loss](#resume-after-a-runtime-loss)).

`send()` on a session with a pending tool call queues another request in the
runtime, so a paused session is only ever sent its exact results. The
live-session guards stay:

- a request for a session that is running or still being admitted is refused
  ("another request owns this Hermes session");
- a request is admitted only after its session's previous handle was dropped
  (aborted and settled, bounded by `_CLEANUP_WAIT`);
- a mismatched request never opens a second turn beside a live or paused
  handle: the old handle is aborted and settled first;
- an identical retry of the request that opened a waiting pause (the same
  history up to that turn's user message, nothing after it) is not a new user
  turn. While the pause is live or suspended and wasn't cancelled, the retry
  fails with the terminal `copilot_tool_pause_waiting` (400) before anything is
  created or sent, whatever its model, settings, token or sign-in. The pause
  stays recoverable for the exact hand-back. The turn keeps that identity
  through same-turn rebuilds (compression, a token refresh, a split bundled
  call, a fallback model, a resume that fell back to a rebuild, an empty-stop
  retry): each continuation carries the requests that opened the turn
  (`Live.origins`), so the original request is still refused while any pause
  of the turn waits. If a turn exceeds the eight-opening limit, a prompt
  cannot be distinguished from a retry of a forgotten opening. Requests
  ending in a user message then get `copilot_tool_pause_waiting`, including
  genuine new prompts, until the pause is answered, cancelled or lost.
  The exact tool hand-back still works; no fence survives the pause;
- cleanup of a dropped handle (abort, disconnect and delete, each bounded)
  runs in its own task (`Registry.discard`). Cancelling the request that
  started it (a superseded or interrupted request, a collector) doesn't cut it
  short: it runs to completion, the session's next request waits for it, and
  the session stays held (`Registry.held`) until it ends;
- compaction, token-refresh and split continuations, the empty-stop retry and
  the native-grant gate are decided against the live pause before it is
  discarded.

### Lost live state

Live state is lost when a pause is cancelled, refused or superseded, a turn
fails or times out (its session is aborted and discarded), an idle session is
collected, Hermes restarts, or the runtime dies and the pause can't be
[resumed](#resume-after-a-runtime-loss). After that, a request is handled
like any stateless provider's: `reconcile` rebuilds a fresh session from the
request's own history. There is no lasting retry fence: re-sending a request
whose live state is gone runs it as a new request, as a retry would on any
other provider. The plugin still never dispatches, replays or deduplicates a
tool itself.

A rebuild over a request that ends in tool results imports the executed
results as completed `tool.execution_complete` history and continues with an
empty send (`send_messages([])`), so no tool runs again. `open_session`
validates each imported batch (every call answered once, no unknown result).
Rebuilding is a supported recovery path, but it loses Fusion's mid-turn state
and may re-route and re-bill the round, so it is used only when the live pause
can't take the results. `registry.recovery` decides a request that ends in tool
results and isn't an exact live hand-back:

- **A live pause.** Rebuild when the request carries exactly its batch's
  results under the same sign-in: after the unchanged history (with a refreshed
  token, or changed request settings such as Hermes's fallback model), after a
  [compressed prefix](#compression-during-a-pause), or as
  [Hermes's split of a bundled call](#bundled-tool_call-split-by-hermes).
  Refuse with "the Copilot sign-in changed during a tool pause" or "the Copilot
  sign-in has no recorded grant" when the sign-in can't carry the round, and
  with "results or retry do not match a live SDK pause" when the results don't
  match the recorded pause (partial, extra, unknown or reordered results, or a
  changed call). A refusal sends nothing and discards the pause, so a later
  request is handled statelessly (unless the pause is kept because its
  session's deletion isn't confirmed: then the request gets
  `copilot_session_held`, see [cleanup](#resume-after-a-runtime-loss)).
- **A settled Fusion empty stop.** Hermes's nudged retry of a round accepted
  before a staged or routing no-answer ending rebuilds under the same sign-in,
  on any model or tier
  ([details](#fusion-turns-without-a-final-text-answer)). The decision uses
  the round's ledger (`Registry._ledgers`: the sign-in fingerprint, the
  accepted round and the turn's origins), which outlives the session state: a
  collected idle state or a refusal doesn't discard it, so a repeated nudge is
  judged, and refused, the same way. It ends with the session's next request
  that isn't that nudge, or when the plugin closes. Ledgers are bounded:
  collection drops one older than the idle session TTL (30 minutes by
  default) and keeps at most 256, oldest dropped first, and recording a
  ledger bounds the count again at once (a ledger a request owns, such as
  the one just recorded, is never dropped); session-limit
  pressure alone never drops one. A request arriving after its ledger's TTL
  reads it as absent though no collection has run since: admission drops
  it as collection would, before anything reads it. The TTL is judged
  against the time the request was admitted, before it waits for an
  evicted handle's cleanup: a ledger live then stays for its decision.
  A ledger ages from the turn's last request:
  a nudge that ends empty again refreshes it, as it does the session, and
  hands it the origins that nudge carried (a nudge over compressed history
  adds that history's opening), keeping the round first accepted. A turn
  keeps its latest 8 origins, one per rewrite of its opening (a repeat adds
  none): Hermes v0.23.2 caps the empty-response retries of one streak but
  neither a turn's rewrites nor its iterations. A turn that dropped older
  origins refuses, never reads as a new turn, a batch its kept origins don't
  place in it. A
  dropped ledger takes its decision with it: the live session's settled round
  is retired too, so a retry after its ledger expired or was evicted is
  handled with no live tool round, never judged against the live copy. A
  batch that doesn't match the round is refused as lost state only within
  the same turn: the request keeps the history that opened the turn as its
  prefix with no user message after it, or, when compression rewrote that
  history, its last user message is the one that opened the turn
  (compression keeps it). Both comparisons read a user or tool row through
  dropped images (removed, or replaced by Hermes's eviction, compression or
  image-rejection stand-in wherever the image part sat: before, between or
  after the row's text), as Hermes resends a turn without images after a
  model rejects them; only those stand-ins (at most one per image) may
  differ, and the row's text must otherwise be unchanged. A non-data image
  is the `[Image URL: …]` line canonical() wrote for it, so that line may go
  or become a stand-in too. A user row compares as canonical() trims it,
  after the stand-ins go: a stand-in that now comes first leaves the
  indentation the original row's first line had trimmed off. The round itself still compares its images,
  so such a retry is refused as lost state, never handled as a new turn
  that skips the sign-in check. Reading a row through stand-ins is
  bounded: the row's text lines (blanks, stand-ins and `[Image URL: …]`
  lines aside) must equal the known row's before any search (each row's
  text is split and projected once per decision, so comparing one prompt
  with many openings costs history plus prompt, not their product), and the
  search, which can pair a run of stand-ins with a run of URL lines every
  way, shares one budget per decision across every row, origin and check
  it reads: 65,536 states, plus 4 per line of each row searched (a hundred
  adjacent URL images take about 20,000 at most, so the floor holds three
  such near misses or one of 180; text takes about one per line, which the
  per-line share covers however many rows and origins are read, and a
  matching copy of that hundred-image row about 200). The budget
  is made per decision, never shared between requests. A decision stopped
  there decides nothing: the request is refused under
  the ledger (a changed sign-in first, else as lost state), never handled
  as a new turn. The sign-in check doesn't depend on how the
  turn reads, either: a request ending with the round, or with a copy of it
  whose images Hermes dropped or replaced by those stand-ins (the final
  result may carry the nudge), is checked against the ledger's sign-in
  first. A changed sign-in, or one with no recorded grant, refuses it even
  when it reads as a new turn; a pass leaves the reading as it is (only a
  new turn ends the ledger). One turn-boundary rule decides, checked
  before the round is matched: a user row after the turn's opening (kept
  as a prefix) or, with no opening kept, after the last copy of the
  accepted round's declaration begins a new turn (Hermes adds a user row
  only to open a turn; a steer rides on a tool result; compression may
  keep an earlier turn's identical declaration, followed by the user row
  that opened this one), even when the request ends with a copy of the round (a later
  turn can reuse its IDs, arguments and results). Compression's standalone
  summary is not a user row here: Hermes v0.23.2 may insert it as one,
  marked by its summary prefix and end marker (a summary merged into a real
  row leaves that row's text, so it still counts). When Hermes restates
  the active request, its `[STILL IN PROGRESS — …]` header starts a new
  user row or follows the end marker on a user-role summary. If that is
  the latest user message (ignoring standalone summaries), treat it as a
  continuation, not a new turn: the ledger still checks the round and
  sign-in. A real user message after it is judged normally.
  When the last copy of
  the declaration isn't the request's final one and the last user row after
  it is the settled turn's opening (compression may keep other turns
  between them), the request can't be told from that
  turn with its declaration edited: it reads as the same turn, and its
  batch is refused as lost state. The cost: a compressed new turn that
  repeats the prompt verbatim after an identical earlier declaration is
  refused rather than handled statelessly. An opening of images only is
  compared as it is, which compression keeps (its images possibly replaced
  by stand-ins), and, because Hermes's image-rejection retry deletes a user
  row left with no parts, also by the user row before it (fail closed: a
  new turn opened by images only, deleted the same way, reads as this one).
  With no opening kept, a
  request ending with the round is its retry (an identical earlier round
  can't be told from it; the sign-in check decides). A batch from another turn (a new
  user turn, even one repeating the prompt, or a Hermes fork sharing the
  session ID such as a background review or `/btw`) finds the ledger stale:
  it is dropped and the request is handled with no live tool round, below.
- **No live tool round.** Rebuild from the request's history. This includes
  a retry after any other [empty ending after a tool
  round](#an-empty-ending-after-a-tool-round) (a fixed model, Fusion Single),
  which keeps no ledger.

With all openings retained, a genuine new user turn supersedes a pause: the
paused session is aborted and the prompt runs as a new turn. An identical retry of the request that opened a
still-live or suspended pause is refused instead
([waiting pauses](#waiting-pauses)). Once the pause is cancelled, refused or
lost, the same prompt is a new request again: no fence outlives the pause.

### Resume after a runtime loss

**Current.** If the runtime under a waiting pause goes away (its process died
or its stdio connection closed) while the Hermes process stays up, the next
runtime resumes the pause and hands the results to the original pending calls.
That is the only case that resumes: after a gateway (Hermes) restart the turn
is [rebuilt](#lost-live-state) (rung 3), see below. Rebuilding is the
fallback. The rungs, in order:

1. **Live.** The handle is still attached: deliver the results with
   `handle_pending_tool_call`.
2. **Resume.** The pause is *suspended* (`Live.suspended`): its session ID and
   recorded ledger are kept, but no runtime holds it. Resume applies only to an
   exact hand-back (`reconcile` returns `TOOL_RESULTS`: same sign-in, model,
   tools and settings, and the recorded batch answered in full). The steps:
   1. The native-grant gate runs first: a sign-in that can't carry a tool round
      refuses, as it would for a rebuild.
   2. `sessions.checkInUse` confirms no other process holds the session. If
      it positively reports a live owner, the request fails with the retryable
      `copilot_session_held` (503) and the session is left alone: it isn't
      resumed, aborted, disconnected, deleted or rebuilt beside. The pause
      stays suspended until the holder lets go. The same check runs before a
      suspended pause is superseded or rebuilt. A hold reported at any point
      counts, including one first reported by a deletion guard after an
      earlier check saw none (that of a resume that failed or was cancelled
      before it attached, or the registry's own): the pause, its recorded
      batch and its original request are kept exactly as they are, and
      nothing is imported or sent beside it. Only a deletion the runtime
      confirms ends the pause: a delete it refuses or doesn't answer, or a
      cancellation during a check or before the delete is confirmed, keeps
      the pause the same way (`resume_session` reports which outcome it
      reached). A cancelled attempt still ends as a cancellation; the next
      hand-back gets `copilot_session_held`.
   3. `resume_session(sid, continue_pending_work=True,
      allow_transcript_recovery=False, …)` reattaches it with exactly the
      configuration it was created with (`SDKAdapter._session_config`).
      Hermes's tools stay handler-less, so the runtime never runs them.
   4. `session.tools.listPendingRequests` must list exactly the recorded calls:
      the same `requestId`, `toolCallId`, name and arguments, root agent only,
      nothing missing or extra.
   5. Only then are the results delivered. Each must return `success: true`.

   If the turn is cancelled after the new runtime attached the session (for
   example while `listPendingRequests` is still answering), the current
   attempt settles the attachment: it is aborted, disconnected and deleted
   with bounded cleanup, and no result is delivered. Only a confirmed delete
   ends the pause; otherwise it is kept, abandoned (see Cleanup below), and
   the cancelled request still ends as a cancellation. If the runtime itself
   dies at that point, nothing is destroyed: the local handle is dropped and
   the pause stays suspended for the next runtime.
3. **Rebuild.** Anything else falls back to [the rebuild](#lost-live-state),
   with the executed results as history and an empty send. That covers a resume
   error, a damaged transcript the runtime
   would repair (`transcript_recovery`), a mismatched pending list, a delivery
   answered `success: false`, and a staged Fusion phase in progress (its
   uncommitted output lived in the old process). The resumed session is aborted
   and deleted first, and the rebuild runs in a new session, so no session
   gets a result twice. If that delete isn't confirmed, nothing is rebuilt:
   the request gets `copilot_session_held` (see Cleanup below).

A suspended pause whose hand-back changed settings (Hermes's fallback model, a
compressed prefix, a split bundled call) takes the gated rebuild in
[`registry.recovery`](#lost-live-state) without resuming. No rung runs a tool:
results only ever go to an SDK request that is still waiting for them.

The pieces that make this work:

- **One home per process.** `RuntimeManager` keeps its run directory across
  runtime generations. When a dead runtime is replaced, the new generation's
  registry adopts the old one (`Registry.adopt`). Each waiting pause that
  wasn't running, cancelled or discarded becomes suspended. A recorded pause
  that was (a hand-back still running on the dead runtime, a cancelled pause,
  or one whose deletion wasn't confirmed) is kept too, as abandoned: never
  resumed, only deleted once the new runtime confirms it (Cleanup below).
  The new runtime deletes every other session the old one held from the home:
  idle sessions, a turn that was running, and a superseded tier's handle.
- **A durable pause.** When a turn pauses for Hermes's tools, the plugin calls
  `sessions.save` with `force=True`. The runtime buffers its event log, and a
  kill could lose the tail a resume needs. A failed flush is logged; it only
  weakens the resume rung, since the fallback still rebuilds.
- **Suspend, don't destroy.** Abort and delete are for real cancellation,
  supersession, refusal and completion. A path that loses a handle but intends
  to recover never aborts or deletes it. If the runtime dies while taking the
  results, the pause stays suspended and the request fails with a retryable
  `503`. Whatever the runtime had already accepted, its persisted pause decides
  at reconcile. A non-graceful retire kills the runtime without touching its
  sessions.
- **Cleanup: only a confirmed delete drops a pause.** Every way of abandoning
  a recorded pause (a new turn superseding it, a refusal, a catalog denial or
  context overflow, a cancellation, a reattached session whose pending list
  doesn't match, a resumed session refusing a result, collection) goes
  through one rule (`Registry._drop_pause`; `_forget` is the only code that
  clears a pause's handle and batch, and a test enforces it). The pause's
  Hermes key, SDK session ID and full batch are kept, protected from
  collection and pruning, until the runtime confirms the session's deletion.
  A suspended pause is checked with `sessions.checkInUse` and then deleted;
  an attached one is aborted, disconnected and deleted (`drop_session(...,
  confirm=True)`). A hold elsewhere, a failed or unanswered check, a refused
  or timed-out delete, no runtime at all, or a cleanup cut short is not a
  confirmation: nothing is rebuilt, sent or delivered beside the session.
  The pause stays its Hermes session's registry entry until then. The cleanup
  runs in its own task, which alone decides the state while it runs, even
  after the request that started it is cancelled (the cancellation still
  propagates): a Fusion tier candidate's previous confirmed session is put
  back only by that task, once the candidate's deletion is confirmed; if it
  isn't, the candidate keeps it. A test checks every site that replaces or
  removes a registry entry.
  An attached pause that got this far is marked abandoned (its handle may
  already be aborted or disconnected), so it is never handed back or resumed,
  only deleted; a suspended one nothing was sent to stays resumable by its
  exact hand-back. Until the delete is confirmed, the session's requests fail
  with the retryable `copilot_session_held` (503; its message says no
  replacement was started, to retry, and that `/new` starts a fresh
  conversation; it promises nothing about the old turn, which may already have
  been refused or aborted), including one that hit a catalog denial or
  context overflow. An already-cancelled request stays cancelled, and the
  hold stays for the next one. The delete is retried by the session's next
  request, by the interrupt watcher (every 30 seconds while abandoned or
  cancelled) and, after a runtime loss, by the next runtime generation once it
  starts; once confirmed, the session carries on as if the pause had ended.
  Only a plugin shutdown drops such a pause locally, leaving its session in
  place and out of pruning. The next runtime deletes
  sessions a dead runtime left with nothing to resume them. After every
  adoption, and hourly, `sessions.pruneOld` deletes sessions untouched for a
  day. It does a dry run first that excludes named sessions and every session
  the registry or runtime holds (waiting pauses above all). If the dry run
  lists a protected session anyway, nothing is pruned.

**After a gateway restart, a waiting turn is rebuilt, not resumed.** The pause
record lives in the Hermes process, and the old process's run directory is
swept at the next start, so a restarted gateway has nothing to resume. Hermes's
retry or next hand-back takes rung 3: the recorded results are imported as
history and continued with an empty send, so no tool runs again, but Fusion's
mid-turn state is lost and the round may be re-routed and billed again.
Resuming after a restart (a persisted pause record, a runtime home kept across
processes, a cross-process lock) isn't implemented.

Two Hermes processes driving the same Hermes session at once aren't
coordinated: each process's registry admits one request per session, but
nothing spans processes, as for any other Hermes provider. The in-use check
above only keeps a process from resuming, deleting or rebuilding beside a
pause another runtime process positively holds.

### What is stored on disk

The runtime keeps each session's event log as plaintext JSON lines under
`~/.hermes/copilot-sdk/run-<id>/session-state/<session-id>/`, or under the
active profile's Hermes home. The log holds:

- the system prompt, user messages and assistant output;
- tool calls with their arguments;
- tool results as Hermes returned them.

Images are stored as binary files beside it. The run directory also holds the
runtime's own config, a device ID and a cached account profile. It is created
`0700`, readable only by the Hermes user, and nothing is encrypted.

How long it stays:

- A session is deleted when it is superseded, cancelled, refused or collected
  (idle for 30 minutes). A graceful plugin shutdown removes the whole run
  directory.
- A suspended pause stays until its hand-back resumes or abandons it.
- Anything left over, such as a failed delete, is pruned after a day while the
  process runs.
- If Hermes itself crashes, the run directory stays until the next Hermes start
  sweeps it.

Deletion removes files; it is not a secure erase.

### Upgrades restart the gateway

**Current.** Installing a new version of the plugin takes effect when the
gateway (and dashboard) restarts. Hermes's plugin hot reload loads a new copy
of the plugin beside the old one: clients built before the reload keep using
the old copy and its runtime, and clients built after it use the new copy.
Copies never hand a session to each other, and one Hermes session never runs
in two runtimes:

- Each copy sees the others through their runtime managers' loop threads
  (`copies.py`), which every version of the plugin has, and reads what they
  hold (`RuntimeManager.held_keys`): a request admitted or running, a pause
  waiting (live or suspended), cleanup still settling, a settled Fusion
  empty-stop ledger. A copy from before this check is seen through its
  registry's running and paused sessions.
- A request for a Hermes session another copy holds fails with the retryable
  `copilot_session_held` (503) on admission, before anything is created, sent,
  resumed, aborted or deleted. That covers every path: a hand-back, a retry, a
  new turn, a nudged empty-stop retry. The other copy's state is left exactly
  as it is. Admission takes a process-wide lock (kept in a `sys.modules` entry
  that a reload doesn't replace), so two copies can't both admit one session.
- A copy whose runtime hasn't started refuses to start it while an older or
  different copy holds sessions of the same Hermes home (`copies.BUILD` is the
  plugin version plus a digest of its modules). The check is at runtime start,
  so it covers every caller: chat, the model catalog and context-length
  lookups, the quota read and auth checks. `RuntimeManager.submit` refuses
  early, before anything (even the loop) starts, using the submitter's Hermes
  home; the same home is checked again at the actual first start, under the
  startup lock with no await before the runtime home exists, so a request
  queued while the older copy was idle is still refused if it has since taken
  a session. Once that home exists the copy has started and is not gated
  again. Nothing is started; chat requests fail with the retryable
  `copilot_restart_required` (503), metadata callers fall back to their
  answers without the runtime (no live model list or context length, an
  unavailable quota), and a warning is logged: restart the gateway to finish
  upgrading.

After the restart the old process and its runtime are gone. A turn that was
waiting on Hermes's tools continues: its hand-back is
[rebuilt](#lost-live-state) from Hermes's history with the executed results
and an empty send, so no tool runs again, and Fusion's mid-turn state is lost.
It is not resumed: the in-memory pause ledger doesn't survive a Hermes
restart; [resume](#resume-after-a-runtime-loss) covers only a runtime loss
within one Hermes process.

Each process and each loaded copy has its own run directory under a lease lock,
so two runtimes never share a session store. `sessions.checkInUse` also guards
the resume. A suspended pause that another runtime process positively holds is
never resumed, abandoned or rebuilt beside, on any path: an exact hand-back
(including a staged Fusion phase, or a native sign-in without a recorded
grant), a fallback model, or a new turn, whether the hold is reported by the
first check or only by the deletion guard. The request fails with
`copilot_session_held`, and the pause stays suspended with its batch.

### Bundled tool_call split by Hermes

A model can put several entries in one `tool_call` bridge call
(`{"calls": [A, B]}`). Hermes v0.23.2 splits that call before it persists the
assistant turn (`agent/tool_call_batches.py`, `expand_local_tool_batches`):
the first piece keeps the call's ID with `{"calls": [A]}`, and each further
entry gets a new `call_<12 hex>` ID. The paused SDK turn still has one pending
request for the bundled call, so the hand-back can't be delivered to it.
`registry.split_bridge_handback` accepts it when:

- the credential is the same sign-in (row and `grant_id`); the model and the
  other request settings may change, and apply to the rebuilt session;
- the assistant message has the paused content, and its tool calls are exactly
  Hermes's split of the paused ones: unsplit calls unchanged and in place,
  every split piece in entry order with the entry normalized as Hermes does,
  and the first piece on the paused call's ID;
- the new IDs are distinct and not used anywhere earlier in the transcript;
- the request ends with exactly one result per declared call.

The history before the assistant message may also have been compressed, and
the token may have been refreshed, in the same hand-back. It is handled like
compression: the pause is aborted, the split calls and their results are
imported as history into a fresh session, and the session continues with an
empty send. The pieces are never delivered to the paused request (the SDK
transcript would then disagree with Hermes's) and nothing is dispatched again.
Anything else fails closed; when the pause held a bundled call, the error says
"after Hermes split a bundled tool_call". Other rewrites of the newest
assistant turn in the same Hermes round (dropping a duplicate call, capping
`delegate_task` calls) leave a pending call without a result and still fail
closed.

Session-less calls (auxiliary tasks such as compression summaries, which
Hermes sends with typed user/assistant/tool turns) take the ephemeral
`SDKAdapter.turn` path: the transcript is imported as history and no tools are
exposed, so no new tool round can start. A session-less request that offers
tools fails with `copilot_tool_state_lost` (400), and one that does not end with
a user message fails with `unsupported_request` (400).

### An empty ending after a tool round

**Current.** A model may end a tool round with no text: a reaction, a memory
write or a message sent by a tool can be the whole reply. When a turn settles
idle after a completed tool hand-back (or in a continuation over imported tool
results) with no text and no new tool request, on a fixed model, Fusion Single
or any Fusion route other than the staged or routing no-answer ending below,
the plugin returns an empty stop: `content=""`, no tool calls, finish
reason `stop`, logged at INFO. It isn't an error, and Hermes's own
empty-response handling decides what follows (v0.23.2 nudges once by appending
a reminder to the last tool result, then applies its empty-response retries
and fallback).

The plugin keeps no record of such a round: no ledger, no settled state for a
retry to be judged against. Hermes's nudged retry, a later retry, or a later
batch is a request with [no live tool round](#lost-live-state), handled like
any stateless provider's under its own credential: the request's tool batch
is imported as completed history and the turn continues in a fresh session
with an empty send. Nothing is handed back again and no tool runs again.

Fusion's staged and routing no-answer endings return the same empty stop and
keep their own ledger for Hermes's nudged retry
([Fusion turns without a final text answer](#fusion-turns-without-a-final-text-answer)).

These stay errors:

- a live batch the SDK never resolved before going idle:
  `copilot_tool_state_lost` (400, terminal);
- a tool call the round declared but the SDK never resolved: no
  `external_tool.requested` for it, no hand-back earlier in the turn, and no
  runtime completion or denial (`Turn.unresolved`). An empty stop would drop
  the call silently, so it is `copilot_tool_state_lost` (400, terminal). This
  covers Fusion's staged and routing no-answer endings too. A declaration
  repeats a handed-back call only with the same ID, name and arguments.
  Calls the runtime completed or denied itself stay settled for the rest of
  the turn: a later round that repeats one of them (same ID, name and
  arguments), as a replay of a mixed batch does, is not an unresolved call;
- a tool-call ID declared as more than one call in the turn: two distinct
  `(name, canonical arguments)` pairs for one ID, in one message or across
  messages and rounds, before or after a hand-back, runtime completion or
  denial. The plugin doesn't track which identity each piece of state
  belongs to; the turn fails closed with `copilot_tool_state_lost` (400,
  terminal) instead of returning an empty stop that could drop one of them,
  and a conflicted ID never becomes settled. Exact replays (same ID, name
  and canonical arguments) stay accepted;
- a root `session.error`, mapped like any runtime error
  ([failure handling](#failure-handling));
- an empty first round with no tool round (a prompt turn that settles with no
  text and no tools): `empty_response` (503), left to Hermes's recovery.

### Replay guard

Staged Fusion commits replay tool-call-bearing messages (same message and tool-call IDs, root scope, shared commit ID) **without** new external requests. Only live external requests dispatch tools; committed replay never does. A partial, extra, orphaned or rebound tool result stops the turn instead of replaying it. Cancellation aborts and discards the session (see the [cancellation contract](#cancellation-contract)); while paused, the provider watches Hermes's per-thread interrupt, and next-request reconciliation rejects abandoned work. This is not exactly-once across a process crash: if a tool may have run, the turn is not auto-replayed.

## Image input

Each item is marked **Current** or **Planned**, as in [Context and turn lifecycle](#context-and-turn-lifecycle).

- **Current. Admission.** `reconcile.canonical` accepts `image_url` and `input_image` parts in **user** and **tool** messages only. A `data:` URL is base64-decoded and its type is taken from the magic bytes (PNG, JPEG, GIF, WebP), falling back to an `image/*` header. The canonical row keeps the joined text plus `images`: a tuple of `(sha256 digest, MIME type, size)`. The bytes live in a request-scoped media table that is dropped when the request ends. Registry state, `known` and reconciliation compare digests, so a resend of the same image (even with different base64 wrapping) appends instead of rebuilding, and the plugin never holds image bytes between requests. Text-only rows omit the `images` field.
- **Current. Non-`data:` URLs** (`https://…`, `file://…`) are never fetched. They reach the model as the text `[Image URL: <url>]`. Hermes normally inlines local images before the provider sees them.
- **Current. Current turn.** The new user message's images are sent as inline `blob` attachments (`data`, `mimeType`, `displayName`) on the `session.sendMessages` item, for stateful sessions and session-less auxiliary calls (for example `vision_analyze` routed to the main provider). A text-only send has no `attachments` key, so the wire shape is unchanged.
- **Current. No per-message image cap.** The current turn sends every image Hermes supplies; it isn't capped at the catalog's `max_prompt_images`. In live checks the runtime accepted two images in one message, and a history image plus a current one, on `max_prompt_images: 1` models (`gpt-5.6-sol`, `claude-opus-5.5`): no error, no dropped image, and the model read both. A cap would drop images the model can use. If a model does reject the count, the 400 goes to Hermes's normal error handling.
- **Current. History.** On rebuild, user messages carry their images as `user.message` blob attachments in `session.history.importConversation`, which is the only history event the SDK accepts attachments on. Only the newest 3 images are imported (a fixed cap matching Hermes's `vision.replay_recent_images` default), not the catalog's `max_prompt_images`, which the runtime doesn't enforce (see above) and which is 1 on many models. Older images in a message are replaced by an `[Earlier image omitted]` (or `[N earlier images omitted]`) note. Compression that strips an image changes the row, so the session rebuilds without that blob.
- **Current. Advertising.** `model_capabilities.get(model)` returns `{"supports_vision": bool}` from the catalog's `capabilities.supports.vision`, once this process has loaded the catalog. The lookup never loads the catalog (it's on Hermes's hot path) and keeps the last value after the 60-second access cache expires. Unknown models and every fixed model before the first catalog load return no vision field, so Hermes takes its text path (vision preprocessing via the auxiliary model).
- **Current. Fusion vision.** The catalog has no vision flag for Fusion rows, so the profile advertises `supports_vision: True` statically for the tiers verified live: `fusion` (the account's default tier), `fusion-standard`, `fusion-high` and `fusion-max` (and the legacy `fusion/<tier>` spelling). It doesn't need a catalog load, so a cold process sends a Fusion image natively. In the live check each tier read an attached image correctly; the runtime routed it `auto` or `single` to a vision model (`gpt-6-luna`, `gpt-6-astra`). Other tiers and the legacy `auto` ID return no vision field (text path). History import uses the same fixed 3-image cap as other models. Not verified: a multi-phase route (draft, judge, repair) with an image, so whether every phase model sees it is unknown. If a route rejects the image, the 400 goes to Hermes's image recovery (strip, retry without images, remember the model).
- **Current. Tool-result images.** The profile sets `supports_vision_tool_messages=True`, and `supports_vision` stays unset at the provider level. So Hermes's per-model gate decides: only models advertised as vision-capable (see Advertising and Fusion vision) get image parts in tool messages (computer-use and browser screenshots, `vision_analyze`, MCP images); others keep Hermes's text summary. `canonical` admits image parts in **tool** rows exactly as in user rows: digests in the row, bytes in the media table. The tool text stays untrimmed.
  - *Live hand-back.* Each image goes into the external tool result as a `binaryResultsForLlm` item (`type: image`, `data`, `mimeType`, `description`), next to `textResultForLlm`. Live-verified on `gpt-5.6-luna` and `claude-sonnet-5` (the model read the tool image). Not verified on Fusion. A text-only result has no `binaryResultsForLlm` key, so the wire shape is unchanged. The hand-back never re-dispatches or dedupes a tool.
  - *Rebuild.* `importConversation` accepts attachments only on `user.message`, so a rebuilt session can't carry tool-result images. Each one becomes a note on its tool result (`[Image from this tool result not shown: image/png, N bytes]`, or `[N images from this tool result not shown]`). The plugin doesn't move them into a synthetic user message, because Hermes's transcript is canonical and has no such message. This covers every rebuild: restart, model or tier switch, compression, and continuation rebuilds after compression or token refresh during a tool pause, whose current batch is imported (the empty send can't carry attachments).
  - *Send-path eviction.* Hermes retires older tool-result images from each outbound copy (`evict_stale_outbound_tool_images`), replacing each image part with `[screenshot removed to save context]`; its stored transcript keeps them. The live session already holds those images, so `reconcile` treats a known image-bearing tool row that comes back with the same `tool_call_id`, no images, and its text followed by exactly one `[screenshot removed to save context]` line per image as unchanged. Without this, every eviction would rebuild and blind the newest screenshot. Any other difference is still a history change, including any other replacement text (e.g. an image-only result rewritten to `{"error": …}`), so the new result reaches the session. A `_multimodal` envelope that Hermes collapses to `[screenshot removed] <summary>` doesn't match and rebuilds.
- **Current. Errors.** All are 400s that the plugin's classifier leaves to Hermes (`classify` returns `None`), so its image recovery applies:
  - A model the catalog marks as non-vision fails before any SDK call with `copilot_image_unsupported` (`<model> does not support image input`). Hermes strips the images, retries without them and remembers the model.
  - An undecodable image fails with `copilot_image_corrupt` (`failed to decode image: …`), so Hermes strips images for that attempt only (rather than a terminal invalid request that would repeat forever).
  - An image over 20 MiB, or more than 64 MiB of distinct images in one request, fails with `image_too_large` (`Image too large for Copilot SDK: …`), which Hermes shrinks and retries.
- **Current. Logging.** Normal attachment handling logs neither decoded image bytes nor their base64 representation.
- **Planned.** An optional on-disk capability snapshot would let a cold process send its first image natively.

## Context and turn lifecycle

This section is the contract for context ownership, session options, cancellation, progress and Fusion turns that end without text. Each item is marked **Current** (implemented) or **Planned** (not yet implemented). SDK references point at [github/copilot-sdk@d225d979](https://github.com/github/copilot-sdk/tree/d225d979c6b21c01bc9a2a34339f72d983caaab3).

### Context ownership

- **Current.** Hermes's transcript is canonical. The SDK session is a working projection of it: created fresh, seeded with `session.history.importConversation`, then advanced by appends and tool-result delivery. After Hermes compresses history, the projection is rebuilt from the compressed transcript (see [Compression during a pause](#compression-during-a-pause)); it is never edited in place.
- **Current.** Hermes compression is the only compactor the plugin drives. The plugin never calls `history.compact`, `history.truncate` or `history.clear_context`.
- **Current (runtime behaviour, outside the plugin's control).** The runtime can still reduce or reshape what any single model call sees: route-time compaction when a Fusion route lands on a model with a smaller window, in-phase automatic compaction, recovery compaction and [truncation](https://github.com/github/copilot-sdk/blob/d225d979c6b21c01bc9a2a34339f72d983caaab3/python/copilot/_generated/session_events.py#L13709-L13755) after provider context errors, [context clearing](https://github.com/github/copilot-sdk/blob/d225d979c6b21c01bc9a2a34339f72d983caaab3/docs/features/context-management.md), staged compaction inside a Fusion phase, and request transformations (for example clearing stale tool results, or a model-specific history projection) that emit no event at all. Turning `infinite_sessions` off doesn't prevent any of this.
- **Current.** Reconciliation (`reconcile.py`) compares Hermes history with what the plugin itself sent to the session, never with the runtime's model-facing view. Runtime-side context changes can reduce what the model sees, but they can't cause a reconcile mismatch, a replay or a duplicate tool dispatch.
- **Current.** Event silence isn't evidence that context was unchanged. A discarded Fusion draft can compact internally and still run a real tool, and its compaction never reaches committed history.
- **Current.** Hermes gets a fixed context length: the advertised window, or 200,000 tokens for models without one (Fusion on SDK 2.0.9). Metadata-only lookups with no catalog loaded (no `api_key`, so the SDK isn't started) also answer 200,000 for Fusion tier IDs instead of `None`, so Hermes doesn't fall back to its own 256,000 guess; other unknown models still return `None`. There is no safe tier-wide budget for Fusion. Tiers are routing tiers, constituents differ in window, tokenizer and output reservation, and the route can change every turn. `context_info` is advisory only: it measures the selected (or last Auto-resolved) model, not a route reservation. The plugin doesn't derive admission or limits from it.
- For exact control over the prompt each call sees, use a fixed model, not Fusion.

### Session options

- **Current.** Every SDK session the plugin creates sets `state.infinite_sessions.enabled=False` and `execution.autopilot = AutopilotOptions(continuation_enabled=False)`, using the public `copilot.AutopilotOptions` session-config type ([defaults](https://github.com/github/copilot-sdk/blob/d225d979c6b21c01bc9a2a34339f72d983caaab3/python/copilot/session.py#L1870-L1880), [placement](https://github.com/github/copilot-sdk/blob/d225d979c6b21c01bc9a2a34339f72d983caaab3/python/copilot/client.py#L2128-L2134)).
- These are hygiene, not guarantees. The first doesn't stop runtime compaction or truncation (above). The second matters only in Autopilot mode, which plugin requests never use; it doesn't disable normal tool iterations, Fusion judge or repair phases, or request-recovery retries.
- The SDK expects both to be reapplied on a cold resume. A [resume after a runtime loss](#resume-after-a-runtime-loss) passes the same session configuration as creation (`SDKAdapter._session_config`), so both are reapplied. The Fusion tier is not set again; the session keeps its persisted tier.

### Runtime context events

- **Current.** Log at info level and count per session: `session.compaction_start`, `session.compaction_summarized` and `session.compaction_complete` ([payloads](https://github.com/github/copilot-sdk/blob/d225d979c6b21c01bc9a2a34339f72d983caaab3/python/copilot/_generated/session_events.py#L11573-L11925)), `session.truncation`, `session.context_cleared`, and the Fusion attribution fields `switch_target_model` and `target_prompt_token_limit` on compaction events.
- These are for observability only (silence during a compaction is covered by the liveness pings in [Progress and timeouts](#progress-and-timeouts)). They never trigger a rebuild, resend or reconcile decision, because reconciliation doesn't depend on the runtime's view. `switch_target_model` appears only when a compaction is attributed to a target model; it isn't a general model-change signal.
- Count and log only root-scope events (ignoring events that carry an `agentId`). Do no blocking work in the synchronous event callback.

### Cancellation contract

**Current:** every cancel, turn timeout or error, discard with pending work, rebuild or resend of a possibly busy session goes through `drop_session`, and the caller awaits it before opening a replacement session or resending. It follows this sequence:

1. Stop admitting new work for the session: no new sends, and abandoned queued work must not restart.
2. Install a root `session.idle` observer **before** aborting. Track idle state from the start of each request, so aborting an already-idle session (which emits no new idle) is recognised instead of awaited.
3. Call `session.rpc.abort(AbortRequest())` and check `success` ([types](https://github.com/github/copilot-sdk/blob/d225d979c6b21c01bc9a2a34339f72d983caaab3/python/copilot/_generated/rpc.py#L217-L258)). A failed abort is logged and the session is treated as unsettled.
4. Wait, with a bound (10 seconds), for root [`session.idle`](https://github.com/github/copilot-sdk/blob/d225d979c6b21c01bc9a2a34339f72d983caaab3/python/copilot/_generated/session_events.py#L12260-L12281) (no `agentId`). `abort` only records the cancellation; `assistant.turn_end`, `session.fusion_completed` and `is_processing=False` are not settlement signals. If the bound expires, continue and log that settlement wasn't observed.
5. Settle Hermes-side tool work. Hermes owns tool execution and the plugin never runs tools, so this means closing the plugin's pending hand-back state (no late result is accepted for the old session) after Hermes's own interrupt handling has run.
6. Only then disconnect, delete, rebuild or resend. For a session paused on Hermes's tools, the rebuild or resend waits for the runtime to confirm the delete (`confirm=True`; see [cleanup](#resume-after-a-runtime-loss)): without that, the pause is kept and the request gets `copilot_session_held`.

A `send_and_wait` timeout doesn't abort the turn ([contract](https://github.com/github/copilot-sdk/blob/d225d979c6b21c01bc9a2a34339f72d983caaab3/python/copilot/session.py#L2711-L2781)). A timed-out turn goes through this sequence before anything is resent.

### Progress and timeouts

- **Current.** Every event except session bookkeeping (`user.message`, `system.message`, `assistant.turn_start`, `session.tool_baseline`, `session.usage_checkpoint`, `pending_messages.modified`, `session.info`) counts as progress once the turn's input is consumed. That includes [`assistant.fusion_phase_activity`](https://github.com/github/copilot-sdk/blob/d225d979c6b21c01bc9a2a34339f72d983caaab3/python/copilot/_generated/session_events.py#L429-L476), Fusion phase start, completion, handoff and commit events, usage events, deltas, tool events and sub-agent (`agentId`) events.
- **Current.** Silence is not a stall. A Fusion judge, a long prefill or a runtime compaction (which sends nothing until it finishes: over two minutes on a ~190K-token Fusion Max turn) can be silent for minutes, and the runtime has no guaranteed heartbeat. Each SDK turn has two limits (`limits.py`, `SDKAdapter.advance`):
  - A **liveness window** (`copilot_sdk.turn_idle_timeout_seconds`, default 150 s). After about 20 s without a progress event (`_PING_EVERY`, or a third of the window when that is smaller, at least 1 s), `advance` pings the runtime (`ping` over the SDK's JSON-RPC channel): one outstanding probe per runtime, at most one per interval, with a 10 s timeout. Any runtime event, including bookkeeping, and any ping answer resets the window. A ping answer only shows that the runtime responds, not that the model is working, so a responsive runtime keeps a silent turn waiting up to the cap. The turn fails early only when nothing at all (no event and no ping answer) has come from the runtime for the whole window, so the runtime looks hung (retryable 504 `timeout`, "no runtime event or liveness answer"), or when the runtime process or its stdio transport is gone (retryable 503 `service_unavailable`). The window keeps its key and default: several ping intervals fit inside it, so one lost ping doesn't fail a turn, and it stays below Hermes's stale-stream limits, so the plugin's own, specific error wins that race.
  - An **absolute cap** (`copilot_sdk.turn_timeout_seconds`, default 1200 s) bounds the turn however busy or quiet it is. A turn that reaches the cap without any progress fails with the terminal `copilot_no_progress`, because an identical resend would stall the same way; otherwise it fails with the retryable 504 `timeout`.
  - Progress events and ping answers call the progress callback. It feeds the outer guards and the stream keepalive (empty chunks at most every 5 s), so Hermes's stale-stream detector stays quiet while the runtime answers.
  - Invalid config values (non-numeric, boolean, non-finite or `<= 0`) log a warning and fall back to defaults. When either limit expires, the cancellation contract runs (abort, then settle) before anything else happens. The cap leaves room for a Fusion Max cascade, with judge and repair over a large context, that keeps reporting progress for many minutes.
  - Tradeoff: a model that never starts on a responsive runtime (seen with gemini-4-carbon at high effort) now fails with `copilot_no_progress` at the cap, not after 150 s.
- **Current.** Staged Fusion suppresses normal text and reasoning deltas by default, so a Fusion turn without `assistant.message_delta` events isn't stalled.
- `fusion_phase_activity` (`model_output`, `tool_started`, `tool_completed`) is throttled to at most about one event per 250 ms per phase while chunks arrive. It isn't a heartbeat: no chunks, no events.
- **Current.** `copilot_no_progress` (504, terminal; Hermes reason `timeout`, not retryable, fallback allowed) is a heuristic meaning "no progress event within the whole turn cap". Server queueing, prefill and silent reasoning look the same, so it isn't proof of a stall. It is used only when a prompt turn produced no progress at all before the cap; the same stall on a tool round is a hand-back timeout (below). A turn that made progress and then went quiet, or hit the cap, raises a timeout that names the limit.
- **Current.** The outer guards never undercut the SDK's limits. The facade's wait and the stream's per-chunk wait use the same window and are reset by the same progress events, set `OUTER_MARGIN` (60 s) beyond both SDK limits, so abort and settle finish and the SDK's specific error is what gets reported. A caller timeout shorter than the SDK's idle window (auxiliary tasks) still applies: as a total for a plain request, and per read for a stream. The window bounds a wait for the runtime, never delivery: a stream delivers chunks that are already queued, and both facade waits return a result that settled, even when the window lapsed first (a consumer pause between chunks, or the hop from the runtime's thread), so a finished response is never turned into a timeout and a retry.
- **Current.** Staged Fusion can make progress for minutes with nothing visible. While progress events arrive, the stream yields an empty-delta chunk (no text, reasoning or tool calls) at most every 5 s. This keeps Hermes's stale-stream detector, which resets on any chunk, from killing a healthy turn. `tests/test_turn_limits.py` proves this against v0.23.2's `interruptible_streaming_api_call`, with a negative control. Non-streaming calls get no keepalive.
- **Current.** A timeout on a tool round is terminal. That covers a live tool hand-back round, a continuation rebuilt in a fresh session with the executed results as history (after compaction, a token refresh, a model change, a split-call rebuild, an empty-stop retry or lost live state), and an outer timeout on a continuation request whose history ends in tool results. The error is `copilot_handback_timeout`, 504, Hermes reason `timeout`, not retryable, fallback allowed. The message says the turn timed out, that no tool is run again, that a fallback model or a new turn continues from the executed results, and to raise `copilot_sdk.turn_timeout_seconds` for long turns. It is never reported as lost state. The paused turn is aborted and settled first, and the round is never resent as is. Hermes's fallback model then re-sends the same messages under another model, and that request [rebuilds](#lost-live-state) with the executed results as history and an empty send. Other failures on a tool round (a runtime that exited, a policy error) keep their own class, and a retry rebuilds the same way. A timeout on an ordinary prompt turn after progress is the retryable 504 `timeout`.
- **Current.** The facade remembers a 5xx with its request (model, system, messages, tools, effort and the normalized `parallel_tool_calls` flag) for 120 s per Hermes session (per profile for session-less calls). Hermes v0.23.2 re-sends a stream that failed with a 5xx before any delta once, non-streaming, to "unmask" the real error, and lets a 4xx from that probe replace the original. Both facade paths run the same runtime turn, so the probe can only run the turn again. A terminal 5xx (`copilot_handback_timeout`, `copilot_no_progress`) is echoed to every identical re-issue without contacting the runtime. Without the echo, the probe of a timed-out hand-back would rebuild and run the stalled round again outside Hermes's retry budget, doubling the wait and the cost. This covers a hand-back that the facade's outer guard ends, where the registry only sees a cancellation. A retryable 5xx (the prompt-turn `timeout`, `service_unavailable`) after a stream is echoed only to the next identical non-streaming re-issue, which is the probe: the probe fails, the original error goes to Hermes's retry loop, and Hermes's own (streaming) retries run normally. A different route (a fallback model) or new messages are a new request and clear the entry. User interrupts and 4xx are not remembered.

### Fusion turns without a final text answer

A Fusion turn can end legitimately with no committed text. The SDK allows `send_and_wait` to return `None`, and [`session.fusion_completed`](https://github.com/github/copilot-sdk/blob/d225d979c6b21c01bc9a2a34339f72d983caaab3/python/copilot/_generated/session_events.py#L2674-L2705) isn't emitted on every path (several failed and cancelled paths skip it). Several phase messages don't mean several final answers.

**Current.** The plugin decides the outcome after the turn settles (root idle or terminal error), taking the first matching row:

| Turn outcome | Plugin returns |
|---|---|
| Cancelled (Hermes interrupt, abort, cancelled `fusion_completed`, root `session.idle` with `aborted`) | `copilot_aborted` (400; or request cancellation on interrupt); no 422 |
| Failed (`session.error`, `fusion_completed.outcome` other than `completed`, or a failed phase with no later commit) | the sanitized runtime error, classified from the event's own fields (`errorMessage` and `failureReason`/`reason` as well as `session.error`'s `message`/`errorType`), so a quota, rate-limit or policy refusal stays terminal (`402`/`429`/`403`) rather than a retryable `503`; no 422 |
| Ended on live external tool requests | those `tool_calls`; no text required |
| Committed-state inconsistency: one `(commitId, messageId)` with different content, or a committed root message whose `commitId`/`fusionId` contradicts `fusion_completed` (the completed commit under another Fusion ID, or the completed Fusion under another commit ID; checked before messages are filtered by commit) | `copilot_fusion_missing_commit` (422), plus one INFO line with the commit's shape as counts only (messages, how many carry tools, phase categories (`commentary`, `final_answer`, or a fixed `other` for any other value; upstream phase strings are never logged), whether `apiCallId`/`chunkIndex` are present, how many match the commit and Fusion IDs); never content or IDs |
| Committed root messages for the completed commit, the last of which has text | the selected answer (below) |
| No committed root text otherwise (handoff, background continuation, completed commit with no root message, a last committed message that carries tool requests or has no text, or no `fusion_completed`) | an empty assistant message (`content=""`, no tool calls, finish reason `stop`), logged with the outcome |

The commit replays the whole winning phase in event order, one `assistant.message` per response chunk, each with its own `messageId`: a commentary chunk and a tool chunk per tool round, then the final response, possibly split into several chunks. Several different committed texts are therefore normal, not a conflict. The plugin's rule is its own contract (the runtime's staged phase summary and its `sendAndWait` selector differ in details and aren't an oracle for it): take the **last** committed root message of the completed commit. If it carries tool requests, there is no text answer. If it has a non-empty `phase` (for example `final_answer`), the answer is its content. If it's unphased, the answer joins the contiguous chunks of its API call that end at it (same `apiCallId` and `chunkCount`, consecutive `chunkIndex`, no tools). Raw reasoning is never answer text. A Responses reply can end in standalone reasoning, which the runtime projects as unphased chunks after the reply's phased message in the same call, either empty or carrying the reasoning item's raw `content[].text`. A chunk counts as standalone reasoning, and contributes no text, only when it is unphased and tool-free, its `reasoningBlocks` hold exactly one `openai-responses` item of type `reasoning`, and its content is exactly that item's `content[].text` joined by spaces. Reasoning metadata alone proves nothing: the runtime also attaches it to an ordinary message that follows a reasoning item, and that message's own text still counts, so a newer ordinary unphased answer wins with or without attached reasoning. When every chunk after a contiguous `final_answer` chunk of that call is empty, whitespace or standalone reasoning, the answer is that `final_answer` content, emitted once. Any other phased chunk, such as `commentary`, still stops the walk and is never the answer, and a last message from a separate call with no answer text is still no answer. Earlier calls' text, commentary and uncommitted (primary or rejected) phase messages are never part of it. Committed tool requests are recorded only to find the last message; they are never dispatched.

The Cancelled and Failed rows apply to every Fusion route, not only staged ones: a phase-free Single reports `failed` or `cancelled` in its own `fusion_completed`, so streamed partial text, or output still deferred while a route is open, never turns either into a successful or empty stop. Live tool requests are still handed back when no terminal outcome arrived. Two signals stay staged-only: a `fusion_completed` with no `outcome` at all, and a failed phase with no later commit.

A routing-mode turn that ends with buffered, unattributed output and no tools also returns the empty message; the buffered bytes are discarded. So does a routing-mode turn past a tool round (after a hand-back, or a continuation over imported tool results) that goes straight to idle with no message at all, and it keeps its ledger like any routing no-answer ending; with no tool round yet, that bare idle stays `empty_response` (503). A replacement session continuing over imported tool results sends no new user prompt and need not receive a new routing event. It can return its root answer without one; an explicit Fusion route still controls how output is attributed.

If Hermes nudges after one of these empty stops (staged or routing, not [Single's or a fixed model's empty ending after a tool round](#an-empty-ending-after-a-tool-round), which keeps no ledger) by appending a reminder to the last tool result, the SDK turn has already settled. For the same sign-in, on any model or Fusion tier, the plugin imports the matching completed tool batch as history and continues in a fresh session. It does not hand the results back again or execute the recorded calls. Because that opens a replacement SDK session, a native credential needs a recorded grant, as for any carried pause (`registry._same_grant`). Without one, the retry fails closed with "the Copilot sign-in has no recorded grant" (sign in again), and nothing is created or sent. An unchanged explicit token continues. The round's ledger stays until that grant decision is made: collecting the idle state doesn't drop it, and a refusal keeps it, so a repeat is refused again rather than rebuilt statelessly ([lost live state](#lost-live-state)). If the nudged continuation also ends with a no-answer stop, the ledger keeps the round first accepted, not its nudged copy: Hermes's following retry drops the reminder and still matches it, so it is rebuilt the same way (another empty stop or an answer) instead of failing as lost state. The match compares the whole round, the assistant declaration (its text as well as its calls) and images included, after the same normalization as any request row (reasoning and other metadata dropped, a `None` content read as empty): only the last result's text may differ, and only by the appended reminder, so a retry whose declaration text or images differ is not that round and fails closed.

Withheld provisional or review output is discarded and is never by itself a reason for 422; neither is a missing `fusion_completed`. The 422 is terminal (`format_error`). Neither the plugin nor its error hints may auto-resend, or rebuild and resend, after it, because tools may already have run during the turn. `tests/test_fusion_no_answer.py` covers each row with synthetic event sequences, including a cancel with no `fusion_completed` and a completed commit with no root answer.

## Streaming and Fusion output

Classify by the SDK's resolved route `pattern` and `phasePlan`, never by tier name, model name or `agentId`.

- Fixed models, legacy Auto and phase-free **Single** stream text and reasoning deltas as they arrive. Single may emit `session.fusion_completed` with a commit ID while the final message has no Fusion attribution; don't require it. Their full `assistant.message` rows pass the same standalone-reasoning test as a commit (above), whether they arrive directly or deferred while a route is open, and a tool round's text goes through it too, so raw reasoning never replaces or becomes the answer on any path. A tool-free round's answer is selected from its root messages (tool-bearing and empty chunks included, with their chunk metadata) by the same rule as a staged commit (`Output.selected`), so a reply split into same-call chunks is returned whole, not as its last chunk. Streamed deltas are never emitted twice: only a suffix beyond the streamed text is emitted, and if the selected answer disagrees with what was streamed, the streamed text stands.
- **Cascade / Critique** (staged) withhold provisional and review output, buffer committed root messages in event order (deduped by `(commitId, messageId)`), then emit at most one committed answer with no tool calls, selected by the rule above: the last committed root message, its own content if phased, else the contiguous chunks of its API call, never raw standalone reasoning. Only an inconsistent commit (a message ID rewritten, or IDs contradicting `fusion_completed`) fails with 422 (`copilot_fusion_missing_commit`); a turn whose last committed message carries tools, or that has no committed root text, returns an empty message rather than leak a draft.
- One Fusion turn spans several internal SDK `turnId`s; lifetime is per Fusion ID.
- Status rows (`notices.py`) are presentation only, never answer text, reasoning, history or cost. Hermes has no provider status hook, so `hermes_status.py` borrows the active turn's UI sinks through a private, best-effort adapter: classic CLI forced print, and `notification.show` elsewhere. It does nothing when no sink exists and respects muted and machine-readable turns. A request-scoped `emit_status(ProviderStatus)` core hook ([hermes-agent#165775](https://github.com/NousResearch/hermes-agent/issues/165775)) would replace it.

## Cost accounting

- The **only** charge source is per-call `assistant.usage` with `copilotUsage.totalNanoAiu` and `aiCreditsStatus == "complete"`, deduped by `accounting.sourceSessionId` + `accounting.usageId`, then attributed to the Hermes request that consumed it.
- Phase completions, `session.fusion_completed` and `get_metrics()` are reconciliation views, never extra charges. (In captured Cascades, the per-call sum exactly equals phase totals and metrics.)
- `assistant.usage.cost` is a multiplier (1.0, 15.0), not nano-AIU.
- Keep integers; convert with `Decimal(nano_aiu) / 100_000_000_000` to the retail AI-credit equivalent in USD. This is not an invoice amount.
- Partial or missing accounting reports **unknown**, never zero. Abort doesn't undo usage already emitted.
- `get_usage_cost` returns `status=actual, source=provider_cost_api`; Hermes v0.23.2 persists the amount in `estimated_cost_usd`.
- Context occupancy uses the latest root prompt measurement (excluding review scope); phase-total inference input is separate metadata in `usage.copilot_usage`.

## Account limits

`fetch_account_usage` calls `account.getQuota` on the shared runtime, cached for 60 s per profile and credential (15 s on failure), with a 6-second budget inside Hermes's 10-second hook deadline. It activates for the SDK route URL (`copilot-sdk://runtime`) even when the profile default is another provider. Without a route URL it requires the SDK to be the profile default; a foreign URL never activates it. It never refreshes a grant, switches accounts or runs during inference, and failures are advisory.

## Failure handling

Consume both root `session.error` events and transport exceptions, with independent liveness and absolute deadlines ([Progress and timeouts](#progress-and-timeouts)); a plain event queue hangs if the runtime child dies (`RuntimeExitedError`). Oversized prompts produce a typed overflow error (`400 context_length_exceeded`), not silence. An explicit HTTP `401` marks `credential_rejected` (retiring a rejected non-expiring `gho_` grant with `copilot_auth_required`), whereas `authentication`/`no_account` without `401` reports `401 invalid_api_key` without retiring the stored grant. Errors are sanitized into OpenAI-shaped exceptions without tokens. Where a message or log line carries upstream text (runtime or SDK error text, exception messages, model or tool identifiers from the runtime), it goes through `redact.py`: a stable category plus a bounded, one-line excerpt that keeps error words, codes, HTTP status, durations and counts and masks token shapes (`gh*_`, `github_pat_`, bearer/basic credentials, every `Authorization` header value whatever its scheme or shape, the whole value of credential headers such as `Cookie`, `Set-Cookie`, `Proxy-Authorization`, `X-Api-Key` and `*-Token`, in header-line and quoted forms, JWTs, secret fields), URL userinfo, queries and fragments, e-mail addresses, home paths, data: URIs and long base64 or hex runs. Warnings carry the category and a short excerpt (or just the exception class); a longer excerpt goes to DEBUG, still redacted, and no exception tracebacks are logged. Errors are classified for Hermes recovery as: `401` → `auth_permanent`; `403` (`copilot_account_policy`, `copilot_fusion_tier`, including upstream `404`) → `provider_policy_blocked`; `402`/`429` (`insufficient_quota`, `rate_limit_exceeded`, never rotating credentials) and terminal `400`/`422` (`unsupported_request`, `copilot_tool_state_lost`, `copilot_aborted`, `copilot_fusion_missing_commit`) → `format_error`; `504` `copilot_no_progress` and `copilot_handback_timeout` → `timeout` (`retryable=False`, `should_fallback=True`); non-terminal `400` (`context_length_exceeded` and image errors), `504` `timeout`, and `503` (`service_unavailable`, `empty_response`, `copilot_session_limit`, `copilot_session_held`, `copilot_restart_required`) return `None` so Hermes applies its own recovery.

## Upstream seams that would simplify this

- Request-scoped provider status rows: [hermes-agent#165775](https://github.com/NousResearch/hermes-agent/issues/165775).
- Cost projection into live and stored usage, and consistent provenance in mixed-provider sessions: [hermes-agent#67764](https://github.com/NousResearch/hermes-agent/issues/67764).
- A retire hook on superseded provider instances after hot reload, so an old runtime can drain and stop and a new copy can take over without a restart. Meanwhile [an upgrade restarts the gateway](#upgrades-restart-the-gateway).
- Per-model display labels in the picker inventory, and catalog cache identity resolved per bound credential.
- A core-owned device grant and SDK credential handoff, so refresh doesn't live in plugin code.
- A session-end hook for model-provider plugins, so a tool pause whose Hermes session ended can be closed instead of waiting for the next request or a restart.
- A provider signal (or opt-out) when Hermes rewrites the newest assistant turn, such as splitting a bundled `tool_call`, so a paused remote turn needn't be recognized by shape.
