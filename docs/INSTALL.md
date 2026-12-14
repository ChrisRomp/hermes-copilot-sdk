# Install, sign-in and configuration

## Install

```sh
hermes plugins install 'https://github.com/ChrisRomp/hermes-copilot-sdk#plugin' --enable --yes-deps
```

- Requires Hermes v0.23.2 or v1.0.x on macOS or Linux and a GitHub account with a Copilot subscription. Native Windows is not supported; use Linux under WSL instead.
- `#plugin` selects the plugin directory; docs, tests and scripts are not installed.
- `--yes-deps` approves the declared `microsoft-copilot-sdk==2.0.9` dependency. It does not approve security-scan findings. Enabling the plugin can also make Hermes resolve or download packages for its managed Python environment; a local plugin source alone does not make installation offline.
- To pin a reviewed commit, add `--ref <full-40-char-sha>` (v0.23.2 accepts only a full commit SHA, not a tag or branch).
- On first use the SDK downloads its pinned Copilot runtime from GitHub. This plugin does not bundle or mirror it.
- In `hermes model` on v0.23.2, the provider appears as **Official GitHub Copilot SDK (experimental local provider)**. If the row is missing or `hermes plugins list` shows `copilot-sdk` disabled, run `hermes plugins enable copilot-sdk`. Restart a running gateway or dashboard so it loads the plugin. The runtime is local; inference is hosted by GitHub.

**Privacy and billing:** GitHub's hosted Copilot service receives the prompt and conversation context for each request. Requests count against your Copilot plan and can incur charges. Cost shown in Hermes is the provider-reported retail AI-credit equivalent, not an invoice. The local SDK runtime also keeps each live session's transcript (system prompt, messages, tool arguments and results, images) as unencrypted files under the Hermes home (`~/.hermes/copilot-sdk/`, readable only by your user) until the session ends, so a tool pause can survive a runtime crash; see [what is stored on disk](DESIGN.md#what-is-stored-on-disk).

## Sign in

```sh
hermes auth add copilot-sdk       # device flow: open the URL, enter the code, approve
hermes auth status copilot-sdk    # account and health, never the token
hermes model                      # choose a GitHub Copilot (SDK) model
```

In Hermes Desktop, select **GitHub Copilot (SDK)** under **Settings → Accounts**. In the web dashboard, use **Provider Logins (OAuth) → GitHub Copilot (SDK) → Login**. Before approving, check the app name and GitHub account on the verification page.

- Grants are stored only in the selected Hermes profile's credential pool (`~/.hermes/auth.json`, or `~/.hermes/profiles/<name>/auth.json`), one per GitHub user ID. Sign in separately in each profile that should use Copilot.
- Logout clears local Hermes credentials only. To revoke consent at GitHub, use **Settings → Applications → Authorized GitHub Apps** (or **Authorized OAuth Apps**).
- Quota, policy and rate-limit errors never switch to another account.

By default, sign-in uses the plugin's built-in GitHub App (client ID `Iv23ctnIT510aelITTn0`; a client ID is public, not a secret). To use your own app instead, configure it as below. To disable device sign-in, set `none` in the highest-priority client ID setting you use.

## Use your own GitHub App or OAuth App

Any publisher can register an app for device sign-in. Never reuse another integration's client ID (GitHub CLI, VS Code, Copilot CLI and so on).

### GitHub App (recommended; `ghu_` tokens, expiring and refreshable)

On GitHub: **Settings → Developer settings → GitHub Apps → New GitHub App** (or the organization's settings).

| Setting | Value |
| --- | --- |
| GitHub App name | Unique and recognizable. Don't imply GitHub, Microsoft or Nous endorsement. |
| Homepage URL | Your project or profile URL. |
| Callback URL | Leave blank (device flow doesn't use it). |
| Expire user authorization tokens | **On.** Hermes requires the refresh token for `ghu_` grants. |
| Request user authorization (OAuth) during installation | Off. |
| Enable Device Flow | **On.** |
| Webhook → Active | Off; no events. |
| Permissions | None. Don't add repository, organization or write permissions. |
| Where can this GitHub App be installed? | **Only on this account** for personal use. Choose **Any account** to let other people sign in with it. |

Copy the **Client ID** (not the numeric App ID). No client secret, private key or installation is needed: users authorize the app via device flow without installing it, and requests are billed to the authorizing user's Copilot plan.

### OAuth App (`gho_` tokens)

**Settings → Developer settings → OAuth Apps → New OAuth App.** Set any homepage URL, use a placeholder callback such as `http://127.0.0.1/`, enable **Device Flow**, and copy the **Client ID**. Don't create a client secret.

### Configure the client ID

In the profile's `config.yaml`:

```yaml
copilot_sdk:
  oauth_client_id: "<your Client ID>"
```

or in the environment of the Hermes process (for example the profile's `.env`): `COPILOT_SDK_CLIENT_ID=<your Client ID>`.

Precedence: `COPILOT_SDK_CLIENT_ID` → `COPILOT_SDK_OAUTH_CLIENT_ID` (legacy name) → `copilot_sdk.oauth_client_id` → built-in app. The first nonempty setting wins; `none` disables device sign-in without falling through. Grants are bound to the client ID that created them: after changing it, sign in again.

Hermes requests no OAuth scope; it reads only the account's ID and login from `GET /user`.

### Token lifetimes

| Grant | Behavior |
| --- | --- |
| GitHub App `ghu_` | Access token ~8 h, refresh token ~6 months. Hermes refreshes it with the client ID (no secret) and rebuilds the SDK session when 65 minutes or less remain. A refresh while Hermes runs a tool doesn't lose the tool round: the results go to a fresh session with the new token, and nothing runs twice. |
| Expiring OAuth App `gho_` | Same as above (~8 h access token; refresh token expires after 6 months unused). |
| Non-expiring OAuth App `gho_` | No refresh. If GitHub rejects it (`401`), sign in again. |

If a refresh token expires or is rejected, Hermes asks you to sign in again; it never falls back to a different credential. GitHub.com apps registered on or after 2027-01-05 support only expiring user tokens.

## Configuration reference

| Key / variable | Default | Purpose |
| --- | --- | --- |
| `copilot_sdk.oauth_client_id` | built-in app | Client ID for device sign-in (`none` disables device sign-in). |
| `COPILOT_SDK_CLIENT_ID`, `COPILOT_SDK_OAUTH_CLIENT_ID` | unset | Environment override for the client ID (`none` disables device sign-in). |
| `copilot_sdk.allow_headless_token` | `false` | Allow `COPILOT_GITHUB_TOKEN` for unattended use when the profile has no native sign-in. While it is `false`, the plugin rejects any non-native key it receives for this provider, including one Hermes reads from `.env` itself, with a sign-in message. |
| `COPILOT_GITHUB_TOKEN` | unset | Headless token (only with `allow_headless_token: true`), e.g. a fine-grained PAT with the **Copilot Requests** permission. Set it in the profile's `.env`, never on a command line. Hermes doesn't store or refresh it. |
| `copilot_sdk.turn_idle_timeout_seconds` | `150` | Liveness window. Silence alone doesn't end a turn: after ~20 s without runtime progress the plugin pings the runtime, and a turn is cancelled early only when nothing (no event, no ping answer) has come from the runtime for this many seconds (a hung runtime). Keep it well above the ~20 s ping interval. If you raise it above Hermes's stale-stream timeout, raise `providers.copilot-sdk.stale_timeout_seconds` too. |
| `copilot_sdk.turn_timeout_seconds` | `1200` | Absolute cap on one SDK turn, however busy or quiet it is (for example a long Fusion Max cascade, or a model that thinks silently). A turn with no progress at all by then fails with `copilot_no_progress`. |

Both timeout settings require a finite positive number. Other values, except an unset or null value, log a warning and use the default.

A turn that times out fails with `copilot_no_progress` (no progress at all before the cap) or a timeout naming the limit it hit. If it times out while handing tool results back, even after Hermes compacted the conversation or refreshed the token mid-round, it fails with `copilot_handback_timeout` and isn't resent as is, because the tools already ran; a configured fallback model continues from the executed results. Raise `turn_timeout_seconds` for long Fusion turns over large contexts.

Native grants always take precedence over the headless token. Ambient `GH_TOKEN`/`GITHUB_TOKEN` and GitHub CLI logins are never used.

## Recommended configuration with Fusion

This is optional. The plugin never sets or overrides your `auxiliary.*` choices.

**Why.** With `auxiliary.compression.provider: auto` (the default), Hermes writes its context-compression summaries with the **main model**. That's by design in Hermes. When the main model is a Fusion model, every summary runs a full Fusion cascade: minutes per compression, the full Fusion price, and an occasional stall at Hermes's 300 s summary limit. In a long-running Fusion session, summaries took between 18 s and 324 s, and two stalled. Hermes can compress in the middle of a turn, while a tool runs, and that [rebuilds the paused session](KNOWN-LIMITATIONS.md#context-compression-during-a-tool-pause). A slow summary keeps the turn waiting longer. A faster model shortens that wait, though the rebuild still happens.

**Recommendation.** Pin compression to a fast, lightweight Copilot model through this plugin:

```yaml
auxiliary:
  compression:
    provider: copilot-sdk
    model: gpt-6-luna   # any enabled "lightweight" model in your catalog
```

- **Choose the model.** Copilot's model catalog puts small, fast models in the `lightweight` category (`modelPickerCategory: lightweight`). At the time of writing that includes `gpt-6-luna`, `claude-haiku-5.5` and `mai-code-2-flash`. `hermes model` (Copilot SDK) lists the models your account can use, with each one's context window, but it doesn't show the category. Pick a lightweight model that appears there. Its context window should be at least as large as your main model's, so it can read everything Hermes asks it to summarize.
- **Set `model` explicitly.** The plugin doesn't define a default auxiliary model, so leaving `model` empty doesn't select a lightweight one.
- **Re-check after catalog changes.** Model IDs change over time. If the pinned model is retired or disabled, Hermes's auxiliary fallback takes over: `auxiliary.compression.fallback_chain` if you set one, and finally your main model, which for Fusion brings back the slow summaries. Hermes logs `falling back to …` in `agent.log` when this happens.
- **Cost.** A summary on a lightweight model costs far less than a Fusion cascade, which runs several models per summary.

## Updating

```sh
hermes plugins install 'https://github.com/ChrisRomp/hermes-copilot-sdk#plugin' --force --ref <full-40-char-sha> --enable --yes-deps
```

v0.23.2 won't overwrite an installed plugin without `--force`, and `hermes plugins update` does not advance an explicit `--ref`. Alternatively, run `hermes plugins remove copilot-sdk` and install again (this clears the plugin's enablement and its plugin permission grants, not your sign-in; re-enable as needed).

**An upgrade is: install, then restart the gateway (and dashboard).**

1. Install the new version (the command above).
2. Restart the gateway and the dashboard: `hermes gateway restart`, or restart the service that runs them.

Hermes hot-reloads the plugin on install, but the new copy doesn't take sessions over from the old one: the old copy and its SDK runtime process (~120–150 MB) keep running until the process exits. Until the restart, a session the old copy holds (a running turn, a turn waiting on tools, its cleanup) gets the retryable `copilot_session_held` (503). The new copy also won't start its runtime beside an older copy that still holds sessions (`copilot_restart_required`, 503). Both messages say to restart the gateway. Turns that were waiting on tools continue after the restart: they're rebuilt from the executed results Hermes recorded (not resumed), and no tool runs again. See [upgrades restart the gateway](DESIGN.md#upgrades-restart-the-gateway).

After an update, if a picker still shows stale choices, use `/model --refresh` (Ink) or **Refresh Models** (Desktop).

## Uninstall

```sh
hermes auth logout copilot-sdk
hermes plugins remove copilot-sdk
```

## Sources

- GitHub Apps: [registering](https://docs.github.com/en/apps/creating-github-apps/registering-a-github-app/registering-a-github-app), [device flow user tokens](https://docs.github.com/en/apps/creating-github-apps/authenticating-with-a-github-app/generating-a-user-access-token-for-a-github-app), [refreshing user tokens](https://docs.github.com/en/apps/creating-github-apps/authenticating-with-a-github-app/refreshing-user-access-tokens)
- OAuth Apps: [authorizing](https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/authorizing-oauth-apps), [creating](https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/creating-an-oauth-app)
- [Copilot SDK source and documentation](https://github.com/github/copilot-sdk/tree/d225d979c6b21c01bc9a2a34339f72d983caaab3) (the revision referenced by this plugin)
- [Authenticating Copilot CLI](https://docs.github.com/en/copilot/how-tos/copilot-cli/set-up-copilot-cli/authenticate-copilot-cli) (headless tokens)
