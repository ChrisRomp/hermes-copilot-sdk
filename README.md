# Hermes Copilot SDK provider

`copilot-sdk` is a [Hermes Agent](https://github.com/NousResearch/hermes-agent) model-provider plugin that runs GitHub Copilot models through the official [GitHub Copilot SDK](https://github.com/github/copilot-sdk) (`microsoft-copilot-sdk`). Sign in with your GitHub account, then use any model your Copilot plan and policies allow, including Copilot Fusion, from the Hermes CLI, TUI, Desktop, gateway and messaging surfaces, with Hermes tools, approvals and session history.

> Not affiliated with or endorsed by GitHub or Microsoft. GitHub Copilot is a trademark of GitHub, Inc. This project does not bundle the Copilot runtime; usage is subject to your Copilot plan, policies and the GitHub Terms.

## Why

- **Official SDK.** Uses the supported Copilot SDK and its pinned runtime, not a reverse-engineered HTTP endpoint.
- **Your account's models.** The model list comes from your account's SDK catalog: fixed models from every vendor Copilot offers, plus Fusion. Models and tiers that your plan or organization policy blocks are shown as unavailable (CLI setup) or omitted (pickers).
- **Native Hermes tools.** The SDK sees Hermes's tool definitions, but Hermes executes every call, with its usual approvals, delegation and transcripts. The runtime's own built-in tools and MCP servers are turned off.
- **Actual AI-credit cost.** Per-turn cost comes from the SDK's provider-reported usage (`cost_status=actual`, `cost_source=provider_cost_api`), as the retail AI-credit equivalent. Incomplete accounting stays unknown rather than becoming zero.
- **Plan usage.** `/usage` shows an Account limits block from the SDK's quota API (premium interactions, reset date, and balances when GitHub reports them).
- **Copilot Fusion.** [Copilot Fusion](https://docs.github.com/en/copilot/concepts/models/copilot-fusion) routes each request across Copilot models, for example one drafts and another reviews, to balance quality and cost. `fusion` follows your account's default tier; `fusion-high`, `fusion-max` and other advertised tiers can be pinned. Staged routes stream one committed answer, with short status rows such as `Fusion reviewed the draft with <model> · 10s`.

## Requirements

- Hermes Agent **v0.23.2** or **v1.0.x** (tested on v1.0.3) on macOS or Linux (including WSL; not native Windows)
- `microsoft-copilot-sdk==2.0.9` (installed by `--yes-deps`); on first use the SDK downloads its pinned Copilot runtime from GitHub
- A GitHub account with an active **Copilot subscription**

## Install

```sh
hermes plugins install 'https://github.com/ChrisRomp/hermes-copilot-sdk#plugin' --enable --yes-deps
```

`#plugin` installs only the plugin directory (manifest, entry point and provider package). `--yes-deps` approves the declared Python dependency, not security-scan findings; omit it to review the dependency interactively. If the provider doesn't appear in `hermes model`, run `hermes plugins enable copilot-sdk`. To update, see [Updating](docs/INSTALL.md#updating).

## Sign in

```sh
hermes auth add copilot-sdk      # GitHub device sign-in: open the URL, enter the code
hermes auth status copilot-sdk
hermes model                     # select the Official GitHub Copilot SDK provider
```

In Hermes Desktop, select **GitHub Copilot (SDK)** under **Settings → Accounts**. In the web dashboard, use **Provider Logins (OAuth) → GitHub Copilot (SDK) → Login**. Device grants are stored in the selected Hermes profile's credential pool. See the [install and sign-in guide](docs/INSTALL.md) for details or to use your own GitHub App or OAuth App.

## Model IDs

| ID | Meaning |
| --- | --- |
| `fusion` | Copilot Fusion at your account's advertised default tier (follows GitHub if the default changes). |
| `fusion-high`, `fusion-max`, `fusion-<tier>` | Fusion pinned to an explicit tier, when your account offers it. |
| fixed models, e.g. `gpt-5.6-luna`, `claude-opus-5.5` | Any model in your account's SDK catalog, by its SDK ID. |

`fusion/<tier>` (for example `fusion/high`) is accepted as an input alias for older selections but is not listed as a choice. Fusion manages reasoning effort per step, so Fusion rows have no reasoning-level picker; choose a fixed model to control effort.

```sh
hermes chat --provider copilot-sdk --model fusion-high --query 'Hello'
/model fusion-max --provider copilot-sdk      # inside a session
```

## Known limitations

Details in [docs/KNOWN-LIMITATIONS.md](docs/KNOWN-LIMITATIONS.md).

**All models (this plugin on Hermes v0.23.2):**

- **Images in user messages and tool results.** Vision models (per the Copilot catalog, plus the verified Fusion tiers) receive images in the current message; a rebuilt session keeps the newest 3 history images and replaces older ones with a note. Tool-result images (screenshots, `vision_analyze`) go with the live tool result but become a note when a session is rebuilt. Unverified Fusion tiers and the legacy `auto` ID get images as text, and non-`data:` image URLs are passed verbatim as text, never fetched. Other attachments, structured output, `n > 1`, required/named tool choice and logprobs are unsupported, and sampling parameters such as `temperature` are ignored. See [image input](docs/KNOWN-LIMITATIONS.md#image-input).
- **Cold pickers.** A fresh Ink/Desktop picker may show the provider as needing setup until background discovery finishes. Reopen it, or use `/model --refresh` (Ink) / **Refresh Models** (Desktop).
- **Labels.** Pickers show model IDs (`fusion-high`), not the SDK's display names; Desktop formats them locally (e.g. "Fusion High").
- **Cost display.** Cost is stored and shown in the Desktop sidebar (**Filters → Show → Cost**, amounts ≥ $0.01), but v0.23.2 doesn't put cost in the live usage payload or the Context Usage popover. Mixed-provider sessions (for example after a fallback) can report contradictory cost provenance: [hermes-agent#67764](https://github.com/NousResearch/hermes-agent/issues/67764).
- **Typed provider syntax.** Use `/model fusion-high --provider copilot-sdk`; v0.23.2 doesn't route `copilot-sdk:fusion-high`.
- **Turn timeouts.** Silence alone doesn't end a turn while the runtime answers liveness pings; a turn fails after 150 s with nothing from a hung runtime, or after 20 minutes in total. Raise `copilot_sdk.turn_timeout_seconds` for long Fusion turns ([config](docs/INSTALL.md#configuration-reference)).
- **Updates need a gateway restart.** Install, then restart the gateway (and dashboard). Until then the previous copy keeps its SDK runtime and its sessions, and requests that would touch them get a retryable 503 that says to restart ([details](docs/KNOWN-LIMITATIONS.md#updating-a-running-gateway)).
- **Local session logs.** The local SDK runtime keeps each live session's transcript, including tool arguments and results, as unencrypted files under the Hermes home (readable only by your user) until the session ends, so a tool pause can survive a runtime crash. See [what is stored on disk](docs/DESIGN.md#what-is-stored-on-disk).

**Fusion only:**

- **Status rows.** Hermes has no provider status hook yet. Fusion status rows appear inline in the classic CLI; other surfaces use existing notices where supported: [hermes-agent#165775](https://github.com/NousResearch/hermes-agent/issues/165775).
- **No reasoning-level control.** Fusion manages effort per step; pick a fixed model to set reasoning effort.
- **Repair passes can repeat tool calls.** When Fusion's judge rejects a draft, the repair step may re-run the draft's tools, so make side-effecting tools idempotent.
- **Context is runtime-managed per step.** The runtime may compact or truncate what an individual Fusion model call sees. For exact prompt control, use a fixed model.
- **Slow compression summaries.** By default Hermes writes compression summaries with the main model, so on Fusion each one runs a full cascade. Pinning compression to a lightweight model is optional but recommended: see [recommended configuration with Fusion](docs/INSTALL.md#recommended-configuration-with-fusion).

## Documentation

- [docs/INSTALL.md](docs/INSTALL.md): sign-in, self-hosting your own GitHub App or OAuth App, config keys, updating
- [docs/DESIGN.md](docs/DESIGN.md): architecture and contributor notes
- [docs/KNOWN-LIMITATIONS.md](docs/KNOWN-LIMITATIONS.md)
- [CONTRIBUTING.md](CONTRIBUTING.md): how to contribute; [AGENTS.md](AGENTS.md): development rules and test workflow (for humans and AI agents)
- [SECURITY.md](SECURITY.md). Release notes are published in GitHub Releases.

## License

[MIT](LICENSE)
