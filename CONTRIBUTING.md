# Contributing

Thanks for helping. This is a Hermes Agent model-provider plugin (`copilot-sdk`) built on the GitHub Copilot Python SDK, targeting Hermes **v0.23.2** and **v1.0.x** (CI runs both, pinning v1.0.3) and `microsoft-copilot-sdk==2.0.9`.

**Development rules, layout, the test workflow and the secrets policy live in [AGENTS.md](AGENTS.md).** They apply to humans and AI agents alike. Read [docs/DESIGN.md](docs/DESIGN.md) before changing auth, turn handling, Fusion output or accounting.

## Quick start

```sh
git clone --depth 1 --branch v0.23.2 https://github.com/NousResearch/hermes-agent ../hermes-agent   # or --branch v1.0.3
export HERMES_CHECKOUT=$PWD/../hermes-agent

scripts/dev-harness.sh setup     # venv in .devhome/ (needs uv)
scripts/dev-harness.sh check     # provider registers without auth or network
scripts/dev-harness.sh test -q   # offline suite
scripts/check-public-tree.sh     # run before every commit
```

Live tests can incur Copilot charges, so they're opt-in (`COPILOT_SDK_LIVE=1`). See AGENTS.md.

## Live tests (opt-in, billable, never in CI)

Live tests call GitHub Copilot with the harness's signed-in account and **may incur Copilot charges**. Run them only with the account owner's consent, through the dev harness (it uses an isolated `.devhome/` profile, never your installed one). Without `COPILOT_SDK_LIVE=1` they are skipped, so the offline suite and CI never run them.

```sh
scripts/dev-harness.sh native add                               # once: sign in inside .devhome
COPILOT_SDK_LIVE=1 scripts/dev-harness.sh live fusion-staged    # Fusion staged commit after a rebuild
```

`live fusion-staged` (`tests/test_live_fusion_staged.py`) runs a tool-using prompt on `fusion-max`. During the tool pause it rewrites the history, as Hermes compression does, and hands the results back. The plugin then rebuilds the SDK session as a continuation. The test passes when the turn ends with a text answer and no 422, no tool is dispatched twice, and the plugin's log lines carry no prompt or answer text. It prints the event shape (pattern, phases, commit chunks, whether a `<fusion_handoff>` tag was seen) and the cost. Fusion routing is nondeterministic: the test stops at the first attempt whose continuation runs a Cascade repair, and makes at most three attempts. One `fusion-max` attempt cost about $0.06–0.07, so a run costs at most about $0.25.

| Variable | Effect |
| --- | --- |
| `COPILOT_SDK_LIVE_FUSION_MODEL` | Model to run (default `fusion-max`; for example `fusion-high`, or a fixed model to check the plumbing cheaply) |
| `COPILOT_SDK_LIVE_ATTEMPTS` | Attempts, 1–3 (default 3) |
| `COPILOT_SDK_CAPTURE=<file>` | Write a redacted projection of the selected attempt's events: structure, model names, lengths and aliased IDs only (`tests/fusion_capture.py`). Write it under `.devhome/tmp/`, review it by diff, then copy it to `tests/fixtures/` |

`scripts/check-public-tree.sh` uses portable patterns only (home paths, private and Tailscale addresses, non-noreply emails, token, key and session-ID shapes, forbidden files). To also catch your own name, host names or profile names, list them in a gitignored `.scrub-local.txt` (`deny: <regex>` / `allow: <regex>` lines; see `scripts/check_public_tree.py`). Before publishing, scan what will actually be pushed: `--tree <ref>` for a squashed release commit, `--ref <ref>` for every commit and blob reachable from a ref.

## Pull requests

- Keep changes small, each with an offline test that fails before and passes after.
- Describe the user-visible effect. If you change behaviour documented in `docs/DESIGN.md` or `docs/KNOWN-LIMITATIONS.md`, update the doc in the same PR.
- Release notes live in GitHub Releases (no CHANGELOG file). Maintainers bump `version` in `plugin/plugin.yaml` on release.

## Security

Report vulnerabilities privately; see [SECURITY.md](SECURITY.md).
