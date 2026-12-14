# AGENTS.md

Instructions for AI coding agents working in this repository. Human contributors: see [CONTRIBUTING.md](CONTRIBUTING.md); these rules apply to you too.

## What this is

A Hermes Agent model-provider plugin (`copilot-sdk`) built on the GitHub Copilot Python SDK. Target: Hermes **v0.23.2** and **v1.0.x** (CI pins v1.0.3), `microsoft-copilot-sdk==2.0.9`, Python 3.14 (the only version Hermes v0.23.2 supports). Where the two cores differ, prefer the v1.0.x module and fall back to v0.23.2 in a guarded import; keep the suite green on both. Read [docs/DESIGN.md](docs/DESIGN.md) before changing auth, turn handling, tool hand-back, Fusion output, context and turn lifecycle, or accounting. Known gaps are in [docs/KNOWN-LIMITATIONS.md](docs/KNOWN-LIMITATIONS.md).

## Layout

- `plugin/`: the only installed directory (`plugin.yaml`, `__init__.py`, `copilot_sdk/`). Keep dev files out of it; it's installed via `#plugin`.
- `plugin/copilot_sdk/sdk_compat.py`: the only module that touches SDK internals. Import the SDK lazily: importing the plugin must not import `copilot` or start a process (`tests/test_package.py` enforces this).
- `tests/`: the offline pytest suite. `tests/fixtures/` holds redacted projections of real SDK output.
- `scripts/dev-harness.sh`: an isolated dev environment and live smoke tests.
- `scripts/check-public-tree.sh`: scans tracked files for personal data, host details and secrets.
- `docs/`: user and contributor docs.

## Workflow

- Work on `main`. Don't switch branches to look for notes or history.
- Run tests with:
  ```sh
  export HERMES_CHECKOUT=<hermes-checkout>   # a v0.23.2 or v1.0.x source checkout; rerun setup after switching
  scripts/dev-harness.sh setup               # once: venv in .devhome/ (needs uv)
  scripts/dev-harness.sh test -q             # offline suite
  ```
  Without the harness (as in CI), put the Hermes checkout, `plugin/` and the repo root on `PYTHONPATH`, point `HOME` and `HERMES_HOME` at temporary directories, and run `python -m pytest -q`.
- Live tests and harness live modes call GitHub and **may incur Copilot charges**. They're skipped unless `COPILOT_SDK_LIVE=1` is set. Never enable them in CI, or without the account owner's consent.
- Before every commit, the suite must be green and `scripts/check-public-tree.sh` clean.
- Never add a git remote or push unless the maintainer asks.

## Code rules

- Keep changes small and covered by an offline test. Fix the root cause; no broad try/except that hides SDK or Hermes errors.
- Use Hermes's public provider hooks. Don't monkey-patch Hermes core or add hardcoded catalog rows. If a core seam is missing, document it in `docs/KNOWN-LIMITATIONS.md`.
- Hermes executes every tool. Never dispatch a tool from committed replay, never dedupe tool calls by name and arguments, and never let the SDK runtime's built-in tools or MCP servers back in.
- Hermes's transcript is canonical. The SDK session is a rebuildable projection; follow the cancellation and rebuild contract in DESIGN.md.
- Never treat aggregate usage as a charge, never report missing cost as zero, and never rotate accounts on quota or policy errors.
- Read secrets via `agent.secret_scope.get_secret`. Never read `GH_TOKEN`, `GITHUB_TOKEN` or GitHub CLI credentials in plugin code.
- When behaviour moves from Planned to Current in DESIGN.md, update the doc in the same commit.

## Secrets and fixtures

- **Never commit tokens**, client secrets, private keys, `.env` files, `auth.json` or `.devhome/`.
- Tests use obviously fake values (`ghu_fixture_native`, `test-client-id`, user ID `42`).
- Fixtures must stay redacted: no tokens, account or user IDs, logins, emails, session or device IDs, local paths, or prompts from real accounts. Review new captures by diff.
- Use neutral names in docs and tests: profiles `default`, `profile1`, `profile2`; paths `~/.hermes`, `<hermes-checkout>`.
