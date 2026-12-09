# Security policy

## Reporting a vulnerability

Please report vulnerabilities **privately** through GitHub's [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability): open the [upstream repository's Security tab](https://github.com/ChrisRomp/hermes-copilot-sdk/security) and choose **Report a vulnerability**. Don't open a public issue, and don't include real tokens in the report. Redacted logs are welcome.

You should get an acknowledgement within a week. Fixes are released as a new version and noted in GitHub Releases.

Supported versions: the latest release.

Issues in Hermes Agent itself go to [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent); issues in the Copilot SDK or runtime go to [github/copilot-sdk](https://github.com/github/copilot-sdk).

## How tokens are handled

- **Storage:** native GitHub user tokens (access and refresh) are stored in the Hermes profile's credential pool (`auth.json` under the profile's Hermes home) through Hermes's auth storage and locking. The plugin has no separate token store and does not deliberately include tokens in config, logs, transcripts or session metadata. Share only redacted logs.
- **No borrowed credentials:** the plugin never reads `GH_TOKEN`, `GITHUB_TOKEN`, the GitHub CLI's login, or the SDK's own login store, and strips ambient tokens from the SDK runtime's environment. The supported headless configuration is `COPILOT_GITHUB_TOKEN` with `copilot_sdk.allow_headless_token: true`; without that setting the plugin rejects the token even when Hermes core hands it over. The plugin reads it via Hermes's scoped secrets and reads no other token variable.
- **Transport to the SDK:** the selected token is passed to the SDK runtime over its stdio channel for each session, never on a command line or in the child's environment.
- **Device flow:** GitHub OAuth requests go to `github.com`; account lookups go to `api.github.com`. The flow uses a public client ID; there is no client secret. No OAuth scopes are requested. The plugin uses only the account ID and login from the user lookup. When checking `/usage` with an explicit token, it also uses `api.github.com` to look up the account ID.
- **Refresh:** expiring tokens are refreshed under the pool lock; the old pair is replaced atomically. A failed refresh requires a new sign-in and never falls back to another account or token.
- **Logout:** `hermes auth logout copilot-sdk` removes local credentials. Revoke consent at GitHub under **Settings → Applications**.
- **Network:** besides github.com sign-in, all model traffic goes through the official Copilot SDK runtime, which the SDK downloads from GitHub on first use.
