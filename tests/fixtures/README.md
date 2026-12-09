# Test fixtures

Redacted projections of real Copilot SDK 2.0.9 responses, used by the offline suite. They contain structure, event order, model and tier metadata, and usage counters only: no tokens, account or user IDs, logins, session or device IDs, local paths, or prompt and response text from real accounts. IDs such as `id17` are aliases local to each file. Internal-only catalog models are aliased (`redacted-internal-N`) with placeholder prices. Tool names are either synthetic (such as `fixture_lookup` or `get_magic_number`) or names of public Hermes tools.

| File | Used by | Content |
| --- | --- | --- |
| `catalog.json` | `test_auth_runtime.py` | `rpc.models.list` catalog with Fusion tiers and policy states |
| `fixed-sdk-2.0.9.json` | `test_handback.py` | fixed-model hand-back timelines (parallel, single, permission, import) |
| `fusion.json` | `test_handback.py` | Fusion Single/Cascade event projections, including commit replay |
| `bridge-split.json` | `test_bridge_split.py` | One paused `tool_call` bridge call bundling two entries, and the pieces Hermes splits it into (first keeps the paused ID, then a `call_<12 hex>` ID). Entry arguments and results are placeholders. The test runs Hermes's own split and checks it against this shape. |
| `cascade-repair.jsonl` | `test_cascade_repair.py` | Ordered projection of a persisted Cascade trace: solver read and delegation, judge rejection, repair handoff, two fresh requests, repair-only commit. IDs are aliases; path, goal and final answer are placeholders. The test supplies the transient live declarations and runs the pinned Hermes file reader. |
| `fusion-staged-continuation.jsonl`, `fusion-staged-continuation-chunked.jsonl` | `test_fusion_staged_fixture.py` | Live `fusion-max` captures (`COPILOT_SDK_CAPTURE`, `tests/fusion_capture.py`). A Single turn pauses on three tool calls. History is rewritten during the pause, and the rebuilt continuation runs a Cascade: primary, judge reject, handoff, repair, commit. The repair commits one `final_answer` chunk, or (chunked) an empty unphased chunk followed by the `final_answer` chunk. Rows keep event types, enum fields, model names, lengths and aliased IDs; consecutive deltas are merged. The test rebuilds placeholder text of each recorded length. |
| `usage.json` | `test_facade.py` | per-call `assistant.usage` accounting cases |
| `account-quota-unlimited.json` | `test_account_usage.py` | Synthetic `account.getQuota` response with the shape of an unlimited-entitlement account (counters and reset date are made up) |

Review any new capture by diff and run `scripts/check-public-tree.sh` before committing.
