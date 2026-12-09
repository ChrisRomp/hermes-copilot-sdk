#!/usr/bin/env bash
# Scan what would be published for personal data, host details and secrets.
#   scripts/check-public-tree.sh [DIR]          working tree (default: repository root)
#   scripts/check-public-tree.sh --tree REF     the tree a squashed release of REF publishes
#   scripts/check-public-tree.sh --ref REF      everything reachable from REF (history)
# Private literals go in the gitignored .scrub-local.txt; see check_public_tree.py.
# Exit 0 when clean, 1 with findings, 2 on errors. Run before every commit.
set -euo pipefail
exec "${PYTHON:-python3}" "$(dirname -- "${BASH_SOURCE[0]}")/check_public_tree.py" "$@"
