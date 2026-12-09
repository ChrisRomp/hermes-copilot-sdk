#!/usr/bin/env bash
# Filter Hermes's `uv export` output (stdin) into requirements that install on
# every Python this plugin supports (stdout).
#
# Hermes v0.23.2 gates each core dependency on python_version >= '3.14'; its lock
# supports only 3.14 and keeps <3.14 so old installs can run their updater. Newer
# uv releases write that gate into every exported marker, so on 3.11 uv installs
# none of Hermes's deps and says nothing. Drop the gate to install the same
# locked pins on 3.11, and fail if any other Python-version marker remains or a
# core pin is missing.
set -euo pipefail

die() { printf 'ungate-hermes-requirements: %s\n' "$*" >&2; exit 1; }

out=$(sed -E -e "s/ ; python_full_version >= '3\\.14'\$//" \
    -e "s/ ; python_full_version >= '3\\.14' and / ; /")

if grep -v '^[[:space:]]*#' <<<"$out" | grep -Eq 'python_(full_)?version'; then
    die 'unexpected Python-version marker left in the export'
fi
for pkg in openai ruamel-yaml pydantic httpx; do
    grep -Eq "^${pkg}==[^ ;]+\$" <<<"$out" || die "no unconditional ${pkg} pin in the export"
done
printf '%s\n' "$out"
