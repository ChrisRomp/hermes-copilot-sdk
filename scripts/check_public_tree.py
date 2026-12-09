#!/usr/bin/env python3
"""Scan what would be published for personal data, host details and secrets.

Usage (via scripts/check-public-tree.sh):
  check-public-tree.sh [DIR]            files git would publish from DIR's working tree
                                        (tracked + untracked, not ignored); default: repo root
  check-public-tree.sh --tree REF ...   every blob in each REF's tree: what a squashed
                                        release commit of REF publishes
  check-public-tree.sh --ref REF ...    every commit, tag and blob version reachable from
                                        each REF: what pushing REF's history publishes
Options:
  --local FILE   extra local patterns (default: DIR/.scrub-local.txt, read if present)
  --no-local     ignore the local pattern file

The built-in patterns are portable: no names, hosts or accounts. Put private
literals (your name, host names, profile names) in the gitignored local file:

  # comment
  deny: <regex>    case-insensitive Python regex; a match is a finding
  allow: <regex>   masks matching spans (e.g. a LICENSE line) before deny: runs

Every match is judged on its own: an allowed span never hides another match on
the same line. Binary files are scanned as bytes (and listed). Read or git
errors exit 2. Matches are printed redacted. Exit 0 clean, 1 findings, 2 error.

A clean run is not proof of absence: see tests/test_public_scan.py for the
known false negatives.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# Pattern sources are written so they never match their own text: this file is
# scanned like every other file, without exemptions.
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# Reserved names (RFC 2606/6761) on either side of the "@" are fixtures, e.g.
# https://github.com@example.test in a URL-spoofing test.
_RESERVED = r"(?:[a-z0-9-]+\.)*(?:example\.(?:com|org|net)|[a-z0-9-]+\.(?:example|test|invalid|localhost))"
_EMAIL_ALLOWED = re.compile(
    r"(?i)(?:[a-z0-9._+-]+@users\.noreply\.github\.com"   # GitHub noreply
    rf"|[a-z0-9._%+-]+@{_RESERVED}|{_RESERVED}@[a-z0-9.-]+"
    r"|git@github\.com"                                   # SSH clone URL
    r"|noreply@github\.com)$")                             # GitHub web-flow committer

# (label, regex, allow-predicate or None). Case-sensitive unless (?i).
PATTERNS: list[tuple[str, re.Pattern[str], Callable[[str], bool] | None]] = [
    ("home path", re.compile(r"(?<![\w.~-])(?:/Users|/home|/root)/(?![<{$])[A-Za-z0-9._-]+"), None),
    ("Windows home path", re.compile(r"(?i)\b[A-Z]:[\\/]+Users[\\/]+(?![<{%$])[A-Za-z0-9._-]+"), None),
    ("private IPv4", re.compile(
        r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|169\.254)\.\d{1,3}\.\d{1,3}(?![\d.])"), None),
    ("Tailscale/CGNAT IPv4", re.compile(
        r"(?<![\d.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?![\d.])"), None),
    # Tailnet names anywhere; LAN suffixes only as a URL host or host:port, since
    # `x.local` and `x.internal` are also ordinary code attributes.
    ("private host name", re.compile(
        r"(?i)\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:ts\.net|home\.arpa)\b"
        r"|(?i:[a-z][a-z0-9+.-]*://(?:[^/\s@]*@)?[a-z0-9-]+(?:\.[a-z0-9-]+)*"
        r"\.(?:local|lan|internal|localdomain|intranet)\b)"
        r"|(?i:\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:local|lan|internal|localdomain|intranet):\d{2,5}\b)"), None),
    ("email address", _EMAIL, lambda m: _EMAIL_ALLOWED.match(m) is not None),
    ("GitHub token", re.compile(r"\b(?:gh[opusr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,})"), None),
    # OAuth App client IDs (a personal dev app). The built-in GitHub App's
    # client ID (Iv23...) is public and shipped in plugin code.
    ("OAuth App client ID", re.compile(r"\bOv2[0-9][A-Za-z0-9]{12,}\b|\bIv1\.[0-9a-f]{16}\b"), None),
    ("API key", re.compile(
        r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}|\bAKIA[0-9A-Z]{16}\b|\bxox[abprs]-[A-Za-z0-9-]{10,}"
        r"|\bAIza[0-9A-Za-z_-]{35}\b"), None),
    ("bearer credential", re.compile(r"(?i)\bbearer\s+(?![<{$])[A-Za-z0-9._~+/-]{24,}=*"), None),
    ("private key", re.compile(r"-{5}BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-{5}"), None),
    (".env-style secret", re.compile(
        r"(?m)^\s*(?:export\s+)?[A-Z][A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|PRIVATE_KEY)[A-Z0-9_]*"
        r"\s*=\s*['\"]?(?![<{$'\"\s])[^\s'\"]{8,}"), None),
    ("Hermes session ID", re.compile(r"\blocal-[0-9a-f]{16,}\b|\b20\d{6}_\d{6}_[0-9a-f]{6}\b"), None),
    ("UUID (session/device ID shape)", re.compile(
        r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b"), None),
    ("install/grant fingerprint", re.compile(r"installs/[0-9a-f]{16}|fingerprint\"?[:=] *\"?[0-9a-f]{12,}"), None),
    ("account/user ID value", re.compile(
        r"\"(?:user_id|account_id|userId|accountId|grant_id|device_id|deviceId|session_id|sessionId)\" *: *\"?[0-9a-f]{4,}"),
     None),
]

# Files that must never be published, whatever they contain.
_FORBIDDEN_PATH = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:\.(?!example$)[^/]+)?|auth\.json|\.netrc|\.scrub-local\.txt"
    r"|id_(?:rsa|dsa|ecdsa|ed25519)|[^/]+\.(?:pem|key|p12|pfx))$"
    r"|(?:^|/)(?:\.devhome|\.internal|\.venv)/")


@dataclass
class Local:
    deny: list[tuple[int, re.Pattern[str]]] = field(default_factory=list)
    allow: list[re.Pattern[str]] = field(default_factory=list)


def load_local(path: Path | None) -> Local:
    local = Local()
    if path is None or not path.exists():
        return local
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        kind, sep, regex = line.partition(":")
        if not sep or kind.strip() not in {"deny", "allow"} or not regex.strip():
            raise RuntimeError(f"{path}:{number}: expected 'deny: <regex>' or 'allow: <regex>'")
        compiled = re.compile(regex.strip(), re.IGNORECASE)
        if kind.strip() == "deny":
            local.deny.append((number, compiled))
        else:
            local.allow.append(compiled)
    return local


def redact(text: str) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= 4 else text[:4] + "*" * min(len(text) - 4, 12)


class Scanner:
    def __init__(self, local: Local):
        self.local = local
        self.findings = 0

    def report(self, where: str, label: str, match: str) -> None:
        self.findings += 1
        print(f"{where}: {label}: {redact(match)}")

    def _masked(self, line: str) -> str:
        # Spans come from the original line, so allow patterns don't interact.
        chars = list(line)
        for allow in self.local.allow:
            for m in allow.finditer(line):
                chars[m.start():m.end()] = "\0" * (m.end() - m.start())
        return "".join(chars)

    def scan_text(self, name: str, text: str) -> None:
        for number, line in enumerate(text.splitlines(), 1):
            where = f"{name}:{number}"
            for label, pattern, allowed in PATTERNS:
                for m in pattern.finditer(line):
                    if allowed is None or not allowed(m.group()):
                        self.report(where, label, m.group())
            if self.local.deny:
                masked = self._masked(line)
                for index, pattern in self.local.deny:
                    for m in pattern.finditer(masked):
                        self.report(where, f"local deny line {index}", m.group())

    def scan_path(self, path: str) -> None:
        if _FORBIDDEN_PATH.search(path):
            self.report(path, "forbidden file", path)
        masked = self._masked(path)
        for index, pattern in self.local.deny:
            for m in pattern.finditer(masked):
                self.report(f"{path} (path)", f"local deny line {index}", m.group())

    def scan_blob(self, name: str, data: bytes) -> bool:
        """Scan bytes; return True when the content looked binary."""
        binary = b"\0" in data
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            binary, text = True, data.decode("latin-1")
        self.scan_text(name, text)
        return binary


def git(root: Path, *args: str, input: bytes | None = None) -> bytes:
    return subprocess.run(("git", "-C", str(root), *args), input=input, check=True,
                          stdout=subprocess.PIPE).stdout


def worktree_files(root: Path, skip: Path | None) -> list[str]:
    top = subprocess.run(("git", "-C", str(root), "rev-parse", "--show-toplevel"),
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    if top.returncode == 0 and Path(top.stdout.strip()).resolve() == root:
        out = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
        return sorted({p for p in out.decode().split("\0") if p})
    # Not a repository root: every file except .git and the local pattern file in use.
    files = []
    for base, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d != ".git"]
        files.extend(os.path.relpath(os.path.join(base, n), root).replace(os.sep, "/") for n in names
                     if skip is None or Path(base, n).resolve() != skip.resolve())
    return sorted(files)


def read_batch(root: Path, shas: list[str]) -> dict[str, tuple[str, bytes]]:
    """Read objects with one `git cat-file --batch`: {sha: (type, content)}."""
    out = git(root, "cat-file", "--batch", input="".join(s + "\n" for s in shas).encode())
    objects, pos = {}, 0
    while pos < len(out):
        end = out.index(b"\n", pos)
        header = out[pos:end].decode().split()
        if len(header) != 3:
            raise RuntimeError(f"git cat-file: unexpected header {header!r}")
        sha, kind, size = header[0], header[1], int(header[2])
        objects[sha] = (kind, out[end + 1:end + 1 + size])
        pos = end + 1 + size + 1
    if set(objects) != set(shas):
        raise RuntimeError("git cat-file returned a different object set")
    return objects


def scan_objects(root: Path, scanner: Scanner, entries: dict[str, set[str]]) -> tuple[int, list[str]]:
    """entries: {sha: {paths}} (an empty set for commits/tags)."""
    binaries = []
    objects = read_batch(root, sorted(entries))
    scanned = 0
    for sha, (kind, data) in sorted(objects.items()):
        paths = sorted(entries[sha])
        for path in paths:
            scanner.scan_path(path)
        if kind == "tree":
            continue
        label = f"{kind} {sha[:12]}" + (f" ({', '.join(paths)})" if paths else "")
        scanned += 1
        if scanner.scan_blob(label, data):
            binaries.append(label)
    return scanned, binaries


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Scan what would be published for private data and secrets.")
    parser.add_argument("dir", nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ref", action="append", default=[], metavar="REF")
    mode.add_argument("--tree", action="append", default=[], metavar="REF")
    parser.add_argument("--local", type=Path)
    parser.add_argument("--no-local", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.dir or Path(__file__).resolve().parent.parent).resolve()
    local_path = None if args.no_local else (args.local or root / ".scrub-local.txt")
    local = load_local(local_path)
    scanner = Scanner(local)
    local_note = (f"{len(local.deny)} local deny, {len(local.allow)} local allow from {local_path.name}"
                  if local_path is not None and local_path.exists() else "no local patterns")

    if args.ref or args.tree:
        entries: dict[str, set[str]] = {}
        if args.ref:
            out = git(root, "rev-list", "--objects", "--end-of-options", *args.ref).decode()
            for line in out.splitlines():
                sha, _, path = line.partition(" ")
                entries.setdefault(sha, set())
                if path:
                    entries[sha].add(path)
            what = f"objects reachable from {' '.join(args.ref)}"
        else:
            for ref in args.tree:
                out = git(root, "ls-tree", "-r", "-z", "--full-tree", "--end-of-options", ref).decode()
                for row in filter(None, out.split("\0")):
                    meta, path = row.split("\t", 1)
                    _, kind, sha = meta.split()
                    if kind == "commit":   # submodule: published as a pointer only
                        scanner.scan_path(path)
                        continue
                    entries.setdefault(sha, set()).add(path)
            what = f"blobs in the tree of {' '.join(args.tree)}"
        count, binaries = scan_objects(root, scanner, entries)
    else:
        files = worktree_files(root, local_path if local_path is not None and local_path.exists() else None)
        binaries, count = [], 0
        for rel in files:
            scanner.scan_path(rel)
            path = root / rel
            if path.is_symlink():
                data = os.readlink(path).encode()
            elif path.exists():
                data = path.read_bytes()
            else:   # tracked but deleted in the worktree: the index copy is what would publish
                data = git(root, "show", f":{rel}")
            count += 1
            if scanner.scan_blob(rel, data):
                binaries.append(rel)
        what = f"files in {root.name}"

    for name in binaries:
        print(f"note: scanned as bytes (binary): {name}", file=sys.stderr)
    patterns = f"{len(PATTERNS)} built-in patterns, {local_note}"
    if scanner.findings:
        print(f"check-public-tree: {scanner.findings} FINDINGS above ({count} {what}; {patterns})",
              file=sys.stderr)
        return 1
    print(f"check-public-tree: clean ({count} {what}; {patterns})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, subprocess.CalledProcessError, RuntimeError, re.error) as exc:
        print(f"check-public-tree: ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
