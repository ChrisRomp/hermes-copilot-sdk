"""Offline tests for scripts/check-public-tree.sh (scripts/check_public_tree.py).

Every sensitive-looking value is assembled at runtime, so this file stays clean
under the scanner it tests.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_public_tree.py"

AT = "@"
TOKEN = "gh" + "p_" + "A1b2" * 9
NAME = "Fixture" + "person"


def scan(*args, cwd=None):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=cwd,
                          capture_output=True, text=True)


def tree(tmp_path, files):
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)
    return tmp_path


def git(repo, *args):
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=fixture", "-c", f"user.email=fixture{AT}example.com",
                    "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", *args],
                   check=True, capture_output=True, env=env)


def test_repository_is_clean_without_local_patterns():
    """The CI configuration: the scanner scans the repo, including itself."""
    result = scan("--no-local", ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "clean" in result.stdout


@pytest.mark.parametrize(("label", "text"), [
    ("home path", "see /" + "Users/someone/project"),
    ("home path", "cd /" + "home/someone/project"),
    ("Windows home path", "C:" + "\\Users\\someone\\x"),
    ("private IPv4", "host 192." + "168.1.20"),
    ("private IPv4", "url http://10." + "0.0.5:8080/"),
    ("Tailscale/CGNAT IPv4", "peer 100." + "101.2.3"),
    ("private host name", "box.tail1234." + "ts.net"),
    ("private host name", "https://nas" + ".local/share"),
    ("private host name", "proxy.home" + ".lan:8443"),
    ("email address", "contact someone" + AT + "gmail.com"),
    ("GitHub token", "token " + TOKEN),
    ("GitHub token", "gh" + "r_" + "Z9y8" * 9),
    ("GitHub token", "github" + "_pat_" + "11AAAA" * 6),
    ("OAuth App client ID", "Ov23" + "li" + "a1B2c3D4e5F6g7"),
    ("API key", "s" + "k-" + "x" * 32),
    ("bearer credential", "Authorization: Bearer " + "abcDEF123" * 4),
    ("private key", "-----BEGIN " + "OPENSSH PRIVATE KEY-----"),
    (".env-style secret", "export COPILOT_" + "TOKEN=" + "abcdef123456"),
    ("Hermes session ID", "local-" + "0123456789abcdef0123"),
    ("Hermes session ID", "2026" + "1208_131928_5eb8e5"),
    ("UUID (session/device ID shape)", "12345678-" + "abcd-4abc-8abc-1234567890ab"),
    ("account/user ID value", '{"user_' + 'id": 4242}'),
])
def test_generic_patterns_flag_each_category(tmp_path, label, text):
    result = scan(tree(tmp_path, {"notes.md": f"line one\n{text}\n"}), "--no-local")
    assert result.returncode == 1
    assert f"notes.md:2: {label}:" in result.stdout


@pytest.mark.parametrize("text", [
    "https://github.com/owner/repo",
    "1234+someone" + AT + "users.noreply.github.com",
    "someone" + AT + "example.com",
    "https://github.com" + AT + "example.test/login",
    "git" + AT + "github.com:owner/repo.git",
    "GitHub <noreply" + AT + "github.com>",
    "/" + "Users/<name>/x and /" + "home/$USER/x",
    "COPILOT_" + "TOKEN=<token>",
    "self.local = args.internal",
    "ghu_fixture_native",
    "127.0.0.1 and 8.8.8.8",
])
def test_generic_patterns_allow_placeholders(tmp_path, text):
    result = scan(tree(tmp_path, {"notes.md": text + "\n"}), "--no-local")
    assert result.returncode == 0, result.stdout


def test_allowed_match_does_not_hide_another_match_on_the_same_line(tmp_path):
    line = f"me{AT}users.noreply.github.com and you{AT}gmail.com and /" + "Users/someone"
    result = scan(tree(tmp_path, {"a.md": line + "\n"}), "--no-local")
    assert result.returncode == 1
    findings = [row for row in result.stdout.splitlines() if row.startswith("a.md:1:")]
    assert len(findings) == 2
    assert any(f"email address: you{AT}*" in row for row in findings)
    assert any("home path:" in row for row in findings)


def test_findings_are_redacted(tmp_path):
    result = scan(tree(tmp_path, {"a.md": TOKEN + "\n"}), "--no-local")
    assert result.returncode == 1 and TOKEN not in result.stdout + result.stderr


def test_local_denylist_is_optional_and_masks_only_allowed_spans(tmp_path):
    root = tree(tmp_path, {
        "LICENSE": f"Copyright (c) 2026 {NAME}\n",
        "doc.md": f"by {NAME}, see https://github.com/{NAME}/repo\n",
    })
    # Known false negative: without the local list a personal name is invisible.
    assert scan(root).returncode == 0
    (root / ".scrub-local.txt").write_text(
        f"# private\ndeny: \\b{NAME}\\b\nallow: ^Copyright \\(c\\) \\d{{4}} {NAME}$\n"
        f"allow: github\\.com/{NAME}/repo\n")
    result = scan(root)
    assert result.returncode == 1
    assert result.stdout.splitlines()[0] == "doc.md:1: local deny line 2: Fixt" + "*" * 9
    assert len(result.stdout.splitlines()) == 1   # LICENSE and the URL are masked
    # Without patterns in use, an unignored local pattern file is itself a finding.
    for args in (("--no-local",), ("--local", root / "missing.txt")):
        other = scan(root, *args).stdout
        assert "forbidden file" in other and "doc.md" not in other


def test_local_denylist_flags_paths(tmp_path):
    root = tree(tmp_path, {f"notes/{NAME.lower()}.md": "x\n", ".scrub-local.txt": f"deny: {NAME}\n"})
    result = scan(root)
    assert result.returncode == 1 and "(path): local deny line 1" in result.stdout


def test_binary_files_are_scanned_and_listed(tmp_path):
    root = tree(tmp_path, {"blob.bin": b"\x00\xff\x10" + TOKEN.encode() + b"\x00"})
    result = scan(root, "--no-local")
    assert result.returncode == 1
    assert "blob.bin:1: GitHub token" in result.stdout
    assert "scanned as bytes (binary): blob.bin" in result.stderr


@pytest.mark.parametrize("name", [".env", "config/.env.local", "auth.json", "keys/deploy.pem", ".devhome/x.txt",
                                  ".internal/notes.md", ".scrub-local.txt"])
def test_forbidden_files(tmp_path, name):
    root = tree(tmp_path, {name: "deny: placeholder\n" if name.endswith("scrub-local.txt") else "x\n"})
    assert "forbidden file" in scan(root, "--no-local").stdout


def test_errors_fail_instead_of_passing(tmp_path):
    root = tree(tmp_path, {"a.md": "x\n", ".scrub-local.txt": "deny\n"})
    result = scan(root)
    assert result.returncode == 2 and "ERROR" in result.stderr
    (root / ".scrub-local.txt").write_text("deny: (unclosed\n")
    assert scan(root).returncode == 2
    (root / ".scrub-local.txt").unlink()
    secret = root / "unreadable.md"
    secret.write_text("x\n")
    secret.chmod(0)
    try:
        if os.access(secret, os.R_OK):
            pytest.skip("running with permission to read mode-000 files")
        assert scan(root).returncode == 2
    finally:
        secret.chmod(0o644)


def test_ref_scans_history_while_tree_scans_only_the_release_snapshot(tmp_path):
    root = tree(tmp_path, {"a.md": f"token {TOKEN}\n", ".gitignore": "ignored.txt\n", "ignored.txt": TOKEN})
    git(root, "init", "-q")
    git(root, "add", "a.md", ".gitignore")
    git(root, "commit", "-qm", "first")
    (root / "a.md").write_text("clean\n")
    git(root, "commit", "-qam", "second")

    assert scan(root, "--no-local").returncode == 0        # ignored files aren't published
    assert scan(root, "--no-local", "--tree", "HEAD").returncode == 0
    history = scan(root, "--no-local", "--ref", "HEAD")
    assert history.returncode == 1
    assert "(a.md):1: GitHub token" in history.stdout
    assert scan(root, "--no-local", "--ref", "does-not-exist").returncode == 2


def test_ref_scans_commit_metadata_with_local_allow(tmp_path):
    root = tree(tmp_path, {"a.md": "x\n"})
    git(root, "init", "-q")
    git(root, "add", "a.md")
    git(root, "commit", "-qm", f"thanks {NAME}")
    (root / ".scrub-local.txt").write_text(f"deny: {NAME}\n")
    result = scan(root, "--ref", "HEAD")
    assert result.returncode == 1 and "commit " in result.stdout
    assert scan(root, "--tree", "HEAD").returncode == 0


@pytest.mark.parametrize("text", [
    "author: Jane Q. Public",                          # names need the local list
    "ssh nas.my-home-domain.com",                   # host on a public TLD
    "R0hQX0FB" + "QUFBQUFBQUFB",                      # encoded or split secrets
    "token = 'gh' + 'p_" + "A1b2" * 9 + "'",
])
def test_known_false_negatives(tmp_path, text):
    """A clean run is not proof of absence: these are expected to pass."""
    result = scan(tree(tmp_path, {"a.md": text + "\n"}), "--no-local")
    assert result.returncode == 0, result.stdout


def test_shell_wrapper_forwards_arguments(tmp_path):
    root = tree(tmp_path, {"a.md": "/" + "home/someone/x\n"})
    result = subprocess.run(["bash", str(ROOT / "scripts" / "check-public-tree.sh"), "--no-local", str(root)],
                            capture_output=True, text=True)
    assert result.returncode == 1 and "home path" in result.stdout
