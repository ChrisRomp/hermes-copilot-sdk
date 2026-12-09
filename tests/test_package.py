"""Guard the boundary between the installable plugin and the development checkout."""
from pathlib import Path
import shutil
import subprocess

from tools.plugin_guard import scan_plugin


REPO = Path(__file__).resolve().parents[1]


def test_shipped_tree_passes_install_scan(tmp_path):
    # A Git install ships tracked files, not local bytecode or editor state.
    source = REPO / "plugin"
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "."], cwd=source)
    for name in tracked.decode().split("\0"):
        if name:
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target, follow_symlinks=False)
    assert {p.name for p in tmp_path.iterdir()} == {"plugin.yaml", "__init__.py", "copilot_sdk"}
    result = scan_plugin(tmp_path)
    assert result.verdict == "safe", result.findings
