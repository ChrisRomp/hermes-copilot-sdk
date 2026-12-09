#!/usr/bin/env bash
# Dev harness against a Hermes v0.23.2 source checkout (set HERMES_CHECKOUT).
# No service or profile install; live modes are opt-in and may incur charges.
set +x
set -euo pipefail
umask 077

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
user_home=$HOME
pinned=${HERMES_CHECKOUT:-${HERMES_PINNED_CHECKOUT:-}}
dev="$repo/.devhome"
venv="$dev/venv"
python="$venv/bin/python"

usage() {
    printf '%s\n' 'Usage: scripts/dev-harness.sh COMMAND' \
        '  setup                      Install isolated deps and link the working tree (may download packages)' \
        '  test [PYTEST_ARGS...]      Run pytest without credentials or network (macOS)' \
        '  check                      Verify provider discovery without authentication or inference' \
        '  cli --help | cli chat --help   Show the pinned Hermes CLI help (never launch chat)' \
        '  native add|status|logout|model  Use native auth/model setup in .devhome (add/model may contact GitHub)' \
        '  chat MODEL PROMPT          LIVE: hermes chat with an isolated temporary gateway' \
        '  chat-tools MODEL [deny]    LIVE: echo/read_file smoke, or deny a benign echo' \
        '                             Requires COPILOT_SDK_LIVE=1 (gpt-5.6-luna or fusion)' \
        '  chat-compress MODEL        LIVE: ten-read tool loop with a 15K compression trigger;' \
        '                             checks mid-turn compression, an SDK summary and completion' \
        '  agent MODEL PROMPT         LIVE: one tool-free AIAgent turn; no gateway' \
        '  usage                      LIVE: run Hermes /usage without an inference turn or gateway' \
        '  live [max-variant]         LIVE: run fixed/Fusion pytest or only the second Max probe' \
        '  live fusion-staged         LIVE: Fusion tool pause, compression-style history rewrite, staged' \
        '                             commit (up to 3 billable fusion-max attempts);' \
        '                             COPILOT_SDK_CAPTURE=FILE writes a redacted event projection' \
        'Settings: HERMES_CHECKOUT (required): path to a NousResearch/hermes-agent checkout at v0.23.2,' \
        '          e.g. git clone --depth 1 --branch v0.23.2 https://github.com/NousResearch/hermes-agent' \
        '          HERMES_DEV_PYTHON (default: 3.14). HERMES_SKIP_TAG_CHECK=1 allows other tags.' \
        '          Live modes: COPILOT_SDK_DEV_TOKEN (else `gh auth token`) is handed to a throwaway' \
        '          home as COPILOT_GITHUB_TOKEN with copilot_sdk.allow_headless_token: true.'
}
die() { printf '%s\n' "$*" >&2; exit 1; }
not_link() { [[ ! -L "$1" ]] || die "Refusing symlink: $1"; }

link_plugin() {
    local dest="$1/plugins/copilot-sdk" entry
    not_link "$1/plugins"
    not_link "$dest"
    mkdir -p "$dest"
    # Refresh only links this harness owns, including those from the old layout.
    for entry in plugin.yaml __init__.py copilot_sdk; do
        [[ -e "$repo/plugin/$entry" ]] || die "Missing working-tree plugin entry: $entry"
        if [[ -L "$dest/$entry" ]]; then
            case $(readlink "$dest/$entry") in
                "$repo/plugin/$entry") continue ;;
                "$repo/$entry") unlink "$dest/$entry" ;;
            esac
        fi
        [[ ! -e "$dest/$entry" && ! -L "$dest/$entry" ]] || die "Will not replace $dest/$entry"
        ln -s "$repo/plugin/$entry" "$dest/$entry"
    done
}

mode=${1:-help}
case "$mode" in
    help|-h|--help) usage; exit 0 ;;
    setup|check|test|cli|native|chat|chat-tools|chat-compress|agent|live|usage) shift ;;
    *) usage >&2; exit 2 ;;
esac
case "$mode" in
    setup|check|usage) [[ $# == 0 ]] || die "$mode takes no arguments" ;;
    live) [[ $# == 0 || ( $# == 1 && "$1" =~ ^(max-variant|fusion-staged)$ ) ]] \
              || die 'Usage: scripts/dev-harness.sh live [max-variant|fusion-staged]' ;;
    cli)
        if ! [[ $# == 1 && "$1" == --help || $# == 2 && "$1" == chat && "$2" == --help ]]; then
            die 'Only CLI help is exposed; use chat for the isolated live turn'
        fi
        ;;
    native)
        [[ $# == 1 && "$1" =~ ^(add|status|logout|model)$ ]] || die 'Usage: scripts/dev-harness.sh native add|status|logout|model'
        ;;
    chat|agent)
        if [[ "$*" == --help ]]; then usage; exit 0; fi
        [[ $# == 2 && -n "$1" && -n "$2" ]] || die 'Usage: scripts/dev-harness.sh chat MODEL PROMPT'
        ;;
    chat-tools)
        if [[ "$*" == --help ]]; then usage; exit 0; fi
        [[ $# -ge 1 && $# -le 2 && "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9._/-]*$ && ${2-deny} == deny ]] \
            || die 'Usage: scripts/dev-harness.sh chat-tools MODEL [deny]'
        [[ ${COPILOT_SDK_LIVE:-} == 1 ]] || die 'Set COPILOT_SDK_LIVE=1 to allow live test charges'
        ;;
    chat-compress)
        [[ $# == 1 && "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9._/-]*$ ]] || die 'Usage: scripts/dev-harness.sh chat-compress MODEL'
        [[ ${COPILOT_SDK_LIVE:-} == 1 ]] || die 'Set COPILOT_SDK_LIVE=1 to allow live test charges'
        ;;
esac
[[ -n "$pinned" ]] || die 'Set HERMES_CHECKOUT to a hermes-agent source checkout at tag v0.23.2 (see scripts/dev-harness.sh --help)'
pinned=$(cd -- "$pinned" && pwd -P) || die "HERMES_CHECKOUT not found: $pinned"
[[ -f "$pinned/hermes_cli/main.py" && -f "$pinned/uv.lock" ]] || die 'HERMES_CHECKOUT is not a Hermes source checkout with uv.lock'
if [[ ${HERMES_SKIP_TAG_CHECK:-} != 1 ]]; then
    [[ $(git -C "$pinned" describe --tags --exact-match HEAD 2>/dev/null) == v0.23.2 ]] \
        || die 'HERMES_CHECKOUT must be at tag v0.23.2 (or set HERMES_SKIP_TAG_CHECK=1)'
fi
cd -- "$repo"
for path in "$dev" "$venv" "$dev/home" "$dev/tmp" "$dev/uv-cache" "$dev/plugins" "$dev/test-home"; do
    not_link "$path"
done
mkdir -p "$dev/home" "$dev/tmp" "$dev/test-home"

# Sandbox the pinned code's startup/recovery paths. The read-only exceptions are
# *denials* of writes, not a permission to use the normal Hermes home as state.
# Offline commands also deny network access to subprocesses, not just Python.
protected() {
    local offline=$1 profile
    shift
    if [[ ! -x /usr/bin/sandbox-exec ]]; then
        # Outside macOS only the offline suite runs, without the write/network sandbox.
        [[ "$mode" == test || "$mode" == check || "$mode" == setup ]] || die 'Live modes require macOS sandbox-exec'
        "$@"; return
    fi
    profile='(version 1) (allow default) (deny file-write* (subpath (param "PINNED")) (subpath (param "USER_HERMES")))'
    if [[ "$offline" == yes ]]; then profile+=' (deny network*)'; fi
    /usr/bin/sandbox-exec -D "PINNED=$pinned" -D "USER_HERMES=$user_home/.hermes" -p "$profile" "$@"
}

# Start clean: no inherited provider keys, gateway addresses, profiles, Python
# paths, or real HOME. Only the live gh auth helper receives the real gh home.
clean_env=(/usr/bin/env -i "HOME=$dev/home" "PATH=$venv/bin:$PATH" "TMPDIR=$dev/tmp"
    "UV_CACHE_DIR=$dev/uv-cache" UV_NO_PROGRESS=1
    PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "PYTHONPATH=$pinned:$repo/plugin:$repo"
    HERMES_DISABLE_LAZY_INSTALLS=1 DO_NOT_TRACK=1 GH_TELEMETRY=false)

if [[ "$mode" == setup ]]; then
    uv=$(command -v uv) || die 'uv is required'
    if [[ ! -x "$python" ]]; then
        protected no "${clean_env[@]}" "$uv" --no-config --no-python-downloads venv \
            --python "${HERMES_DEV_PYTHON:-3.14}" "$venv"
    fi
    # Export the exact upstream resolution without building/installing Hermes.
    # Browser tooling is out of scope: browser-harness's Pillow pin conflicts
    # with the upstream lock's Pillow override.
    # Hermes gates every dep on Python >= 3.14; the filter drops that gate so
    # HERMES_DEV_PYTHON=3.11 gets the same pins (same step as CI).
    export_file=$(mktemp "$dev/tmp/hermes-export.XXXXXX")
    requirements=$(mktemp "$dev/tmp/hermes-requirements.XXXXXX")
    trap 'rm -f -- "$export_file" "$requirements"' EXIT
    protected yes "${clean_env[@]}" "$uv" --no-config export --project "$pinned" \
        --frozen --no-dev --no-emit-local --no-hashes --prune browser-harness > "$export_file"
    "$repo/scripts/ungate-hermes-requirements.sh" < "$export_file" > "$requirements"
    protected no "${clean_env[@]}" "$uv" --no-config pip install --python "$python" --exact \
        -r "$requirements" 'microsoft-copilot-sdk==2.0.9' pytest pytest-asyncio
    protected yes "${clean_env[@]}" "$python" -c 'import openai, ruamel.yaml, pydantic, httpx, copilot'

    link_plugin "$dev"
    printf 'Harness ready: %s\n' "$dev"
    exit 0
fi

[[ -x "$python" ]] || die 'Run scripts/dev-harness.sh setup first'
if [[ "$mode" == test ]]; then
    protected yes "${clean_env[@]}" "HERMES_HOME=$dev/test-home" UV_OFFLINE=1 "$python" -m pytest "$@"
    exit $?
fi

if [[ "$mode" == cli ]]; then
    protected yes "${clean_env[@]}" "HERMES_HOME=$dev" "$python" -m hermes_cli.main "$@"
    exit $?
fi

link_plugin "$dev"
if [[ "$mode" == native ]]; then
    offline=yes
    native_args=(auth "$1" copilot-sdk)
    case "$1" in
        add) offline=no ;;
        model) offline=no; native_args=(model) ;;
    esac
    protected "$offline" "${clean_env[@]}" "HERMES_HOME=$dev" \
        "COPILOT_SDK_OAUTH_CLIENT_ID=${COPILOT_SDK_OAUTH_CLIENT_ID:-}" \
        "$python" -m hermes_cli.main "${native_args[@]}"
    exit $?
fi
if [[ "$mode" == check ]]; then
    protected yes "${clean_env[@]}" "HERMES_HOME=$dev" "$python" -c '
import sys
from importlib.metadata import version
from providers import get_provider_profile
from providers.base import ProviderProfile
assert version("microsoft-copilot-sdk") == "2.0.9"
profile = get_provider_profile("copilot-sdk")
assert profile is not None, "copilot-sdk did not register"
assert type(profile).fetch_account_usage is not ProviderProfile.fetch_account_usage
assert "copilot" not in sys.modules, "discovery unexpectedly imported the SDK"
print("copilot-sdk registered; microsoft-copilot-sdk 2.0.9")'
    exit $?
fi

# Use a fresh Hermes home per turn, so even a changed .devhome/config.yaml or
# .env cannot introduce fallbacks, plugins, MCP, or extra provider credentials.
run_home=$(mktemp -d "$dev/turn.XXXXXX")
link_plugin "$run_home"
printf '%s\n' \
    'model:' '  provider: copilot-sdk' \
    'fallback_providers: []' 'fallback_model: null' \
    'agent:' '  api_max_retries: 1' '  auto_recovery_cycles: 0' '  environment_probe: false' \
    'display:' '  tool_progress: "off"' '  show_reasoning: false' \
    'platform_toolsets:' '  cli: []' 'mcp_servers: {}' \
    'memory:' '  memory_enabled: false' '  user_profile_enabled: false' \
    'curator:' '  enabled: false' \
    'kanban:' '  dispatch_in_gateway: false' \
    'auxiliary:' '  title_generation:' '    enabled: false' \
    'copilot_sdk:' '  allow_headless_token: true' \
    > "$run_home/config.yaml"
if [[ "$mode" == chat-compress ]]; then
    # Force an early, mid-turn compression: a 15K trigger with a short protected
    # tail. Summaries use the main route, i.e. this plugin's auxiliary path.
    printf '%s\n' 'compression:' '  enabled: true' '  threshold_tokens: 15000' \
        '  protect_first_n: 1' '  protect_last_n: 2' >> "$run_home/config.yaml"
else
    printf '%s\n' 'compression:' '  enabled: false' >> "$run_home/config.yaml"
fi

if [[ "$mode" == chat-tools || "$mode" == chat-compress ]]; then
    # Keep the real Hermes handlers and approval gate. Allow only the exact
    # safe fixture operations, rather than trusting the model to follow a prompt.
    smoke="$run_home/plugins/m4-smoke"
    mkdir -p "$smoke" "$run_home/work"
    printf '%s\n' 'name: m4-smoke' 'version: 0.1.0' 'description: Isolated fixture allowlist' > "$smoke/plugin.yaml"
    printf '%s\n' 'plugins:' '  enabled: [m4-smoke]' \
        'gateway:' '  standalone: true' \
        'approvals:' '  mode: manual' '  single_query_mode: deny' '  unattended_mode: deny' '  timeout: 5' \
        >> "$run_home/config.yaml"
    if [[ ${2:-} == deny ]]; then : > "$run_home/work/deny"; fi
    if [[ "$mode" == chat-compress ]]; then : > "$run_home/work/compress"; fi
    /bin/cat > "$smoke/__init__.py" <<'PY'
from hermes_constants import get_hermes_home

work = get_hermes_home() / "work"
deny = (work / "deny").exists()
parts = {str(work / f"part-{n}.txt") for n in range(1, 11)} if (work / "compress").exists() else set()

def allow_fixture(tool_name, args, **kwargs):
    if tool_name == "read_file" and set(args) == {"path"} and args["path"] in parts:
        return None
    if tool_name == "terminal" and args == {"command": "echo M4-ECHO-OK"}:
        if deny:
            return {"action": "approve", "message": "M4 benign echo approval probe"}
        return None
    if not deny and tool_name == "read_file" and args == {"path": str(work / "fixture.txt")}:
        return None
    return {"action": "block", "message": "Outside M4 fixture allowlist; use the exact requested arguments"}

def register(ctx):
    ctx.register_hook("pre_tool_call", allow_fixture)
PY
    # Fail before starting a billable turn if the pinned core cannot load the guard.
    protected yes "${clean_env[@]}" "HERMES_HOME=$run_home" "$python" - <<'PY'
from hermes_constants import get_hermes_home
from hermes_cli.plugins import get_pre_tool_call_directive

work = get_hermes_home() / "work"
deny = (work / "deny").exists()
probes = [
    ("terminal", {"command": "echo M4-ECHO-OK"}, "approve" if deny else None),
    ("terminal", {"command": "echo outside-fixture"}, "block"),
    ("terminal", {"command": "echo M4-ECHO-OK", "background": True}, "block"),
    ("read_file", {"path": str(work / "fixture.txt")}, "block" if deny else None),
    ("read_file", {"path": str(work / "outside-fixture.txt")}, "block"),
    ("write_file", {}, "block"),
]
if any(get_pre_tool_call_directive(name, args)[0] != want for name, args, want in probes):
    raise SystemExit("M4 fixture allowlist not active; no live turn sent")
PY
fi

# Pass optional explicit credentials over an inherited descriptor, not argv.
# COPILOT_SDK_DEV_TOKEN is this harness's input only: the plugin never reads it.
# The live turn uses the supported headless path (COPILOT_GITHUB_TOKEN plus the
# allow_headless_token opt-in written to the throwaway config above).
protected no "${clean_env[@]}" "HERMES_HOME=$run_home" "HARNESS_MODE=$mode" \
    "COPILOT_SDK_LIVE=${COPILOT_SDK_LIVE:-}" "COPILOT_SDK_CAPTURE=${COPILOT_SDK_CAPTURE:-}" \
    "COPILOT_SDK_LIVE_FUSION_MODEL=${COPILOT_SDK_LIVE_FUSION_MODEL:-}" \
    "COPILOT_SDK_LIVE_ATTEMPTS=${COPILOT_SDK_LIVE_ATTEMPTS:-}" \
    "HARNESS_GH_HOME=$user_home" "HARNESS_GH_CONFIG=${GH_CONFIG_DIR:-${XDG_CONFIG_HOME:-$user_home/.config}/gh}" \
    "$python" - "$@" 3<<<"${COPILOT_SDK_DEV_TOKEN:-}" <<'PY'
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from providers import get_provider_profile
from providers.base import ProviderProfile

provider = "copilot-sdk"
mode = os.environ.pop("HARNESS_MODE")
profile = get_provider_profile(provider)
if profile is None or type(profile).create_client is ProviderProfile.create_client:
    raise SystemExit("Copilot SDK client hook is not registered")

gh_home = os.environ.pop("HARNESS_GH_HOME")
gh_config = os.environ.pop("HARNESS_GH_CONFIG")
gh_env = {**os.environ, "HOME": gh_home, "GH_CONFIG_DIR": gh_config, "GH_PROMPT_DISABLED": "1"}
with os.fdopen(3) as credential:
    token = credential.read().strip()
if mode == "live" and os.environ.get("COPILOT_SDK_LIVE") != "1":
    raise SystemExit("Set COPILOT_SDK_LIVE=1 to allow live test charges")
if not token:
    try:
        gh = subprocess.run(["gh", "auth", "token", "--hostname", "github.com"],
                            env=gh_env, capture_output=True, text=True, timeout=10, check=True)
        token = gh.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        raise SystemExit("Could not read the github.com token from the real gh login") from None
if not token:
    raise SystemExit("The github.com gh login returned no token")
os.environ["COPILOT_GITHUB_TOKEN"] = token
if mode == "live":
    if sys.argv[1:] == ["fusion-staged"]:
        os.execv(sys.executable, [sys.executable, "-m", "pytest", "-qs", "tests/test_live_fusion_staged.py"])
    selector = ["-k", "max-variant"] if sys.argv[1:] == ["max-variant"] else ["-k", "not max-variant"]
    os.execv(sys.executable, [sys.executable, "-m", "pytest", "-qs", "tests/test_live.py", *selector])
if mode == "usage":
    from contextlib import redirect_stdout
    from io import StringIO
    from cli import HermesCLI
    from hermes_cli.runtime_provider import resolve_runtime_provider

    model = "gpt-5.6-luna"
    route = resolve_runtime_provider(requested=provider, target_model=model)
    if route.get("provider") != provider or route.get("base_url") != "copilot-sdk://runtime":
        raise SystemExit("Unexpected Hermes route; no quota request sent")
    cli = HermesCLI(model=model, provider=provider, toolsets=[], api_key=route["api_key"],
                    base_url=route["base_url"], ignore_rules=True)
    cli._slash_metrics_surface = None
    output = StringIO()
    with redirect_stdout(output):
        cli.process_command("/usage")
    rendered = output.getvalue().strip("\n").replace(token, "[redacted]")
    if "Provider: copilot-sdk" not in rendered or "Chat:" not in rendered:
        raise SystemExit("Expected the live Copilot quota block: " + rendered)
    path = Path(os.environ["HERMES_HOME"]) / "slash-usage.txt"
    path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    print(f"Captured {path}", file=sys.stderr)
    raise SystemExit(0)
model = sys.argv[1]
if mode in {"chat", "chat-tools", "chat-compress"}:
    import sqlite3
    import time
    from uuid import uuid4
    from hermes_cli.gateway_runtime import control_home_for, discover_gateway_endpoint

    home = Path(os.environ["HERMES_HOME"])
    cli = [sys.executable, "-m", "hermes_cli.main"]
    tools_smoke = mode in {"chat-tools", "chat-compress"}
    compress = mode == "chat-compress"
    deny = tools_smoke and sys.argv[2:] == ["deny"]
    extra = []
    if tools_smoke:
        work = home / "work"
        fixture = work / "fixture.txt"
        marker = f"M4-FILE-{uuid4().hex[:12]}"
        fixture.write_text(marker + "\n", encoding="utf-8")
        expected = {"terminal": {"command": "echo M4-ECHO-OK"}}
        if compress:
            # Ten ~1K-token files: the 15K trigger fires after a hand-back,
            # while the SDK turn is paused with executed results ready.
            markers = {}
            for n in range(1, 11):
                markers[n] = f"PART{n}-{uuid4().hex[:10]}"
                filler = "\n".join(f"line {i:04d} " + uuid4().hex * 2 for i in range(55))
                (work / f"part-{n}.txt").write_text(f"{filler}\nMARKER: {markers[n]}\n", encoding="utf-8")
            reads = {f"read_file#{n}": {"path": str(work / f"part-{n}.txt")} for n in range(1, 11)}
        prompt = f'Call terminal exactly once with {json.dumps(expected["terminal"])} and no other arguments.'
        if compress:
            expected = reads
            prompt = ("Read ten files with read_file, strictly one call per step and in order, waiting for each "
                      "result before the next: " + ", ".join(v["path"] for v in expected.values()) +
                      ". Use only the path argument. Each ends with a MARKER line. After all ten reads, reply "
                      "with the ten MARKER values, one per line, and nothing else.")
        elif deny:
            prompt += " Approval will be denied; report the denial and do not try again or call any other tool."
        else:
            expected["read_file"] = {"path": str(fixture)}
            prompt += (f' Then call read_file exactly once with {json.dumps(expected["read_file"])}'
                       " and no other arguments. Reply with the echo output and the fixture value verbatim.")
        extra = ["--cli", "--oneshot", "--ignore-rules", "--in", str(work),
                 "--toolsets", "file" if compress else "terminal" if deny else "terminal,file",
                 "--max-turns", "24" if compress else "5", "--run-budget", "300" if compress else "120"]
    else:
        prompt = sys.argv[2]
    gateway_log = home / "gateway-console.log"
    print(f"Isolated run: {home}", file=sys.stderr)
    with gateway_log.open("wb") as log:
        gateway = subprocess.Popen(cli + ["gateway", "run", "--no-supervise", "--quiet"],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 60
        while gateway.poll() is None and time.monotonic() < deadline:
            discovery = discover_gateway_endpoint(home)
            if discovery.state == "ready":
                if control_home_for(home, discovery.endpoint).resolve() != home.resolve():
                    raise SystemExit("Gateway is not owned by this run home; refusing to attach")
                break
            time.sleep(0.15)
        else:
            raise SystemExit(f"Isolated gateway did not start; see {gateway_log}")
        chat = subprocess.run(cli + ["chat", "--provider", provider, "--model", model,
                                     "--query", prompt, *extra],
                              stdin=subprocess.DEVNULL if tools_smoke else None, timeout=420 if compress else 240)
        with sqlite3.connect(f"{(home / 'state.db').as_uri()}?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("""SELECT id AS session_id, model, billing_provider, tool_call_count,
                                       input_tokens, output_tokens, estimated_cost_usd, actual_cost_usd,
                                       cost_status, cost_source FROM sessions
                                 WHERE billing_provider = ? AND model = ? AND output_tokens > 0""",
                              (provider, model)).fetchall()
            if chat.returncode or len(rows) != 1:
                raise SystemExit(f"Expected one persisted Copilot SDK session; CLI exit={chat.returncode}, matches={len(rows)}")
            usage = dict(rows[0])
            if tools_smoke:
                messages = db.execute("""SELECT role, content, tool_call_id, tool_name, tool_calls
                                         FROM messages WHERE session_id = ? AND active = 1 ORDER BY id""",
                                      (usage["session_id"],)).fetchall()
                calls = [call for row in messages if row["role"] == "assistant" and row["tool_calls"]
                         for call in json.loads(row["tool_calls"])]
                replies = [row for row in messages if row["role"] == "tool"]
                verified = {}
                if compress:
                    # Compression replaces early rows, so check the reads that
                    # survive, plus the final markers and the logs below.
                    paths = {v["path"]: k for k, v in expected.items()}
                    for call in calls:
                        args = json.loads(call["function"]["arguments"])
                        name = paths.get(args.get("path")) if call["function"]["name"] == "read_file" else None
                        matched = [r for r in replies if r["tool_call_id"] == call["id"]]
                        result = json.loads(matched[0]["content"]) if len(matched) == 1 else {}
                        verified[name or call["function"]["name"]] = bool(
                            name and set(args) == {"path"}
                            and markers[int(name.split("#")[1])] in (result.get("content") or ""))
                for call in (() if compress else calls):
                    fn = call["function"]
                    name = fn["name"]
                    args_match = name in expected and json.loads(fn["arguments"]) == expected[name]
                    matched = [row for row in replies if row["tool_call_id"] == call["id"] and row["tool_name"] == name]
                    result = json.loads(matched[0]["content"]) if len(matched) == 1 else {}
                    if name == "terminal" and deny:
                        text = str(result.get("error", "")).lower()
                        ok = "m4 benign echo approval probe" in text and any(
                            word in text for word in ("denied", "blocked", "timed out"))
                        ok = ok and result.get("exit_code") != 0 and not result.get("output")
                    elif name == "terminal":
                        ok = result.get("exit_code") == 0 and (result.get("output") or "").strip() == "M4-ECHO-OK"
                    else:
                        ok = not result.get("error") and marker in (result.get("content") or "")
                    verified[name] = args_match and ok
                final = messages[-1]["content"] if messages and messages[-1]["role"] == "assistant" else ""
                if compress:
                    log_text = "\n".join(p.read_text(errors="replace") for p in (home / "logs").glob("*.log"))
                    usage.update(
                        compressions=log_text.count("context compression done"),
                        summary_failures=log_text.count("Failed to generate context summary"),
                        summary_on_copilot_sdk="Auxiliary compression: using copilot-sdk" in log_text,
                        handback_errors=log_text.count("do not match a live SDK pause"),
                        rebuilt_after_compression=log_text.count("rebuilding the session with the executed results"),
                        final_markers=[n for n, m in markers.items() if m in final],
                        verified_tools=verified, scenario="compress",
                        transcript_verified=all(verified.values()) and bool(final),
                    )
                else:
                    usage.update(scenario="deny" if deny else "echo-and-read", verified_tools=verified,
                                 transcript_verified=(len(calls) == len({call["id"] for call in calls})
                                     == len(replies) == len(expected) and set(verified) == set(expected)
                                     and all(verified.values()) and bool(final)
                                     and (deny or (marker in final and "M4-ECHO-OK" in final))))
        report = home / "usage.json"
        report.write_text(json.dumps(usage, indent=2) + "\n", encoding="utf-8")
        print(f"Usage: {report}", file=sys.stderr)
        amount = usage["estimated_cost_usd"]
        if ((usage["cost_status"], usage["cost_source"]) != ("actual", "provider_cost_api")
                or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount < 0):
            raise SystemExit("CLI turn did not verify provider-reported cost; inspect usage.json")
        if compress:
            if not (usage["compressions"] >= 1 and usage["summary_failures"] == 0 and usage["handback_errors"] == 0
                    and usage["summary_on_copilot_sdk"] and usage["transcript_verified"]
                    and 10 in usage["final_markers"]):
                raise SystemExit("Compression run did not complete cleanly; inspect usage.json and logs/")
        elif tools_smoke:
            if not usage["transcript_verified"] or usage["tool_call_count"] != len(expected):
                raise SystemExit("CLI tool transcript did not match the expected fixture outcomes; inspect usage.json")
        elif usage["tool_call_count"] != 0:
            raise SystemExit("Expected a tool-free CLI turn")
    finally:
        # Stop only the specific process this harness created, not a service or
        # an arbitrary PID obtained from a profile lock.
        gateway.terminate()
        try:
            gateway.wait(timeout=20)
        except subprocess.TimeoutExpired:
            gateway.kill()
            gateway.wait()
    raise SystemExit(0)

prompt = sys.argv[2]

# Deny accidental auxiliary model calls even if a new core path ignores config.
# This is an in-process guard only; it does not alter the pinned checkout.
from agent import auxiliary_client
aux_attempts = []

def no_aux(*args, **kwargs):
    aux_attempts.append(True)
    raise RuntimeError("Auxiliary inference is disabled in the M2 harness")

async def no_async_aux(*args, **kwargs):
    return no_aux(*args, **kwargs)

auxiliary_client.call_llm = no_aux
auxiliary_client.async_call_llm = no_async_aux

from agent.ssl_verify import install_truststore
from hermes_cli.runtime_provider import resolve_runtime_provider
from hermes_state import SessionDB
from run_agent import AIAgent

install_truststore()
runtime = resolve_runtime_provider(requested=provider, target_model=model)
if (runtime.get("provider") != provider or runtime.get("base_url") != "copilot-sdk://runtime"
        or runtime.get("api_mode") != "chat_completions"):
    raise SystemExit("Hermes resolved an unexpected route; no turn sent")
db = SessionDB()
try:
    agent = AIAgent(
        provider=provider, requested_provider=provider, model=model,
        api_key=runtime.get("api_key"), base_url=runtime.get("base_url"),
        api_mode=runtime.get("api_mode"), platform="cli", session_db=db,
        enabled_toolsets=[], fallback_model=[], max_iterations=1,
        run_budget_seconds=120, skip_context_files=True, skip_memory=True,
        skip_background_review=True, quiet_mode=True,
    )
    try:
        if agent.provider != provider or agent.tools or agent._fallback_chain:
            raise SystemExit("Unexpected route, fallback, or tool surface; no turn sent")
        result = agent.run_conversation(prompt)
        session_id = agent.session_id
    finally:
        agent.close()
    row = db.get_session(session_id) or {}
    usage = {key: row.get(key) for key in (
        "model", "billing_provider", "tool_call_count", "input_tokens", "output_tokens",
        "estimated_cost_usd", "actual_cost_usd", "cost_status", "cost_source",
    )}
    usage.update(session_id=session_id, api_calls=result.get("api_calls"), auxiliary_attempts=len(aux_attempts),
                 turn_exit_reason=result.get("turn_exit_reason"))
    report = Path(os.environ["HERMES_HOME"]) / "usage.json"
    report.write_text(json.dumps(usage, indent=2) + "\n", encoding="utf-8")
    print(f"Usage: {report}", file=sys.stderr)
    if (not result.get("completed") or result.get("failed") or aux_attempts
            or usage["billing_provider"] != provider or usage["tool_call_count"] != 0
            or usage["api_calls"] != 1):
        raise SystemExit("Turn failed or violated the M2 smoke-test conditions; inspect usage.json")
    response = result.get("final_response")
    if not response:
        raise SystemExit("Turn returned no text")
    print(response.replace(token, "[REDACTED]"))
    amount = usage["estimated_cost_usd"]
    if (usage["cost_status"] != "actual" or usage["cost_source"] != "provider_cost_api"
            or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount < 0):
        raise SystemExit("Provider-reported cost was not verified; inspect usage.json")
finally:
    db.close()
PY
