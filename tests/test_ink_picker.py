"""Provider-step regression through the standalone Ink model.options RPC."""

import importlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def _exercise(discoverable):
    slug = "copilot-sdk"
    import providers
    from hermes_cli import auth, model_switch
    from tui_gateway import server

    profile = providers.get_provider_profile(slug)
    assert (profile is not None) is discoverable
    assert (slug in auth.PROVIDER_REGISTRY) is discoverable
    assert providers.plugin_load_error(slug) == ""

    calls = []
    if profile is not None:
        module = importlib.import_module(type(profile).__module__)
        normalize_catalog = importlib.import_module("..catalog", module.__name__).normalize_catalog
        data = normalize_catalog({
            "models": [{"id": "auto"}, {"id": "gpt-5.6-luna"}],
            "auto": {"defaultTier": "standard", "tiers": [
                {"id": tier, "fusionTier": tier, "status": {"enabled": True}}
                for tier in ("standard", "high", "max", "future")
            ]},
        })

        def load(*_, **__):  # substitute only the SDK catalog input
            calls.append(True)
            return data

        setattr(module, "_load_catalog", load)

    listed = []
    original = model_switch.list_authenticated_providers

    def trace(**kwargs):
        result = original(**kwargs)
        listed.append((kwargs["refresh"], kwargs["non_blocking_catalogs"],
                       kwargs["for_picker"], slug in {row["slug"] for row in result}))
        return result

    model_switch.list_authenticated_providers = trace
    # Use a session whose current model differs from the disk config.
    sid = "ink-picker-fixture"
    getattr(server, "_sessions")[sid] = {"agent": SimpleNamespace(
        provider="openrouter", model="current-session-model", base_url="")}
    handle = getattr(server, "handle_request")
    caps = {}
    for refresh in (True, False):
        params = {"session_id": sid, "include_unconfigured": True}
        if refresh:
            params["refresh"] = True
        response = handle({"jsonrpc": "2.0", "id": 1, "method": "model.options", "params": params})
        assert "error" not in response, response.get("error")
        assert response["result"]["model"] == "current-session-model"
        rows = {row["slug"]: row for row in response["result"]["providers"]}
        if discoverable:
            assert rows[slug]["authenticated"] is True
            assert rows[slug]["models"] == ["fusion", "fusion-high", "fusion-max",
                                            "fusion-future", "gpt-5.6-luna"]
            caps = rows[slug]["capabilities"]
            for model in rows[slug]["models"]:
                assert caps[model]["reasoning"] is (model == "gpt-5.6-luna")
        else:
            assert slug not in rows  # refresh cannot restore a missing registration
    assert listed == [(True, False, True, discoverable), (False, True, True, discoverable)]
    assert calls == ([True] if discoverable else [])
    if discoverable:
        response = handle({"jsonrpc": "2.0", "id": 2, "method": "model.options",
                           "params": {"explicit_only": True}})
        sdk = next(row for row in response["result"]["providers"] if row["slug"] == slug)
        assert sdk["capabilities"] == caps


if __name__ == "__main__":
    _exercise(sys.argv[1] == "1")
else:
    import pytest

    @pytest.mark.parametrize("discoverable", [False, True])
    def test_ink_refresh_requires_registered_provider(tmp_path, discoverable):
        (tmp_path / "config.yaml").write_text("model: {provider: openrouter, default: other-model}\n"
                                              "copilot_sdk: {allow_headless_token: true}\n")
        script = Path(__file__).resolve()
        if discoverable:
            plugin = tmp_path / "plugins/copilot-sdk"
            plugin.mkdir(parents=True)
            for entry in ("__init__.py", "plugin.yaml", "copilot_sdk"):
                (plugin / entry).symlink_to(script.parents[1] / "plugin" / entry)

        # Other tests register process-wide fixtures. Boot the RPC in a fresh process
        # so its registries and server launch home depend only on real discovery.
        env = {**os.environ, "HERMES_HOME": str(tmp_path), "HERMES_DISABLE_LAZY_INSTALLS": "1",
               "COPILOT_GITHUB_TOKEN": "picker-fixture"}
        result = subprocess.run([sys.executable, str(script), "1" if discoverable else "0"],
                                env=env, text=True, capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr
