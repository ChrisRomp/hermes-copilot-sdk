"""Offline runtime/SDK boundary tests; no credentials or actual CLI required."""

import asyncio
from enum import Enum
from pathlib import Path
import stat
import tempfile
import threading
from typing import Any
import unittest
from unittest.mock import patch

from copilot_sdk import runtime, sdk_compat


class _FakeAdapter:
    alive = True

    async def stop(self, **kwargs):
        self.alive = False


class RuntimeTests(unittest.TestCase):
    def test_close_releases_loop_and_default_executor(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = runtime.RuntimeManager(Path(tmp))
            with patch.object(runtime.SDKAdapter, "start", return_value=_FakeAdapter()):
                try:
                    worker = manager.submit(lambda _: asyncio.to_thread(threading.current_thread)).result(2)
                finally:
                    manager.close()
            self.assertTrue(manager._loop.is_closed())
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())

    def test_lazy_reuse_death_and_orphan_sweep(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"GH_TOKEN": "stray"}):
            root = Path(tmp) / "runtime"
            live = runtime._RuntimeHome(root)
            self.addCleanup(lambda: live.close() if live.path.exists() else None)
            stale = root / ("run-" + "0" * 32)
            stale.mkdir()
            manager = runtime.RuntimeManager(root)
            generations = []
            cancelled = threading.Event()
            entered = threading.Event()

            async def start(base, env, timeout):
                self.assertEqual(stat.S_IMODE(base.stat().st_mode), 0o700)
                self.assertEqual(env["HOME"], str(base))
                self.assertNotIn("GH_TOKEN", env)
                self.assertTrue(live.path.exists())
                self.assertFalse(stale.exists())
                generations.append(_FakeAdapter())
                return generations[-1]

            async def identify(adapter):
                return adapter, threading.current_thread()

            async def wait(adapter):
                try:
                    entered.set()
                    await asyncio.Future()
                finally:
                    cancelled.set()

            try:
                with patch.object(runtime.SDKAdapter, "start", side_effect=start):
                    self.assertIsNone(manager._thread)
                    first, second = [manager.submit(identify) for _ in range(2)]
                    first_result = first.result(2)
                    self.assertEqual(first_result, second.result(2))
                    self.assertIsNot(first_result[1], threading.current_thread())
                    waiting = manager.submit(wait)
                    self.assertTrue(entered.wait(2))
                    generations[0].alive = False
                    with self.assertRaises(runtime.RuntimeExitedError):
                        waiting.result(2)
                    self.assertTrue(cancelled.is_set())
                    self.assertIs(manager.submit(identify).result(2)[0], generations[1])
            finally:
                manager.close()
            self.assertEqual(list(root.glob("run-*")), [live.path])
            live.close()


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_raw_catalog_turn_and_cleanup(self):
        calls = []
        raw_event = {"type": "assistant.message", "data": {"content": "answer", "unknown": True}}
        emitted = []
        sdk_events = []
        catalog = {"models": [], "auto": {"opaqueField": True}}

        class Reason(Enum):
            INITIAL = "initial"
            REFRESH = "refresh"

        class Wire:
            _transport_closed = False

            def notification_handler(self, method, params):
                sdk_events.append(params["event"])

            def set_notification_handler(self, handler):
                self.notification_handler = handler

            async def request(self, method, params):
                calls.append((method, params))
                if method == "models.list":
                    return catalog
                if method == "session.sendMessages":
                    sid = params["sessionId"]
                    if params["messages"][0]["prompt"] == "fail":
                        raise RuntimeError("turn failure")
                    for event in ({"type": "user.message", "data": {"clientTurnId": params["clientTurnId"]}},
                                  raw_event, {"type": "session.idle"}):
                        self.notification_handler("session.event", {"sessionId": sid, "event": event})

        class Child:
            @staticmethod
            def poll():
                return None

        wire = Wire()

        class Session:
            def __init__(self, sid):
                self.sid = sid
                self.rpc = self

            async def set_fusion_tier(self, tier):
                calls.append(("tier", tier))


            async def abort(self, _request=None):
                calls.append(("abort", self.sid))
                wire.notification_handler("session.event", {"sessionId": self.sid, "event": {"type": "session.idle"}})
                return type("Result", (), {"success": True, "error": None})()

            async def disconnect(self):
                calls.append(("disconnect", self.sid))

        class Client:
            _cli_process = Child()

            async def create_session(self, **kwargs):
                calls.append(("create", kwargs))
                return Session(kwargs["session_id"])

            async def delete_session(self, sid):
                calls.append(("delete", sid))

        adapter = sdk_compat.SDKAdapter(Client(), wire, Path("/isolated"))
        self.assertIs(await adapter.list_models("catalog-token"), catalog)
        self.assertEqual(calls[0], ("models.list", {"gitHubToken": "catalog-token"}))
        params: dict[str, Any] = dict(
            model="fusion", fusion_tier="high", reasoning_effort="medium", system="system",
            history=[{"role": "user", "content": "old"}, {"role": "assistant", "content": "past"}],
            on_event=emitted.append,
        )
        import time
        credential = sdk_compat.SessionCredential("turn-token", "github-42", int((time.time() + 7200) * 1000))
        await adapter.turn("turn-token", prompt="now", credential=credential, **params)
        self.assertEqual(emitted[1], raw_event)
        self.assertEqual(sdk_events, emitted)
        self.assertEqual([name for name, _ in calls[1:]], [
            "create", "session.history.importConversation", "tier", "session.sendMessages", "disconnect", "delete",
        ])
        create, imported = calls[1][1], calls[2][1]
        self.assertFalse(create["enable_config_discovery"])
        self.assertEqual(create["tools"]["available_tools"], [])
        self.assertEqual(create["mcp"]["servers"], {})
        self.assertIn("github-mcp-server", create["mcp"]["disabled_servers"])
        self.assertFalse(create["skills"]["enabled"])
        self.assertEqual(create["agents"]["included_builtin_agents"], [])
        self.assertEqual(create["system_message"], {"mode": "replace", "content": "system"})
        self.assertIsNone(create["inference"])
        self.assertEqual(imported["sessionId"], create["session_id"])
        self.assertEqual([e["type"] for e in imported["events"]], ["user.message", "assistant.message"])
        self.assertEqual(set(imported["events"][0]["data"]), {"content"})
        self.assertTrue(imported["events"][1]["data"]["messageId"])
        provider = create["github"]["token_provider"]
        callback_args = {"reason": Reason.INITIAL, "host": "https://github.com", "session_id": create["session_id"]}
        self.assertEqual(provider(callback_args)["accessToken"], "turn-token")
        self.assertGreater(provider(callback_args)["expiresIn"], 3600)
        for change in ({"reason": Reason.REFRESH}, {"host": "other.example"}, {"session_id": "other"}):
            self.assertEqual(provider({**callback_args, **change}), {"kind": "cancelled"})
        with self.assertRaisesRegex(RuntimeError, "turn failure"):
            await adapter.turn("turn-token", prompt="fail", **{**params, "model": "fixed", "fusion_tier": None})
        self.assertEqual([name for name, _ in calls[-3:]], ["abort", "disconnect", "delete"])
        self.assertFalse(adapter._callbacks)
        self.assertFalse(adapter._session_fingerprints)
        explicit = next(value for name, value in reversed(calls) if name == "create")
        self.assertEqual(explicit["inference"], {"reasoning_effort": "medium"})
        self.assertEqual(explicit["github"]["token"], "turn-token")
        self.assertNotEqual(explicit["session_id"], create["session_id"])
        oauth = sdk_compat.SessionCredential("gho_fixture", "github-42")
        await adapter.turn(oauth.token, prompt="now", credential=oauth, **params)
        oauth_session = next(value for name, value in reversed(calls) if name == "create")
        self.assertEqual(oauth_session["github"]["token"], oauth.token)
        self.assertNotIn("token_provider", oauth_session["github"])
        self.assertNotEqual(oauth.fingerprint, credential.fingerprint)
        fingerprints = [credential.fingerprint]
        for token, account in [("rotated-token", "github-42"), ("other-token", "github-17")]:
            next_grant = sdk_compat.SessionCredential(token, account, credential.expires_at_ms)
            await adapter.turn(token, prompt="now", credential=next_grant, **params)
            fingerprints.append(next_grant.fingerprint)
            fresh = next(value for name, value in reversed(calls) if name == "create")
            fetch = fresh["github"]["token_provider"]
            self.assertEqual(fetch({**callback_args, "session_id": fresh["session_id"]})["accessToken"], token)
        session_ids = [value["session_id"] for name, value in calls if name == "create"]
        self.assertEqual(len(set(session_ids)), len(session_ids))
        self.assertEqual(len(set(fingerprints)), 3)
