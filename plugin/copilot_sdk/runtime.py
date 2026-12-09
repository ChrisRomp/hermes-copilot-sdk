"""Process-local, lazy owner of the Copilot SDK worker and its asyncio loop."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from concurrent.futures import thread as _executor_thread  # install executor's shutdown hook first
from contextlib import suppress
import fcntl
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import threading
from typing import Awaitable, Callable, TypeVar
from uuid import uuid4

from . import copies
from .sdk_compat import SDKAdapter

log = logging.getLogger(__name__)
_T = TypeVar("_T")
_START_TIMEOUT = 60
_STOP_TIMEOUT = 6
_WATCH_INTERVAL = 0.25
_RUN_NAME = re.compile(r"run-[a-f0-9]{32}")


class RuntimeExitedError(ConnectionError):
    """Retryable transport failure. The failed operation is never replayed here."""


def _hermes_home() -> Path:
    try:
        from hermes_constants import get_hermes_home
    except ModuleNotFoundError as exc:
        if exc.name != "hermes_constants":
            raise
        return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
    return Path(get_hermes_home())


def _lock_file(path: Path) -> int:
    return os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)


class _RuntimeHome:
    """A private home per runtime manager, kept across its runtime generations
    so a paused session survives a runtime crash or retire (docs/DESIGN.md);
    a flock distinguishes live owners."""

    def __init__(self, root: Path):
        root = root.absolute()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = root.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            raise RuntimeError("Copilot SDK storage must be an owned directory, not a symlink")
        root.chmod(0o700)
        lock = _lock_file(root / ".sweep.lock")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for candidate in root.iterdir():
                if _RUN_NAME.fullmatch(candidate.name):
                    self._sweep(candidate)
            self.path = root / f"run-{uuid4().hex}"
            self.path.mkdir(mode=0o700)
            try:
                self._lease = _lock_file(self.path / ".lease")
                try:
                    fcntl.flock(self._lease, fcntl.LOCK_EX)
                except BaseException:
                    os.close(self._lease)
                    raise
            except BaseException:
                shutil.rmtree(self.path, ignore_errors=True)
                raise
        finally:
            os.close(lock)

    @staticmethod
    def _sweep(path: Path) -> None:
        try:
            st = path.lstat()
            if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
                return
            lease = _lock_file(path / ".lease")
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.rmtree(path)
            finally:
                os.close(lease)
        except (FileNotFoundError, BlockingIOError):
            pass
        except OSError:
            log.warning("Could not sweep an abandoned Copilot SDK runtime directory")

    def close(self) -> None:
        try:
            shutil.rmtree(self.path)
        except OSError:
            log.warning("Could not remove Copilot SDK runtime directory; will sweep on next start")
        finally:
            os.close(self._lease)


def _child_env(base: Path) -> dict[str, str]:
    env = {name: os.environ[name] for name in ("LANG", "LC_ALL", "LC_CTYPE") if name in os.environ}
    env.update(
        PATH=os.defpath, HOME=str(base), XDG_CONFIG_HOME=str(base / "config"),
        XDG_CACHE_HOME=str(base / "cache"), XDG_DATA_HOME=str(base / "data"),
        GH_CONFIG_DIR=str(base / "gh"), TMPDIR=str(base),
        GH_TELEMETRY="false", DO_NOT_TRACK="1", COPILOT_OTEL_ENABLED="false",
    )
    return env


def _refuse_start():
    """The start gate's refusal (docs/DESIGN.md#upgrades-restart-the-gateway)."""
    from .errors import restart_required

    log.warning("Copilot SDK: an older or different copy of the plugin still holds this profile's "
                "sessions; restart the gateway to finish upgrading the plugin")
    return restart_required()


class RuntimeManager:
    """One shared client generation; only its owner thread touches the SDK.

    Callbacks execute on the runtime loop and must not block. Cancelling a
    submitted Future requests cancellation on that loop; cleanup is asynchronous.
    """

    def __init__(self, root: Path | None = None):
        self._root = root
        self._reset()

    def _reset(self) -> None:
        self._guard = threading.Lock()
        self._closed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._startup_lock: asyncio.Lock | None = None
        self._operations: set[asyncio.Task] = set()
        self._home: _RuntimeHome | None = None
        self._adapter: SDKAdapter | None = None
        self._watchdog: asyncio.Task | None = None
        # The registry of a generation that died, until the next one adopts it.
        self._carried = None

    @property
    def closed(self) -> bool:
        return self._closed

    # This copy's identity, read by other loaded copies (copies.upgrade_pending).
    build = copies.BUILD

    @property
    def started(self) -> bool:
        """Whether this manager's loop (and so its runtime) has been started."""
        return self._loop is not None

    def held_keys(self) -> set:
        """The Hermes session keys this copy holds (read by other loaded
        copies from their own threads: a snapshot, never a mutation)."""
        keys = set()
        for registry in (getattr(self._adapter, "registry", None), self._carried):
            if registry is not None:
                keys |= registry.held()
        return keys

    def start_refused(self, home: str | None = None) -> bool:
        """Whether this copy must not start its runtime: it has none yet, and
        an older or different loaded copy of the plugin still holds sessions
        of Hermes home *home* (default: the caller's). Never a second runtime
        beside it; a gateway restart finishes the upgrade
        (docs/DESIGN.md#upgrades-restart-the-gateway). Read in the caller's
        thread, where Hermes's profile scope is bound."""
        if self._home is not None:
            return False  # this copy's runtime home exists: it already started
        if home is None:
            home = str(_hermes_home().resolve())
        return copies.upgrade_pending(home)

    def submit(self, operation: Callable[[SDKAdapter], Awaitable[_T]]) -> Future[_T]:
        with self._guard:
            if self._closed:
                future: Future[_T] = Future()
                future.set_exception(RuntimeError("Copilot SDK runtime manager is closed"))
                return future
            # The submitter's Hermes home, resolved here where Hermes's profile
            # scope is bound: the start gate checks it again at the actual
            # first start (_get_adapter), which may run later.
            home = str(_hermes_home().resolve())
            if self.start_refused(home):
                # Every caller (chat, catalog and context-length metadata,
                # quota, auth checks) starts the runtime through here. An
                # early refusal starts nothing, not even the loop.
                future = Future()
                future.set_exception(_refuse_start())
                return future
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(target=self._serve, name="copilot-sdk", daemon=True)
                self._thread.start()
            return asyncio.run_coroutine_threadsafe(self._run(operation, home), self._loop)

    def submit_existing(self, operation):
        with self._guard:
            adapter, loop = self._adapter, self._loop
            if self._closed or loop is None or adapter is None:
                return

            async def existing():
                if self._adapter is adapter and adapter.alive:
                    await operation(adapter)

            return asyncio.run_coroutine_threadsafe(existing(), loop)

    def _serve(self) -> None:
        loop = self._loop
        assert loop is not None
        asyncio.set_event_loop(loop)
        self._startup_lock = asyncio.Lock()
        try:
            loop.run_forever()
        finally:
            loop.run_until_complete(self._shutdown())
            tasks = asyncio.all_tasks(loop)
            for task in tasks:
                task.cancel()
            if tasks:
                loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
            if sys.version_info >= (3, 12):
                loop.run_until_complete(loop.shutdown_default_executor(timeout=5))
            # On 3.11 the join is unbounded; close() shuts down the executor without waiting.
            loop.close()

    async def _run(self, operation: Callable[[SDKAdapter], Awaitable[_T]], home: str) -> _T:
        current = asyncio.current_task()
        assert current is not None
        self._operations.add(current)
        try:
            adapter, watchdog = await self._get_adapter(home)

            async def invoke() -> _T:
                return await operation(adapter)

            worker = asyncio.create_task(invoke())
            try:
                await asyncio.wait((worker, watchdog), return_when=asyncio.FIRST_COMPLETED)
                if watchdog.done() or not adapter.alive:
                    raise RuntimeExitedError("Copilot SDK runtime exited or its stdio connection closed")
                return worker.result()
            finally:
                if not worker.done():
                    worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
        finally:
            self._operations.discard(current)

    async def _get_adapter(self, home: str) -> tuple[SDKAdapter, asyncio.Task]:
        """The live adapter, starting a runtime generation if there is none.
        *home* is the submitter's resolved Hermes home, for the start gate."""
        assert self._startup_lock is not None
        async with self._startup_lock:
            if self._adapter is not None and not self._adapter.alive:
                # Wake old operations before replacing their generation.
                assert self._watchdog is not None
                self._watchdog.cancel()
                if (registry := getattr(self._adapter, "registry", None)) is not None:
                    self._carried = registry
                await self._retire(graceful=False)
            if self._adapter is None:
                fresh = self._home is None
                if fresh:
                    # The ordering boundary of the start gate: checked again
                    # here, at this copy's actual first start, under the
                    # startup lock and with no await before the runtime home
                    # exists. A request queued while an older copy was idle
                    # is refused if that copy has since taken a session.
                    # Once the home exists this copy counts as started and
                    # is never gated again (start_refused); per-session
                    # admission (copies.held_elsewhere) covers the rest.
                    if copies.upgrade_pending(home):
                        raise _refuse_start()
                    root = self._root if self._root is not None else _hermes_home() / "copilot-sdk"
                    self._home = _RuntimeHome(root)
                # One home for every generation: a paused session's persisted
                # state stays resumable by the next runtime.
                assert self._home is not None
                base = self._home.path
                try:
                    self._adapter = await SDKAdapter.start(base, _child_env(base), _START_TIMEOUT)
                except BaseException:
                    if fresh and self._carried is None:
                        self._home.close()
                        self._home = None
                    raise
                if self._carried is not None:
                    from .registry import for_adapter

                    carried, self._carried = self._carried, None
                    for_adapter(self._adapter).adopt(carried)
                self._watchdog = asyncio.create_task(self._watch(self._adapter))
            assert self._watchdog is not None
            return self._adapter, self._watchdog

    @staticmethod
    async def _watch(adapter: SDKAdapter) -> None:
        next_gc = 0.0
        while adapter.alive:
            await asyncio.sleep(_WATCH_INTERVAL)
            now = asyncio.get_running_loop().time()
            if (registry := getattr(adapter, "registry", None)) is not None:
                registry.check_interrupts()
                if now >= next_gc:
                    next_gc = now + 30
                    # Do not block the child-death watcher on a cleanup RPC.
                    registry.schedule_collection()

    async def _retire(self, *, graceful: bool) -> None:
        adapter, watchdog = self._adapter, self._watchdog
        if watchdog is not None:
            watchdog.cancel()
        if adapter is not None:
            # Keep the generation installed until shutdown succeeds, so new
            # submissions cannot spawn a second runtime if termination failed.
            await adapter.stop(graceful=graceful, timeout=_STOP_TIMEOUT)
        self._adapter = self._watchdog = None
        if graceful:
            # Only a graceful manager shutdown removes the home. A crashed or
            # replaced runtime leaves its sessions for the next generation.
            home, self._home, self._carried = self._home, None, None
            if home is not None:
                home.close()

    async def _shutdown(self) -> None:
        operations = list(self._operations)
        for task in operations:
            task.cancel()
        await asyncio.gather(*operations, return_exceptions=True)
        try:
            await self._retire(graceful=True)
        except Exception:
            log.warning("Could not stop the Copilot SDK runtime during shutdown")

    def close(self) -> None:
        """Permanently close this manager; also called at normal process exit."""
        with self._guard:
            if not self._closed:
                self._closed = True
                if self._loop is not None:
                    with suppress(RuntimeError):
                        self._loop.call_soon_threadsafe(self._loop.stop)
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=20)


manager = RuntimeManager()
# Ordinary atexit runs after CPython has stopped accepting executor work;
# the SDK needs an executor to send its final stdio RPC. Threading hooks run
# in reverse registration order, so close before the executor's hook.
threading._register_atexit(manager.close)
