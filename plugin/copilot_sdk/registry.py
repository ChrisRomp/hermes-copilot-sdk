"""Runtime-generation-local Hermes session state. All mutations are on the SDK loop."""
import asyncio
from dataclasses import dataclass, field
import json
import logging
from time import monotonic

from . import copies
from .errors import (TIMEOUT_CODES, CopilotError, DeletedCancelled, HeldCancelled, PendingRejected, SessionDeleted,
                     SessionHeld, handback_failed, handback_timeout, map_error, pause_waiting, session_held,
                     session_limit, timeout_detail)
from .reconcile import (EVICTED_IMAGE, Action, Decision, arguments, binary_results, blobs, canonical, json_text,
                        reconcile, retired, same_history, tool_reply)
from .redact import describe
from .turn import Turn

log = logging.getLogger(__name__)

# Stale-session pruning (docs/DESIGN.md#what-is-stored-on-disk): at most this
# often, sessions untouched for this many days, never one the registry holds.
_PRUNE_EVERY = 3600
_PRUNE_DAYS = 1

# Outer guard on admitting a request while its Hermes session's evicted SDK
# handle is still being dropped. drop_session bounds every step itself (abort
# 4 s, root-idle settle 10 s, disconnect and delete 4 s each; see
# docs/DESIGN.md#cancellation-contract), so this only stops a stuck cleanup
# from holding the request forever: past it the request fails closed.
_CLEANUP_WAIT = 45

# A cancelled waiting pause whose persisted session another runtime process
# held when cancellation tried to delete it stays as it is; the watchdog asks
# again at most this often (its session's next request asks at once).
_HELD_RECHECK = 30

# Fusion empty-stop ledgers (docs/DESIGN.md#lost-live-state) expire with the
# idle session TTL and are capped at this many, oldest first. Independent of
# the session limit: session pressure alone never drops a ledger.
_LEDGER_LIMIT = 256

# The most origins a Hermes turn keeps (_carry), the latest. Each past the
# first needs another rewrite of the turn's opening (compression, a split
# bundled call, a fallback model; a repeat adds none), and Hermes v0.23.2
# caps neither a turn's rewrites nor its iterations. Past it a request the
# kept ones don't place in the turn is refused, never read as a new turn.
_ORIGIN_LIMIT = 8


class _Origins(tuple):
    """A Hermes turn's latest origins, older ones dropped past _ORIGIN_LIMIT."""


def interrupted(ticket):
    try:  # Hermes v1.0.x
        from tools.context import is_thread_interrupted
    except ImportError:  # Hermes v0.23.2
        from tools.interrupt import is_thread_interrupted

    return ticket is not None and (ticket.cancelled.is_set() or is_thread_interrupted(ticket.owner_tid))


@dataclass(frozen=True)
class Config:
    fingerprint: tuple
    model: tuple
    system: str
    tools: str
    effort: str | None
    parallel: bool


@dataclass
class Live:
    """One Hermes session's live SDK state.

    While ``pending`` is non-empty this is a pause waiting on Hermes's tool
    results: the record a hand-back must match (``config``, ``known``,
    ``pending``, ``generation``, ``ticket``) plus the SDK handle that takes
    the results. The runtime never expires such a pause, so neither does the
    registry (docs/DESIGN.md#tool-hand-back).

    ``suspended``: the runtime that held the pause is gone, but the session is
    persisted in the manager's home. ``handle`` is ``(session_id, None)``; the
    hand-back resumes it before anything else (``Registry._resume``).

    ``origins``: the request that opened this Hermes turn, as each request of
    the turn carried it (its history through the turn's user message). A
    continuation rebuilt on rewritten history (compression, a split bundled
    call, a fallback model) carries them over, so a retry of the original
    request is still recognised while the turn waits (``_repeats_pause``).
    The latest ``_ORIGIN_LIMIT`` are kept (``_carry``); a settled turn that
    dropped older ones refuses a batch the kept ones don't place in it. A
    waiting pause with dropped origins refuses user prompts until it ends.

    ``abandoned``: the pause is being abandoned (superseded, refused,
    cancelled, invalidated, lost) and an abort or disconnect may already have
    reached its session, but the runtime hasn't confirmed the session's
    deletion. It is kept only as a hold: its session ID (``handle`` is
    ``(session_id, None)``) and batch stay protected, it is never resumed or
    handed back, and every request of its Hermes session, the interrupt
    watcher and the next runtime generation retry the deletion first
    (``Registry._drop_pause``).

    ``closing``: the cleanup task discarding this state (``Registry.discard``),
    until it ends. It alone decides the state meanwhile, even once the request
    that started it was cancelled: nothing else retries, restores or replaces it."""
    config: Config
    handle: object = None
    known: list = field(default_factory=list)
    pending: dict = field(default_factory=dict)
    generation: int = 0
    turn: Turn | None = None
    seen_requests: set = field(default_factory=set)
    billed: set = field(default_factory=set)
    turn_input: list = field(default_factory=list)
    dirty: bool = False
    busy: bool = True
    touched: float = field(default_factory=monotonic)
    ticket: object = None
    previous: "Live | None" = None
    auto_resolved: bool = False
    suspended: bool = False
    key: object = None
    origins: tuple = ()
    held_at: float = float("-inf")
    abandoned: bool = False
    closing: object = field(default=None, compare=False, repr=False)


def _forget(state):
    """Clear *state*'s handle and recorded batch: the only place either is
    dropped (tests/test_confirmed_deletion.py checks this). A recorded pause
    comes here only once the runtime confirmed its session's deletion
    (Registry._drop_pause), or at shutdown; an idle state any time."""
    state.dirty = True
    state.handle = None
    state.pending.clear()
    state.suspended = False
    state.abandoned = False


class Registry:
    # At most `limit` SDK sessions. An idle session (no pause waiting on
    # Hermes) is dropped after `ttl` or to make room (LRU). A pause waiting
    # on Hermes's tool results is never dropped for age or room: only its
    # hand-back, a superseding request, cancellation or shutdown ends it. If
    # every slot holds a pause or a running turn, a new Hermes session gets a
    # retryable error (errors.session_limit).
    def __init__(self, adapter, *, ttl=1800, limit=64):
        self.adapter = adapter
        self.sessions = {}
        self.ttl = ttl
        self.limit = limit
        self._collection = None
        self._stops = {}
        self._retired = set()
        # Per Hermes session: the request being admitted or run, and the
        # cleanup tasks of SDK handles being dropped, which a replacement
        # must wait for (the session stays held until they end).
        self._owners = {}
        self._closing = {}
        # Per Hermes session: the tool round a Fusion turn accepted before an
        # empty stop, the credential fingerprint it ran under, and the turn's
        # origins. It decides Hermes's nudged retry of that round and outlives
        # the SDK session (collected, or dropped by a refusal) until the next
        # request of the session is sent, so neither memory pressure nor a
        # refusal turns the retry stateless (past the grant gate). Each also
        # records when it was made: collect() expires it with the idle session
        # TTL and caps their number (_prune_ledgers).
        self._ledgers = {}
        # Session IDs a dead runtime generation left in the shared home with
        # nothing to resume them; deleted once a live runtime can do it.
        # Shared (one set object) with the registries it adopted from.
        self._orphans = set()
        # Persisted session IDs left in place because another runtime process
        # held them (or the check failed, or the runtime didn't confirm their
        # deletion): never pruned by this registry.
        self._held = set()
        self._pruned_at = float("-inf")

    def check_interrupts(self):
        for key, state in self.sessions.items():
            # A cancelled pause, or an abandoned one whose deletion the
            # runtime hasn't confirmed yet: (re)try its deletion.
            if (not state.busy and state.pending and key not in self._stops and state.closing is None
                    and (interrupted(state.ticket) or state.abandoned)
                    and monotonic() - state.held_at >= _HELD_RECHECK):
                task = asyncio.create_task(self.invalidate(key, ticket=state.ticket))
                self._stops[key] = task
                task.add_done_callback(lambda _, key=key: self._stops.pop(key, None))

    def schedule_collection(self):
        if self._collection is None or self._collection.done():
            self._collection = asyncio.create_task(self._maintain())

    async def _maintain(self):
        await self.collect()
        if self._orphans or monotonic() - self._pruned_at >= _PRUNE_EVERY:
            await self.cleanup()

    def _background(self, coroutine):
        task = asyncio.create_task(coroutine)
        self._retired.add(task)
        task.add_done_callback(self._retired.discard)

    def adopt(self, old):
        """Take over a dead runtime generation's registry (same home; see
        runtime.RuntimeManager._get_adapter). Its waiting tool pauses become
        suspended: the hand-back resumes them in this runtime. A recorded
        pause it can't resume (cancelled, discarded, running or already
        abandoned) is kept too, as abandoned, until this runtime confirms its
        session's deletion. Everything else it held is deleted from the home."""
        old._orphans |= self._orphans
        self._orphans = old._orphans
        self._held |= old._held
        for key, ledger in old._ledgers.items():
            # Decision records, not SDK state: they carry over as they are.
            self._ledgers.setdefault(key, ledger)
        old._ledgers.clear()
        for key, state in list(old.sessions.items()):
            previous, state.previous = state.previous, None
            if previous is not None:
                # An idle handle (a superseded tier's): nothing to resume.
                if previous.handle is not None:
                    self._orphans.add(previous.handle[0])
                _forget(previous)
            if not (state.pending and state.handle is not None) or key in self.sessions:
                if state.handle is not None:
                    self._orphans.add(state.handle[0])
                _forget(state)
                continue
            # A recorded pause: its session ID and batch are kept until it is
            # resumed here or this runtime confirms its session's deletion.
            state.key = key
            if _resumable(state):
                state.handle, state.suspended, state.busy = (state.handle[0], None), True, False
                log.info("Copilot SDK: the runtime under a tool pause was replaced; the pause waits for its "
                         "hand-back to resume session %s", state.handle[0])
            else:
                # Cancelled, discarded or running when its runtime died (or
                # already abandoned): never resumed. A request still running
                # on the dead runtime keeps owning it (busy) until it ends.
                state.handle, state.suspended, state.abandoned = (state.handle[0], None), True, True
                log.info("Copilot SDK: the runtime under an abandoned tool pause was replaced; session %s is "
                         "kept until its deletion is confirmed", state.handle[0])
            self.sessions[key] = state
        old.sessions.clear()
        self._background(self.cleanup())

    async def cleanup(self):
        """Delete orphaned sessions and abandoned pauses, then prune stale ones."""
        while self._orphans and self.adapter.alive:
            sid = self._orphans.pop()
            # A session no runtime holds: delete only (quiet; prune is the
            # backstop). One another runtime process holds stays untouched.
            if await self.adapter.drop_session((sid, None), abort=False) is False:
                self._held.add(sid)
        for key, state in list(self.sessions.items()):
            if (state.abandoned and not state.busy and key not in self._owners and state.closing is None
                    and self.adapter.alive):
                # Kept, as it is, while its deletion still isn't confirmed.
                await self.invalidate(key)
        await self.prune()

    def protected(self):
        """Every session ID the registry or the runtime may still use."""
        sids = set(self.adapter.attached_sessions()) | self._held
        for state in self.sessions.values():
            for live in (state, state.previous):
                if live is not None and live.handle is not None:
                    sids.add(live.handle[0])
        return sids

    async def prune(self):
        """Ask the runtime to delete sessions untouched for _PRUNE_DAYS, never
        one this registry holds (a waiting pause above all). A dry run must
        list none of those before anything is deleted."""
        self._pruned_at = monotonic()
        if not self.adapter.alive:
            return
        try:
            candidates = await self.adapter.prune(older_than_days=_PRUNE_DAYS, exclude=sorted(self.protected()),
                                                  dry_run=True)
            if set(candidates) & self.protected():
                log.warning("Copilot SDK prune would include a session in use; skipped")
                return
            if candidates:
                deleted = await self.adapter.prune(older_than_days=_PRUNE_DAYS, exclude=sorted(self.protected()),
                                                   dry_run=False)
                log.info("Copilot SDK pruned %d stale session(s)", len(deleted))
        except Exception as exc:
            log.info("Copilot SDK could not prune stale sessions (%s)", type(exc).__name__)
            log.debug("Copilot SDK prune failure: %s", describe(exc, 500))

    async def _close(self, key, state):
        """Drop an evicted handle (discard runs the cleanup in its own task)."""
        await self.discard(state, abort=bool(state.pending))

    def held(self):
        """The Hermes session keys this registry holds: a request admitted or
        running, a pause waiting (live or suspended), cleanup still settling,
        a Fusion empty-stop ledger. Other loaded copies of the plugin read it
        (copies.held) from their own threads, so it only takes snapshots."""
        keys = set(self._owners) | set(self._closing) | set(self._ledgers)
        keys.update(key for key, state in list(self.sessions.items()) if state.busy or state.pending)
        return keys

    def _admit(self, key):
        """Admit a request for *key*, before any await or SDK call: never
        while another loaded copy of the plugin holds that Hermes session
        (copies.py). Nothing here or there is touched; the request fails with
        the retryable session_held, and a gateway restart finishes the upgrade."""
        with copies.admission():
            if copies.held_elsewhere(key):
                log.warning("Copilot SDK: another loaded copy of the plugin holds this Hermes session; the "
                            "request was not sent (restart the gateway to finish upgrading the plugin)")
                raise session_held()
            owner = self._owners[key] = object()
        return owner

    async def _settled(self, key, ticket):
        """Admit a request only once its session's evicted handle was dropped:
        aborted and settled within drop_session's own bounds, guarded by
        _CLEANUP_WAIT. A replacement must never open or send beside the old
        handle."""
        while tasks := self._closing.get(key):
            _, pending = await asyncio.wait(set(tasks), timeout=_CLEANUP_WAIT)
            if pending:
                raise handback_failed("the previous SDK session is still closing")
        if interrupted(ticket):
            raise asyncio.CancelledError

    async def discard(self, state, *, abort=True, keep_held=True, restore=None):
        """Abort (if asked), disconnect and delete *state*'s SDK handles. The
        cleanup runs in its own task: a caller cancelled meanwhile (a
        superseded or cancelled request, a collector) can't cut it short, the
        session's next request waits for it (_settled), and the session stays
        held (held) until it ends.

        A recorded pause is dropped only once the runtime confirms its
        session's deletion (_drop_pause); otherwise it is kept, its session ID
        and batch protected, and SessionHeld is raised. At shutdown
        (*keep_held* false) it is dropped locally and its session left in
        place.

        *restore* is ``(key, previous)``: a Fusion tier's prior confirmed state
        to put back in *state*'s place, by the cleanup task itself and only
        once *state* holds nothing (_restore)."""
        coroutine = self._discard(state, abort=abort, keep_held=keep_held)
        if restore is not None:
            coroutine = self._discard_then_restore(coroutine, state, *restore)
        task = state.closing = asyncio.create_task(coroutine)
        key = state.key
        if key is not None:
            self._closing.setdefault(key, set()).add(task)

        def closed(task):
            if state.closing is task:
                state.closing = None
            tasks = self._closing.get(key)
            if tasks is not None:
                tasks.discard(task)
                if not tasks:
                    del self._closing[key]
            if not task.cancelled():
                task.exception()  # the caller that awaited it may itself have been cancelled

        task.add_done_callback(closed)
        await asyncio.shield(task)

    async def _discard(self, state, *, abort=True, keep_held=True):
        if keep_held and state.pending and state.handle is not None:
            await self._drop_pause(state, abort=abort)
            handle = None
        else:
            handle = state.handle
            _forget(state)
        previous, state.previous = state.previous, None
        if handle is not None:
            # An idle handle (or, at shutdown, a pause): a suspended handle
            # has no session object, so this deletes the persisted session,
            # quietly, unless another runtime process holds it.
            if await self.adapter.drop_session(handle, abort=abort) is False:
                self._held.add(handle[0])
            if not self.adapter.alive:
                # No runtime to delete it now; the next generation does.
                self._orphans.add(handle[0])
        if previous is not None:
            await self._discard(previous, abort=False)

    async def _drop_pause(self, state, *, abort):
        """Abandon a recorded pause: the one rule every path follows. Only a
        deletion the runtime confirms clears its handle and batch (_forget)
        and lets a replacement run. Anything else (another runtime process
        holds it, the in-use check or the delete fails, is refused or times
        out, the runtime is gone, or this cleanup is cut short) keeps the
        pause with its session ID and full batch, protected from collection
        and pruning, and raises SessionHeld.

        An attached handle is marked abandoned before anything reaches it:
        once aborted or disconnected it is never delivered to or resumed, only
        deleted (retried by its session's next request, the interrupt watcher
        and the next runtime generation; docs/DESIGN.md#cancellation-contract).
        A suspended pause nothing was sent to stays resumable."""
        sid, session = state.handle[0], state.handle[1]
        if session is None:
            confirmed = await self.adapter.drop_session(state.handle, abort=False)
        else:
            state.abandoned = True
            try:
                confirmed = await self.adapter.drop_session(state.handle, abort=abort, confirm=True)
            finally:
                # Aborted or disconnected (or about to be): unusable here.
                state.handle, state.suspended = (sid, None), True
        if confirmed is not True:
            state.held_at = monotonic()
            log.info("Copilot SDK: paused session %s was left in place (%s); the pause is kept until its deletion "
                     "is confirmed", sid, "no runtime" if confirmed is None else "deletion not confirmed")
            raise SessionHeld("the paused session's deletion wasn't confirmed")
        _forget(state)

    async def _discard_then_restore(self, coroutine, state, key, previous):
        try:
            await coroutine
        finally:
            self._restore(key, state, previous)

    def _restore(self, key, state, previous):
        """Put a Fusion tier's prior confirmed state back in place of its
        discarded candidate *state*, but only once *state* holds no handle: a
        recorded pause keeps its Hermes key (the registry entry), SDK session
        ID and full batch until the runtime confirms its deletion. Otherwise
        *state* keeps *previous* too, and nothing is exposed early. Runs in the
        cleanup task, so cancelling its caller can't cut it short."""
        if state.handle is not None:
            state.previous = previous
        elif self.sessions.get(key) is state:
            self.sessions[key] = previous
        else:
            # *state* was taken off the registry meanwhile (shutdown, or a new
            # runtime generation): the idle prior handle has no place to go.
            self._background(self.discard(previous, abort=False))

    async def _rollback(self, key, state, *, restore=True, abort=True):
        """Discard *state*. A Fusion tier candidate's prior confirmed state
        (unless not to be restored, or past its TTL) is put back in its place
        once the candidate's cleanup confirms it holds nothing (_restore); on
        SessionHeld the candidate stays, keeping its prior state too."""
        previous = state.previous
        if previous is not None and (not restore or monotonic() - previous.touched >= self.ttl):
            previous = None
        if previous is None:
            await self.discard(state, abort=abort)
            return
        # The candidate's discard must not delete the prior state's handle.
        state.previous = None
        await self.discard(state, abort=abort, restore=(key, previous))

    def _confirm(self, state):
        previous, state.previous = state.previous, None
        if previous is not None:
            # Delete the old idle handle off the response path: there must be
            # no await between confirmation and returning the successful turn.
            task = asyncio.create_task(self.discard(previous, abort=False))
            self._retired.add(task)
            task.add_done_callback(self._retired.discard)

    async def reject(self, key, fingerprint, incoming=None):
        """Keep an idle confirmed tier on catalog denial, but close any owned
        pause, unless the denied request merely repeats the one that opened it
        (the pause stays recoverable; see _repeats_pause). Returns True when
        the pause was kept because its session is held or its deletion wasn't
        confirmed: the facade then fails the request with session_held, not
        the denial (a replacement request would wait on the same hold)."""
        state = self.sessions.get(key)
        if state is None or state.busy or (incoming is not None and _repeats_pause(state, incoming)):
            return False
        if state.closing is not None:
            # Its cleanup is still running: it alone decides; a pause it
            # hasn't confirmed deleting yet is held.
            return bool(state.pending)
        if state.suspended and state.handle is not None and await self._suspended_held(state):
            return True  # another runtime process holds it: left as it is
        if state.config.fingerprint == fingerprint and not state.pending:
            return False
        state.busy = True
        try:
            if state.config.fingerprint != fingerprint:
                await self.discard(state)
            else:
                await self._rollback(key, state)
        except SessionHeld:
            return True  # kept until its deletion is confirmed
        finally:
            state.busy = False
        return False

    async def invalidate(self, key, *, ticket=None):
        state = self.sessions.get(key)
        if state is None or (ticket is not None and state.ticket is not ticket):
            return
        if state.busy:
            # Its owner checks dirty before publishing (and owns abort/delete).
            state.dirty = True
            return
        if state.closing is not None:
            # Its cleanup is still running (its caller may have been
            # cancelled): it decides. An unconfirmed pause stays abandoned,
            # and the interrupt watcher retries it.
            return
        state.busy = True
        try:
            await self._rollback(key, state)
        except SessionHeld:
            # Another runtime process holds the cancelled pause's persisted
            # session: it stays as it is, and so does the pause (its session's
            # next request gets session_held until the hold ends).
            state.held_at = monotonic()
        finally:
            state.busy = False

    async def collect(self, *, reserve=0, exclude=None):
        expired_before = monotonic() - self.ttl
        # Only idle sessions are collected: never one that is running, being
        # admitted (it belongs to that request), or paused on Hermes's tools.
        candidates = sorted((s.touched, key) for key, s in self.sessions.items()
                            if _collectable(s) and key != exclude and key not in self._owners)
        for touched, key in candidates:
            if touched >= expired_before and len(self.sessions) + reserve <= self.limit:
                break
            state = self.sessions.get(key)
            if state and _collectable(state) and state.touched == touched and key not in self._owners:
                del self.sessions[key]
                await self._close(key, state)
        self._prune_ledgers(exclude)

    def _prune_ledgers(self, exclude=None):
        """Bound the Fusion empty-stop ledgers: drop one older than the idle
        session TTL, then the oldest past _LEDGER_LIMIT. Run by every
        collection and right after a ledger is recorded, so only ledgers
        requests own can hold the count past the cap. Never the
        excluded key or one a request owns: its decision may be in progress.
        A dropped ledger's decision goes with it: its live session's settled
        round is retired too, so a retry of that turn is handled statelessly
        rather than judged against the live (possibly hinted) copy."""
        expired_before = monotonic() - self.ttl
        for key, ledger in sorted(self._ledgers.items(), key=lambda item: _recorded(item[1])):
            if key == exclude or key in self._owners:
                continue
            if _recorded(ledger) < expired_before or len(self._ledgers) > _LEDGER_LIMIT:
                self._drop_ledger(key)

    def _expire_ledger(self, key, admitted):
        """Treat *key*'s ledger already past the idle session TTL when its
        request was admitted (*admitted*, read before any await) as absent
        though no collection has dropped it yet (collection spares a key its
        request owns): dropped as _prune_ledgers drops one, its live settled
        round retired, so the request is handled statelessly. A ledger live
        at admission stays for that request's decision, however long the
        cleanup wait before it (_settled) takes."""
        if (ledger := self._ledgers.get(key)) is not None and _recorded(ledger) < admitted - self.ttl:
            self._drop_ledger(key)

    def _drop_ledger(self, key):
        del self._ledgers[key]
        if (state := self.sessions.get(key)) is not None and _settled_round(state) is not None:
            # Each round's finish sets no_answer afresh; clearing it only
            # retires _settled_round (and the turn's origins).
            state.turn.no_answer = False

    async def close(self):
        if self._collection is not None:
            await asyncio.gather(self._collection, return_exceptions=True)
        await asyncio.gather(*self._stops.values(), return_exceptions=True)
        await asyncio.gather(*self._retired, return_exceptions=True)
        await asyncio.gather(*(task for tasks in list(self._closing.values()) for task in tasks),
                             return_exceptions=True)
        states = list(self.sessions.values())
        self.sessions.clear()
        self._ledgers.clear()
        # Shutdown: a session another runtime process holds is left in place.
        await asyncio.gather(*(self.discard(s, abort=bool(s.pending), keep_held=False) for s in states))

    async def run(self, key, config, incoming, *, credential, tools, ticket, display_names=None, media=None):
        if key in self._owners:
            raise handback_failed("another request owns this Hermes session")
        owner = self._admit(key)
        # Read before any await: the ledger's TTL is judged at admission, so
        # the cleanup wait (_settled) can't expire a ledger live then.
        admitted = monotonic()
        try:
            await self._settled(key, ticket)
            self._expire_ledger(key, admitted)
            return await self._run(key, config, incoming, credential=credential, tools=tools, ticket=ticket,
                                   display_names=display_names, media=media)
        except SessionHeld:
            # The paused session was left in place (held elsewhere, or its
            # deletion unconfirmed): the pause is kept and no replacement was
            # started.
            raise session_held() from None
        finally:
            if self._owners.get(key) is owner:
                del self._owners[key]

    async def _run(self, key, config, incoming, *, credential, tools, ticket, display_names=None, media=None,
                   _continuation=False, _origins=None, _nudge=False):
        existed = key in self.sessions
        await self.collect(reserve=not existed, exclude=key)
        state = self.sessions.get(key)
        if state and state.busy:
            raise handback_failed("another request owns this Hermes session")
        if state is None and len(self.sessions) >= self.limit:
            raise session_limit(self.limit)
        if state and ((not state.pending and monotonic() - state.touched >= self.ttl)
                      or (state.pending and (interrupted(state.ticket) or state.abandoned))):
            # An idle session past its TTL, a pause Hermes cancelled, or an
            # abandoned pause whose deletion the runtime hasn't confirmed yet
            # (retried here). A pause waiting on Hermes's tools never expires.
            # Until a deletion is confirmed (SessionHeld) nothing is rebuilt or
            # sent beside it.
            state.busy = True
            try:
                await self._rollback(key, state, restore=state.config.fingerprint == config.fingerprint,
                                     abort=bool(state.pending))
            finally:
                state.busy = False
            state = self.sessions[key]
        if _origins is None:
            # Read before anything below discards the state.
            _origins = _turn_origins(state, self._ledgers.get(key))
        if not _continuation and _repeats_pause(state, incoming):
            # The request that opened this waiting turn, sent again (a retry,
            # whatever model, settings or sign-in it now carries, even after
            # the turn was rebuilt on rewritten history): not a new turn.
            # Nothing is sent and the pause stays recoverable.
            raise pause_waiting()
        decision = reconcile(state, config, incoming)
        resumed = False
        if not _continuation and state is not None and state.suspended and state.handle is not None:
            handback = decision.action is Action.TOOL_RESULTS
            refused = _signed_out(state, config) if handback else None
            staged = handback and (state.turn is None or state.turn.output.mode == "staged")
            if (not handback or refused or staged) and await self._suspended_held(state):
                # Anything but resuming it here (a new turn, a refused
                # sign-in, a staged Fusion rebuild, a fallback model,
                # rewritten history) abandons the persisted pause: never while
                # another runtime process positively holds its session. Nothing
                # here changes until it lets go.
                raise session_held()
            if handback:
                # The pause's runtime is gone; its session is persisted. Resume
                # it and hand the results to the original pending calls, or rebuild.
                state.key = key
                # This request now owns the pause: cancelling it ends the pause.
                prior, state.ticket = state.ticket, ticket
                state.busy = True
                try:
                    if refused:
                        # Abandons the pause, unless the deletion guard finds
                        # its session held (SessionHeld: left as it is).
                        await self._rollback(key, state, restore=False)
                        raise handback_failed(refused)
                    try:
                        lost = await self._resume(key, state, config, credential, tools, ticket)
                    except Exception as exc:
                        # Another runtime process holds the session, or this
                        # runtime died too: the pause stays suspended (retryable).
                        if state.suspended and not state.dirty:
                            state.ticket = prior
                        raise map_error(exc) from None
                    if lost is not None:
                        # A staged phase's session is still unattached here:
                        # dropped only if no other runtime process holds it.
                        await self.discard(state)
                except (SessionHeld, HeldCancelled):
                    state.ticket = prior  # the pause is as it was
                    raise
                finally:
                    state.busy = False
                if lost is None:
                    resumed = True
                else:
                    log.info("Copilot SDK: the SDK runtime was lost during a tool pause and the session could not "
                             "be resumed (%s); rebuilding the session with the executed results as history", lost)
                    decision, _continuation = Decision(Action.REBUILD, "resume_failed"), True
        why = refusal = None
        if not _continuation and decision.action is Action.REBUILD and incoming[-1]["role"] == "tool":
            # Results the live state can't take as a direct hand-back: rebuild
            # with them as history and send empty, or refuse (before a discard
            # clears the pause they are checked against).
            why, refusal = recovery(state, config, incoming, self._ledgers.get(key))
            if why == _NEW_TURN:
                # The stale turn's origins don't carry into this one.
                _origins = ()
        continuation = _continuation or why is not None
        # Hermes's nudged retry of a settled Fusion round: its ledger stays
        # until this continuation is sent.
        nudge = _nudge or why == _EMPTY_STOP_RETRY
        if why:
            log.info("Copilot SDK: %s; rebuilding the session with the executed results as history (%s)",
                     why, decision.reason)
        if decision.action is Action.REBUILD:
            log.debug("Copilot SDK REBUILD: %s", decision.reason)
            if state and state.previous is not None:
                # Superseding a paused candidate must never apply its replies
                # to another tier. Retain the prior confirmed handle only for
                # this credential.
                state.busy = True
                try:
                    await self._rollback(key, state, restore=state.config.fingerprint == config.fingerprint)
                finally:
                    state.busy = False
                if refusal:
                    raise handback_failed(refusal)
                return await self._run(key, config, incoming, credential=credential, tools=tools, ticket=ticket,
                                       display_names=display_names, media=media, _continuation=continuation,
                                       _origins=_origins, _nudge=nudge)
            # A continuation carries on the same Hermes turn in a replacement
            # session, so it keeps what the superseded session learnt about
            # its route; the runtime won't announce it again (see below).
            inherited = bool(continuation and state and config.model == state.config.model and state.auto_resolved)
            previous = None
            if (state and not refusal and not state.dirty and not state.pending and state.handle is not None
                    and state.config.fingerprint == config.fingerprint
                    and state.config.model[0] == config.model[0] == "fusion"
                    and state.config.model[1] != config.model[1] and incoming[-1]["role"] == "user"):
                # The SDK's tier setter is pending until a user turn. Stage
                # on a clean imported handle so a failed attempt cannot mutate
                # the confirmed session's transcript, tools, or effective tier.
                previous = state
            elif state:
                state.busy = True
                try:
                    await self.discard(state, abort=bool(state.pending))
                finally:
                    state.busy = False
            if refusal:
                raise handback_failed(refusal)
            state = self.sessions[key] = Live(config, generation=state.generation if state else 0,
                                              previous=previous, auto_resolved=inherited,
                                              origins=_carry(_origins, incoming) if continuation else ())
        else:
            assert state is not None
            state.busy = True
        if not continuation and incoming[-1]["role"] == "user":
            # A new Hermes turn: this request opened it.
            state.origins = _carry((), incoming)
        state.ticket = ticket
        state.key = key
        replies = None
        rebuild = False
        try:
            tail = incoming[-1]
            prompt = tail["content"] if tail["role"] == "user" else None
            media = media or {}
            # Current-turn images go as inline blobs; history images are imported.
            attachments = blobs(tail.get("images", ()), media) if prompt is not None else None
            if decision.action is Action.REBUILD:
                model, tier = config.model
                state.handle = await self.adapter.open_session(
                    credential.token, model=model, fusion_tier=tier, system=config.system,
                    history=incoming[:-1] if prompt is not None else incoming, reasoning_effort=config.effort,
                    credential=credential, tools=tools, parallel=config.parallel, media=media,
                )
            if decision.action is Action.TOOL_RESULTS:
                # Tool-result images ride the live hand-back as binaryResultsForLlm.
                replies = [(state.pending[row["tool_call_id"]].request_id,
                            tool_reply(row["content"], binary_results(row.get("images", ()), media)))
                           for row in incoming[len(state.known):]]
                assert state.turn is not None
                state.turn.begin_round()
            else:
                replies = None
                state.generation += 1
                is_fusion = config.model[0] == "fusion"
                # An empty send over a validated tool batch continues imported
                # history. Unlike a new Fusion prompt it need not get a routing
                # event. Explicit Fusion route/phase events still apply normally.
                routed = is_fusion and not continuation
                state.turn = Turn((tool["name"] for tool in tools), state.generation,
                                  seen_requests=state.seen_requests, billed=state.billed,
                                  awaiting_route=routed and not state.auto_resolved,
                                  auto_resolved=is_fusion and state.auto_resolved,
                                  display_names=display_names, after_tools=continuation)
                state.turn_input = list(incoming)
            turn = state.turn
            assert turn is not None
            turn.emit = getattr(ticket, "emit", None) or (lambda *_: None)
            turn.emit_status = getattr(ticket, 'emit_status', None) or (lambda _: None)
            if interrupted(ticket) or state.dirty:
                raise asyncio.CancelledError
            if not nudge:
                # Anything but the nudged retry ends a settled empty stop's turn.
                self._ledgers.pop(key, None)
            idle = await self.adapter.advance(state.handle, prompt=prompt, replies=replies,
                                              on_event=turn.observe, ready=turn.batch, attachments=attachments,
                                              limits=getattr(ticket, "limits", None),
                                              on_progress=getattr(ticket, "progress", None))
            if interrupted(ticket) or state.dirty:
                raise asyncio.CancelledError
            response, pending = turn.finish(ticket.model, idle=idle)
            if config.model[1] is not None and not pending and not idle:
                raise handback_failed("the Fusion turn did not finish")
            if pending:
                # Durable pause: the runtime buffers its event log, and a kill
                # could lose the tail a resume needs (docs/DESIGN.md).
                await self.adapter.save_session(state.handle[0])
                if interrupted(ticket) or state.dirty:
                    raise asyncio.CancelledError
            if turn.output.pattern == "auto":
                state.auto_resolved = True
            elif turn.output.modern_route_started or turn.output.pattern in {"single", "cascade", "critique"}:
                state.auto_resolved = False
            state.known = [*incoming, canonical(response.choices[0].message.model_dump(exclude_none=True))]
            state.pending = {p.hermes_id: p for p in pending}
            if (accepted := _settled_round(state)) is not None:
                # The decision on Hermes's nudged retry outlives this state. A
                # nudge that settles empty again keeps the round first
                # accepted, not its hinted copy: Hermes's next retry drops the
                # hint and is still that turn's round. The nudge is activity
                # on that turn, so the ledger ages from it, like the session,
                # and takes the origins it carried (a nudge over compressed
                # history adds that history's opening).
                if nudge and (ledger := self._ledgers.get(key)) is not None:
                    self._ledgers[key] = (*ledger[:2], state.origins, monotonic())
                else:
                    self._ledgers[key] = (state.config.fingerprint, [dict(m) for m in accepted], state.origins,
                                          monotonic())
                # This request's collection ran before the ledger was
                # recorded: bound the count now (never this key, nor one a
                # request owns), not at the next collection.
                self._prune_ledgers(exclude=key)
            else:
                self._ledgers.pop(key, None)
            if not pending:
                self._confirm(state)
            return response
        except BaseException as exc:
            if (replies is not None and state.pending and not state.dirty and not interrupted(ticket)
                    and not self.adapter.alive):
                # The runtime died while taking the results. Whether or not it
                # accepted some, the session's persisted pause decides: keep it
                # for the next generation to resume and reconcile.
                state.handle, state.suspended = (state.handle[0], None), True
            else:
                try:
                    await self._rollback(key, state)
                except SessionHeld:
                    # The pause is kept until its deletion is confirmed. A
                    # cancelled request stays cancelled; the hold stays too.
                    if isinstance(exc, asyncio.CancelledError):
                        raise HeldCancelled("cancelled; the paused session's deletion wasn't confirmed") from exc
                    raise
            if resumed and isinstance(exc, PendingRejected):
                # The resumed session refused a result it listed as pending.
                rebuild = True
                log.info("Copilot SDK: a resumed session refused a pending tool result; rebuilding the session "
                         "with the executed results as history")
            elif isinstance(exc, Exception):
                error = map_error(exc, state.turn.error if state.turn else None)
                # A tool round: a live hand-back, a continuation rebuilt with
                # the executed results as history, or a turn that already
                # issued tool requests. Its timeout is reported as a hand-back
                # timeout (terminal, so a configured fallback model takes
                # over). Any other error keeps its own class: the live state is
                # gone, so a retry or fallback rebuilds with the results as
                # history and never re-runs a tool.
                tool_round = replies is not None or continuation or bool(state.turn and state.turn.ledger)
                if tool_round and error.code in TIMEOUT_CODES:
                    error = handback_timeout(timeout_detail(exc))
                # The facade remembers a 5xx for Hermes's unmask probe (facade._ECHO_SECONDS).
                raise error from None
            else:
                raise
        finally:
            if state.turn is not None:
                state.turn.emit = lambda *_: None
                state.turn.emit_status = lambda _: None
            state.touched = monotonic()
            state.busy = False
        assert rebuild
        return await self._run(key, config, incoming, credential=credential, tools=tools, ticket=ticket,
                               display_names=display_names, media=media, _continuation=True,
                               _origins=_origins, _nudge=nudge)

    async def _held_elsewhere(self, sid):
        """Whether sessions.checkInUse positively reports another runtime
        process holds *sid* (a failed check is not a positive report)."""
        try:
            return bool(await self.adapter.in_use([sid]))
        except Exception as exc:
            log.debug("Copilot SDK in-use check failure for session %s: %s", sid, describe(exc, 500))
            return False

    async def _suspended_held(self, state):
        """_held_elsewhere for a suspended pause's persisted session, with the
        state reserved meanwhile so nothing else here touches it."""
        state.busy = True
        try:
            return await self._held_elsewhere(state.handle[0])
        finally:
            state.busy = False

    async def _resume(self, key, state, config, credential, tools, ticket):
        """Reattach a suspended pause's persisted session in this runtime and
        check it still waits on exactly the recorded calls. Returns None when
        ``state.handle`` is live again, else why it can't be used (the caller
        rebuilds). Raises, leaving the pause suspended, if its session was
        left in place (session_held: another runtime process holds it, or its
        deletion wasn't confirmed) or this runtime died too. Cancelled before
        it attached, the pause ends only once resume_session confirms the
        session's deletion (DeletedCancelled); any other cancellation keeps
        it as it is. Cancelled once attached, it settles and deletes the
        session under this attempt before re-raising; nothing is handed back."""
        sid = state.handle[0]
        if state.turn is None or state.turn.output.mode == "staged":
            # Staged Fusion phases hold uncommitted output in this process;
            # a resumed session can't be checked against it.
            return "a staged Fusion phase was in progress"
        model, tier = config.model
        items = []
        try:
            handle = await self.adapter.resume_session(
                sid, credential=credential, model=model, fusion_tier=tier, reasoning_effort=config.effort,
                system=config.system, tools=tools, parallel=config.parallel)
        except SessionHeld:
            # Reported by the first check or by the failed attach's deletion
            # guard: the session was left in place, so the pause is kept.
            log.info("Copilot SDK: another runtime process holds paused session %s; it is left untouched", sid)
            raise session_held() from None
        except HeldCancelled:
            # Cancelled before it attached, and nothing confirmed the
            # session's deletion: the pause stays suspended with its batch.
            log.info("Copilot SDK: paused session %s was left in place; the pause is kept", sid)
            raise
        except SessionDeleted as exc:
            # Failed before it attached, and the runtime confirmed the
            # session's deletion: nothing is left to delete; the caller rebuilds.
            _forget(state)
            cause = exc.__cause__ or exc
            log.debug("Copilot SDK resume failure for session %s: %s", sid, describe(cause, 500))
            return f"resume failed: {type(cause).__name__}"
        except DeletedCancelled:
            # Cancelled before it attached, and the runtime confirmed the
            # session's deletion: the pause is gone.
            _forget(state)
            raise
        except Exception as exc:
            if not self.adapter.alive:
                raise
            # Nothing was touched (the first check failed): the caller's
            # discard deletes the session under its own guard, or keeps it.
            log.debug("Copilot SDK resume failure for session %s: %s", sid, describe(exc, 500))
            return f"resume failed: {type(exc).__name__}"
        # Attached in this runtime: this attempt owns the handle from here.
        try:
            items = await self.adapter.pending_requests(handle)
            lost = None if _same_pending(items, state.pending) else "its pending tool calls differ from the pause"
        except Exception as exc:
            if not self.adapter.alive:
                await self._detach(state, handle)
                raise
            log.debug("Copilot SDK pending-request listing failure for session %s: %s", sid, describe(exc, 500))
            lost = f"could not list its pending tool calls: {type(exc).__name__}"
        except BaseException:
            await self._abandon(key, state, handle)
            raise
        if interrupted(ticket) or state.dirty:
            await self._abandon(key, state, handle)
            raise asyncio.CancelledError
        if lost is not None:
            # The caller discards it (aborted and deleted, shielded).
            state.handle, state.suspended = handle, False
            return lost
        state.handle, state.suspended = handle, False
        log.info("Copilot SDK: resumed session %s with its %d pending tool call(s) after a runtime loss",
                 sid, len(items))
        return None

    async def _detach(self, state, handle):
        """The runtime died with *handle* attached: forget it locally (no RPC
        reaches a dead runtime) and keep the pause suspended for the next one."""
        await self.adapter.drop_session(handle, abort=False)
        state.handle, state.suspended = (handle[0], None), True

    async def _abandon(self, key, state, handle):
        """Cancelled after *handle* attached: abort, settle and delete it under
        this attempt (shielded; the key's next request waits for it). Without
        a confirmed deletion the pause is kept, abandoned (HeldCancelled)."""
        if not self.adapter.alive:
            await self._detach(state, handle)
            return
        state.handle, state.suspended = handle, False
        try:
            await self._rollback(key, state)
        except SessionHeld:
            raise HeldCancelled("cancelled; the paused session's deletion wasn't confirmed") from None


def _repeats_pause(state, incoming):
    """Could this prompt repeat a live or suspended pause's opening? Match
    the recorded opening histories when complete. Once one was dropped,
    a different prompt can no longer prove a new turn. Hand-backs and
    pauses Hermes cancelled are unaffected."""
    if (state is None or not state.pending or state.dirty or state.abandoned or interrupted(state.ticket)
            or not incoming or incoming[-1]["role"] != "user"):
        return False
    if _dropped(state.origins):
        return True  # Never discard the pause on a possible retry of a forgotten opening.
    users = [i for i, message in enumerate(state.known) if message["role"] == "user"]
    if users and len(incoming) == users[-1] + 1 and same_history(state.known[:len(incoming)], incoming):
        return True
    # The turn may have been rebuilt on rewritten history (compression, a
    # split bundled call, a fallback model) since it opened: the requests that
    # opened it still identify it.
    return any(same_history(origin, incoming) for origin in state.origins)


def _recorded(ledger):
    """When an empty-stop ledger was recorded (one without a time: long ago)."""
    return ledger[3] if len(ledger) > 3 else float("-inf")


def _turn_origins(state, ledger):
    """The origins of the Hermes turn *state* is in the middle of, for a
    continuation of it to carry: a pause waiting on Hermes's tools (live or
    suspended) or a settled Fusion empty stop, else the empty stop's ledger.
    A finished, lost or cancelled turn leaves none, so its request is a new
    one again."""
    if state is not None and not state.dirty and not state.abandoned and not interrupted(state.ticket) and (
            state.pending or _settled_round(state) is not None):
        return state.origins
    return ledger[2] if ledger else ()


def _carry(origins, incoming):
    """*origins* plus the request history that opened *incoming*'s turn (up
    to and including its last user message), the latest _ORIGIN_LIMIT kept
    (_dropped tells when older ones were dropped)."""
    users = [i for i, message in enumerate(incoming) if message["role"] == "user"]
    opening = [dict(message) for message in incoming[:users[-1] + 1]] if users else None
    if opening is None or any(same_history(origin, opening) for origin in origins):
        return origins if isinstance(origins, tuple) else tuple(origins)
    carried = (*origins, opening)
    if _dropped(origins) or len(carried) > _ORIGIN_LIMIT:
        return _Origins(carried[-_ORIGIN_LIMIT:])
    return carried


def _dropped(origins):
    """Has the turn dropped origins older than the ones *origins* keeps?"""
    return isinstance(origins, _Origins)


def _collectable(state):
    """Idle: not running and not paused on Hermes's tool results."""
    return not state.busy and not state.pending


def _resumable(state):
    """A waiting pause a dead runtime held that the next one may resume."""
    return (bool(state.pending) and state.handle is not None and not state.dirty and not state.busy
            and not state.abandoned
            and not interrupted(state.ticket))


def _same_pending(items, pending):
    """Do the runtime's pending external tool requests (listPendingRequests
    rows) match the recorded pause exactly: same requestId, toolCallId, name
    and arguments, root agent only, nothing missing or extra?"""
    expected = {p.request_id: p for p in pending.values()}
    if len(items) != len(expected) or len({item.get("requestId") for item in items}) != len(items):
        return False
    for item in items:
        p = expected.get(item.get("requestId"))
        if (p is None or item.get("agentId") or item.get("toolCallId") != p.call_id
                or item.get("toolName") != p.name):
            return False
        try:
            if arguments(item.get("arguments")) != p.arguments:
                return False
        except CopilotError:
            return False
    return True


def _same_grant(old, new):
    """May a live tool round made under credential fingerprint *old* carry on
    in a replacement SDK session under *new*? An explicit token must match exactly.
    A native credential needs the same pool row *and* a recorded, identical
    grant (client ID and grant_id; see SessionCredential.fingerprint): a
    refreshed token of one sign-in continues, a same-user re-sign-in (same row
    ID, new grant_id) doesn't. A native credential without a recorded grant
    never continues, not even unchanged: its sign-in can't be verified."""
    if _explicit(old) or _explicit(new):
        return old == new
    return len(old) == len(new) == 3 and old[0] == new[0] and _granted(old) and old[1] == new[1]


def _explicit(fingerprint):
    return fingerprint[:1] == ("explicit",)


def _granted(fingerprint):
    grant = fingerprint[1] if len(fingerprint) == 3 else ()
    return isinstance(grant, tuple) and len(grant) == 2 and all(grant)


_NO_GRANT = ("the Copilot sign-in has no recorded grant, so its tool pause can't continue "
             "(sign in again with `hermes auth add copilot-sdk`)")


def _signed_out(state, config):
    """Why the live tool round can't carry over to *config*'s sign-in, or None."""
    return _grant_refusal(state.config.fingerprint, config.fingerprint)


def _grant_refusal(old, new):
    """Why a tool round made under fingerprint *old* can't carry over to *new*, or None."""
    if _same_grant(old, new):
        return None
    if not _explicit(old) and not _granted(old):
        return _NO_GRANT
    return "the Copilot sign-in changed during a tool pause"


def _lost(state, config, incoming=()):
    if state is not None and state.pending and (reason := _signed_out(state, config)):
        return reason
    if _split_attempt(state, incoming):
        return "results do not match a live SDK pause (after Hermes split a bundled tool_call)"
    return "results do not match a live SDK pause"


# Hermes's tool_search bridge. Hermes v0.23.2 splits a bundled call before it
# persists the assistant turn (agent/tool_call_batches.py,
# expand_local_tool_batches): the first piece keeps the call's ID, the rest get
# new IDs, and each piece carries one entry as {"calls": [entry]}.


_BRIDGE = "tool_call"
_BRIDGE_NAMES = frozenset({"tool_call", "tool_search", "tool_describe"})
_MAX_BRIDGE_CALLS = 10  # tools.connectors.gateway.config.MAX_CALLS_PER_DISPATCH
_CONNECTOR_PREFIX = "connectors__"


def _bridge_entries(call):
    """The entries Hermes splits a paused bridge call into, normalized as
    Hermes does (tools.tool_search_validation.normalize_tool_call_entries),
    or None when Hermes leaves the call intact."""
    if call["function"]["name"] != _BRIDGE:
        return None
    try:
        raw = json.loads(call["function"]["arguments"]).get("calls")
        if isinstance(raw, str):
            raw = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(raw, list) or not 1 < len(raw) <= _MAX_BRIDGE_CALLS:
        return None
    entries = []
    for entry in raw:
        if not isinstance(entry, dict):
            return None
        name, args = str(entry.get("name") or "").strip(), entry.get("arguments")
        if args is None or (isinstance(args, str) and not args.strip()):
            args = {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None
        if not name or name in _BRIDGE_NAMES or not isinstance(args, dict):
            return None
        entries.append({"name": name, "arguments": args})
    if all(entry["name"].startswith(_CONNECTOR_PREFIX) for entry in entries):
        return None  # connector-only batches keep their dispatcher and shape
    return entries


def _handback_row(incoming):
    """Index of the assistant row before the trailing tool rows, or None."""
    end = len(incoming)
    while end and incoming[end - 1]["role"] == "tool":
        end -= 1
    return end - 1 if end < len(incoming) and end >= 2 and incoming[end - 1]["role"] == "assistant" else None


def _split_attempt(state, incoming):
    """Diagnostics only: the pause holds a bundled bridge call, and the hand-back
    declares that call's ID among more calls than were paused."""
    if state is None or not state.pending or not state.known or not incoming:
        return False
    at = _handback_row(incoming)
    calls = state.known[-1].get("tool_calls") or ()
    got = (incoming[at].get("tool_calls") or ()) if at is not None else ()
    bundled = {c["id"] for c in calls if _bridge_entries(c)}
    return len(got) > len(calls) and bool(bundled & {c["id"] for c in got})


def split_bridge_handback(state, config, incoming):
    """True when Hermes split a bundled bridge call of the paused batch into
    one call per entry and the request ends with exactly the results of those
    calls. Hermes executed every piece, so the batch is imported as history
    into a fresh session (the pause only knows the bundled call); nothing is
    dispatched again. The history prefix may also have been compressed. A
    piece that differs from Hermes's split, an extra, missing or reused ID,
    other content, or another sign-in fails closed."""
    if (state is None or not state.pending or state.dirty or not state.known
            or not _same_grant(state.config.fingerprint, config.fingerprint)):
        return False
    paused, at = state.known[-1], _handback_row(incoming)
    if paused["role"] != "assistant" or at is None:
        return False
    calls = paused.get("tool_calls") or []
    if len(calls) != len(state.pending) or {c["id"] for c in calls} != state.pending.keys():
        return False
    row, tail = incoming[at], incoming[at + 1:]
    if {k: v for k, v in row.items() if k != "tool_calls"} != {k: v for k, v in paused.items() if k != "tool_calls"}:
        return False
    got, n, split = row.get("tool_calls") or [], 0, False
    for call in calls:
        if n < len(got) and got[n] == call:
            n += 1
            continue
        entries = _bridge_entries(call)
        pieces = got[n:n + len(entries)] if entries else []
        if (not entries or len(pieces) != len(entries) or pieces[0]["id"] != call["id"]
                or any(piece != {"id": piece["id"], "type": "function",
                                 "function": {"name": _BRIDGE, "arguments": json_text({"calls": [entry]})}}
                       for piece, entry in zip(pieces, entries))):
            return False
        n, split = n + len(entries), True
    ids = [c["id"] for c in got]
    seen = {c["id"] for m in (*state.known[:-1], *incoming[:at]) for c in m.get("tool_calls") or ()}
    seen |= {m["tool_call_id"] for m in (*state.known[:-1], *incoming[:at]) if m["role"] == "tool"}
    return (split and n == len(got) and len(set(ids)) == len(ids)
            and not (set(ids) - state.pending.keys()) & seen
            and len(tail) == len(ids) and {m["tool_call_id"] for m in tail} == set(ids))


def compacted_handback(state, config, incoming):
    """True when Hermes rewrote history (e.g. context compression) while a
    tool batch was paused, and the request still ends with exactly that
    batch's results. Hermes already executed those tools, so the batch can be
    imported as history into a fresh session; nothing is dispatched again.
    Anything partial, unknown or reordered still fails closed."""
    if (state is None or not state.pending or state.dirty or not state.known
            or not _same_grant(state.config.fingerprint, config.fingerprint)):
        return False
    size = len(state.pending)
    if len(incoming) <= size + 1 or same_history(state.known, incoming[:len(state.known)]):
        return False
    tail, call = incoming[-size:], incoming[-size - 1]
    paused = state.known[-1]
    return (all(m["role"] == "tool" for m in tail)
            and len({m["tool_call_id"] for m in tail}) == size
            and {m["tool_call_id"] for m in tail} == state.pending.keys()
            and call["role"] == "assistant" and paused["role"] == "assistant"
            and call.get("tool_calls") == paused.get("tool_calls"))


_SETTINGS = ("model", "system", "tools", "effort", "parallel")


def exact_handback(state, config, incoming):
    """True when the request is exactly the paused batch's results after the
    unchanged known history, under the same sign-in, whatever else changed:
    a refreshed token (a new fingerprint of the same grant), or another model
    or request setting (e.g. Hermes's fallback model after a hand-back
    timeout). The paused session can't take them under the new settings, so
    the executed batch is imported as history; nothing is dispatched again."""
    if (state is None or not state.pending or state.dirty
            or not _same_grant(state.config.fingerprint, config.fingerprint)):
        return False
    size = len(state.known)
    tail = incoming[size:]
    return (same_history(state.known, incoming[:size]) and len(tail) == len(state.pending)
            and all(m["role"] == "tool" for m in tail)
            and {m["tool_call_id"] for m in tail} == state.pending.keys())


def recovery(state, config, incoming, settled=None):
    """Decide a request ending in tool results that the live state can't take
    as a direct hand-back (docs/DESIGN.md#tool-hand-back).

    Returns ``(why, None)`` to rebuild a session with the executed results as
    history and send empty, or ``(None, reason)`` to refuse. Tools are never
    run or dispatched again either way.

    - A live pause: the request must carry exactly its batch's results, after
      the known history or a rewrite of it (compression, Hermes's split of a
      bundled bridge call), under the same sign-in. The model and the other
      request settings may change (Hermes's fallback model, a refreshed token).
    - A settled Fusion empty stop: Hermes's nudged retry of the round it
      accepted, under the same sign-in. *settled* is the registry's ledger of
      it, ``(fingerprint, accepted round, origins)``, which outlives the state
      (collected, or discarded by a refusal) until the next request is sent.
      A request ending with the round, its images dropped or not
      (_resembles_round), needs the ledger's sign-in however the turn reads.
      Every row these checks read through its stand-ins draws on one budget
      for the decision (_Walk); one that stops at it (_Undecided) refuses
      the request under the ledger, never reading it as a new turn. So does
      a request the kept origins don't place in the turn when the turn
      dropped older ones (_ORIGIN_LIMIT).
    - No live tool round (never created, collected while idle, or discarded by
      a failure or cancellation): handled like any stateless provider. The
      request's history is the whole state; open_session validates its tool
      batches when it imports them.
    """
    if state is not None and not state.dirty and state.pending:
        if _signed_out(state, config):
            return None, _lost(state, config, incoming)
        if exact_handback(state, config, incoming):
            changed = [key for key in _SETTINGS if getattr(state.config, key) != getattr(config, key)]
            if not changed:
                return "the GitHub token was refreshed during a tool pause", None
            return ("the request changed during a tool pause (%s; e.g. Hermes's fallback model)"
                    % ", ".join(key + " changed" for key in changed)), None
        if compacted_handback(state, config, incoming):
            return "history was rewritten during a tool pause", None
        if split_bridge_handback(state, config, incoming):
            return "Hermes split a bundled tool_call during a tool pause (split_bridge_batch)", None
        return None, _lost(state, config, incoming)
    if settled is None and (accepted := _settled_round(state)) is not None:
        settled = (state.config.fingerprint, accepted, state.origins)
    if settled is not None:
        fingerprint, accepted, origins = settled[:3]
        walk = _Walk()
        try:
            matched = _round_matches(accepted, incoming)
            # The sign-in check doesn't wait on reading the turn: a request
            # ending with the round (or a copy of it with its images dropped)
            # needs the ledger's sign-in however the turn reads, so a misread
            # turn can't carry the round past it. A pass keeps the reading.
            if (matched or _resembles_round(accepted, incoming, walk=walk)) and (
                    reason := _grant_refusal(fingerprint, config.fingerprint)):
                return None, reason
            if not _same_turn(origins, incoming, accepted, ends_with_round=matched, walk=walk):
                if _dropped(origins):
                    # An origin the turn dropped (_ORIGIN_LIMIT) may place
                    # it in the turn: refused under the ledger (its sign-in
                    # first), never read as a new turn.
                    log.warning("Copilot SDK: refusing tool results after an empty Fusion stop: the turn's "
                                "older origins were dropped (%d kept)", len(origins))
                    return None, _grant_refusal(fingerprint, config.fingerprint) or _lost(state, config, incoming)
                # Another turn's batch (a new user turn, or a Hermes fork
                # sharing the session ID): the ledger is stale, not this turn's
                # lost state or retry, even when it ends with a copy of the
                # round (a later turn can reuse its IDs, arguments and
                # results). Handled statelessly; its ledger ends.
                return _NEW_TURN, None
            if not matched:
                return None, _lost(state, config, incoming)
            return _EMPTY_STOP_RETRY, None
        except _Undecided as exc:
            # Rows too costly to read through their stand-ins: the request
            # may be this turn's or end with its round, so it is refused
            # under the ledger (its sign-in first), never read as a new turn.
            log.warning("Copilot SDK: refusing tool results after an empty Fusion stop: %s", exc)
            return None, _grant_refusal(fingerprint, config.fingerprint) or _lost(state, config, incoming)
    return "no live SDK pause holds these results", None


_EMPTY_STOP_RETRY = "Hermes retried a turn that ended with an empty Fusion stop"
_NEW_TURN = "a new Hermes turn superseded an empty Fusion stop"


def _same_turn(origins, incoming, accepted=(), *, ends_with_round=False, walk=None):
    """Is *incoming* in the turn opened by *origins* (the requests that opened
    a settled Fusion turn), whose *accepted* round settled it? One rule: a
    user row after the turn's opening or after its accepted round begins a
    new turn (Hermes adds a user row only to open a turn; a steer rides on a
    tool result), even one repeating the prompt.

    A last user message restating the task after compaction (_restates_task)
    is a continuation, not a new opening. Otherwise, when the request keeps
    an opening as its prefix (images aside), that decides. With no opening
    kept, as after compression, a user row after
    the last copy of the accepted round's declaration ends the turn
    (compression can rewrite the opening, not the rounds and user rows after
    it, and may keep an earlier turn's identical declaration); else the last
    user message must be the one an opening ended with (images aside):
    compression keeps that message, while a new user turn or a Hermes fork
    (background review, /btw) ends with another. A request ending with the
    round itself (*ends_with_round*) is then its retry: an identical earlier
    round can't be told from it, and the ledger's sign-in check decides.
    Compression's standalone summary opens no turn (_opens_turn); an
    opening of images only is compared as it is (compression may keep it)
    and, as Hermes's image-rejection retry may delete it, by the user row
    before it (_openings); an ambiguous declaration copy reads as the same
    turn (_user_after). Without anything to compare, assume the same turn
    (the caller then fails closed). Every row read through its stand-ins
    spends the one *walk* budget of the decision (a fresh one when not
    given); past it, _Undecided."""
    walk = walk or _Walk()
    # The latest user row, skipping standalone summaries. A restatement
    # is positive evidence of continuation, not a new opening: check it
    # before either a kept prefix or a declaration can suggest a boundary.
    for user in reversed(incoming):
        if user["role"] == "user" and _restates_task(user["content"]):
            return True
        if _opens_turn(user):
            break
    else:
        return True
    if not origins:
        return True
    kept = [len(origin) for origin in origins if origin and _same_rows(origin, incoming[:len(origin)], walk=walk)]
    if kept:
        return any(not any(map(_opens_turn, incoming[size:])) for size in kept)
    if ends_with_round:
        return True
    openings = [row for origin in origins for row in _openings(origin)]
    if accepted and _user_after(accepted[0], incoming, openings, walk=walk):
        return False
    return any(_same_rows([row], [user], walk=walk) for row in openings)


def _opens_turn(row):
    """Can *row* open a Hermes turn? A user row, except the standalone
    summary Hermes v0.23.2's compression inserts as one when the roles
    around it ask for it (agent/context_compressor.py: SUMMARY_PREFIX, or
    a legacy or historical prefix of the same family, through
    _SUMMARY_END_MARKER). A summary merged into a real row ends with that
    row's text, or starts with the merged-context header: still a turn's
    row."""
    if row["role"] != "user":
        return False
    text = row.get("content")
    return not (isinstance(text, str) and text.startswith(_SUMMARY_PREFIXES) and text.endswith(_SUMMARY_END))


_SUMMARY_PREFIXES = ("[CONTEXT COMPACTION \u2014 REFERENCE ONLY]", "[CONTEXT SUMMARY]:")
_SUMMARY_END = "--- END OF CONTEXT SUMMARY \u2014 respond to the message below, not the summary above ---"
# Hermes v0.23.2 agent/context_compressor.py: _INFLIGHT_TASK_REPLAY_HEADER.
_REPLAY_HEADER = ("[STILL IN PROGRESS — this is the active request, restated after the compaction boundary "
                  "because it was not finished yet. Continue it; do not start over.]\n")


def _restates_task(text):
    """The compressor prepends the header to a standalone replay or appends
    it and the active task's text after a summary carrier's end marker."""
    return text.startswith(_REPLAY_HEADER) or text.partition(_SUMMARY_END)[2].lstrip().startswith(_REPLAY_HEADER)


def _openings(origin):
    """The user rows a request can carry for the one *origin* ended with.
    That row itself, which compression keeps (as it was, or with its images
    replaced by stand-ins). When it holds images only (no text, or only
    "[Image URL: ...]" lines), also the user row before it, and so on back
    to one with text: Hermes's image-rejection retry deletes a user row left
    with no parts (agent/message_sanitization.py,
    _strip_images_from_messages). Each candidate can only read more
    requests as the settled turn (fail closed)."""
    users = [m for m in origin if _opens_turn(m)]
    found = users[-1:]
    while len(users) > 1 and _image_only(users[-1]):
        users.pop()
        found.append(users[-1])
    return found


def _image_only(row):
    lines = [line for line in row["content"].split("\n") if line.strip()]
    return (bool(row.get("images")) or bool(lines)) and all(map(_image_url_line, lines))


def _user_after(row, incoming, openings=(), *, walk):
    """Does a user row follow the last copy of *row* in *incoming*? Only the
    last copy can be the accepted round's: compression may keep an earlier
    turn that made the same declaration, and the user row after that older
    copy is the one that opened the settled turn.

    When that copy isn't the request's final declaration (the settled
    turn's own came back edited) and the last user row after it is the
    settled turn's opening (*openings*, images aside), the request can't be
    told from that turn: it reads as the same turn, and an unmatched batch
    is lost state. Compression may keep other turns between the old copy
    and that opening. A new turn that repeats the prompt verbatim after an
    identical earlier declaration, compressed so its opening isn't kept, is
    refused for it rather than handled statelessly. Reading through
    stand-ins spends the decision's *walk* budget."""
    at = next((i for i in range(len(incoming) - 1, -1, -1) if same_history([row], [incoming[i]])), None)
    if at is None:
        return False
    after = [m for m in incoming[at + 1:] if _opens_turn(m)]
    final = next((i for i in range(len(incoming) - 1, -1, -1)
                  if incoming[i]["role"] == "assistant" and incoming[i].get("tool_calls")), None)
    if at != final and after and any(_same_rows([opening], after[-1:], walk=walk) for opening in openings):
        return False
    return bool(after)


# What Hermes v0.23.2 leaves in a request copy in place of an image part it
# drops: the send-path eviction (agent/context_compressor.py,
# evict_stale_outbound_tool_images), compression's media strip
# (_strip_historical_media) and the retry after a model rejects images
# (agent/message_sanitization.py, _strip_images_from_messages, whose stand-in
# fills a tool row left empty; its other rows just lose their image parts).
# The first two replace each image part in place with a text part
# (_replace_image_parts), so a stand-in can come first, between text parts
# or last.
_IMAGE_STAND_INS = (EVICTED_IMAGE, "[Attached image \u2014 stripped after compression]",
                    "[image content removed \u2014 server does not support images]")


def _same_rows(known, incoming, *, walk=None):
    """same_history for turn identity: a row may also come back without its
    images, each dropped or replaced by one of Hermes's stand-ins. Turn
    identity only: a round still compares its images (_round_matches).
    Raises _Undecided when reading rows through their stand-ins runs past
    the decision's *walk* budget (_strips_to; a fresh one when not given)."""
    walk = walk or _Walk()
    return len(known) == len(incoming) and all(a == b or retired(a, b) or _imageless(a, b, walk=walk)
                                               for a, b in zip(known, incoming))


def _imageless(known, row, *, walk, suffix=False):
    """Is *row* the user or tool row *known* with its images gone, each
    dropped or replaced in place by one of Hermes's stand-ins? canonical()
    joins a row's parts with newlines, so a stand-in is a whole line where
    its image was, and a non-data image is a whole "[Image URL: ...]" line
    of the known text (it has no images entry). Removing at most one
    stand-in per image, and any of the known image-URL lines, must leave
    the same text (for a user row, the same once trimmed, as canonical()
    trims it: a stand-in can put the known text's trimmed indentation back
    inside the row). A line the known text has is kept, even one that
    reads like a stand-in; any other change is another row. With *suffix*,
    the row's text may also go on after the known text (Hermes's nudge on a
    final result)."""
    if (row.get("role") not in {"user", "tool"} or row.get("role") != known.get("role") or row.get("images")
            or row.get("tool_call_id") != known.get("tool_call_id")):
        return False
    want = walk.read(known["content"])[0]
    if not known.get("images") and not any(map(_image_url_line, want)):
        return False
    return _strips_to(row["content"], known["content"], len(known.get("images", ())),
                      trim=row["role"] == "user", walk=walk, suffix=suffix)


def _image_url_line(line):
    """A line canonical() wrote for a non-data image part."""
    return line.startswith("[Image URL: ") and line.endswith("]")


def _text_lines(lines):
    """The lines _strips_to may keep, trimmed: blanks, stand-ins and
    image-URL lines left out. The walk pairs only lines that trim to the
    same text and leaves out only lines these drop, so a row's text lines
    must equal the known text's (or begin with them, for a suffix)."""
    return [text for line in lines
            if (text := line.strip()) and text not in _IMAGE_STAND_INS and not _image_url_line(text)]


class _Undecided(Exception):
    """A row comparison stopped at its budget (_strips_to): whether the row
    is the known one is unknown. recovery() refuses the request."""


# The stand-in walk budget (_Walk). A run of k stand-ins against k URL lines
# pairs every way: up to about k² states, 2k² after a line of text (k = 100:
# about 20,000; the floor holds one k = 180, or three k = 100 near misses).
# Text walks line for line, about one state per line of the two lists, so
# each walked row adds four times what it needs and text alone never
# reaches the floor, however many rows and origins a decision reads.
_WALK_STATES = 1 << 16
_WALK_PER_LINE = 4


class _Walk:
    """The stand-in walk budget of one recovery decision, shared by every
    row it reads through its stand-ins (_strips_to), across all origins and
    checks: _WALK_STATES for the decision, plus _WALK_PER_LINE per line of
    each row walked. Past it, the decision is undecided (_Undecided). Made
    per decision (recovery), never shared between requests. It also keeps
    each row text's lines (read), so a decision comparing one prompt with
    many openings splits and projects it once: work grows with history
    plus prompt, not their product."""

    __slots__ = ("allowed", "spent", "_read")

    def __init__(self):
        self.allowed, self.spent, self._read = _WALK_STATES, 0, {}

    def read(self, text):
        """*text*'s lines and their _text_lines, made once per decision."""
        got = self._read.get(text)
        if got is None:
            lines = text.split("\n")
            got = self._read[text] = (lines, _text_lines(lines))
        return got


def _strips_to(row, known, images, *, trim, walk, suffix=False):
    """Can the row text *row* be the known text *known* once Hermes's
    stand-ins are removed from its lines and image-URL lines from the known
    one's (at most one stand-in per image: per data image, plus per URL line
    gone), comparing the two as canonical() would join them (trimmed, with
    *trim*)? *suffix* lets the row go on after the known text's last line.

    A walk over both line lists, not a greedy scan: with trimming, which
    line a stand-in replaced changes what the rest must equal. Its states
    (row line, known line, stand-ins removed, URL lines dropped, phase)
    follow the two lists line for line, except where a run of stand-ins
    meets a run of URL lines (or, trimming, of edge blanks): those pair
    every way, so the walk can grow with the square of a run. The lines
    it can keep must agree first (_text_lines, read once per row text for
    the decision: _Walk.read), which tells most other rows apart before any
    walk; each walk adds its lines' share to the decision's
    *walk* budget and spends one per state, and past it the walk stops
    undecided (_Undecided). Phase 0 has kept nothing yet, so
    blank lines and a line's indentation still fall to trimming; phase 1
    compares lines exactly; phase 2 has kept the last line, so only
    trailing blanks, stand-ins and URL lines remain."""
    (lines, have), (want, need) = walk.read(row), walk.read(known)
    if (have[:len(need)] if suffix else have) != need:
        return False
    n, m, urls = len(lines), len(want), sum(map(_image_url_line, want))
    walk.allowed += _WALK_PER_LINE * (n + m)
    todo, seen = [(0, 0, 0, 0, 0)], set()
    while todo:
        state = todo.pop()
        i, j, removed, dropped, phase = state
        if state in seen or removed > images + urls:
            continue
        seen.add(state)
        walk.spent += 1
        if walk.spent > walk.allowed:
            raise _Undecided(f"the row comparisons passed their {walk.allowed} states")
        if removed <= images + dropped and (
                (i == n or suffix) and j == m
                # An empty text is one empty line or none.
                or phase == 0 and (i == n and j == m - 1 and want[j] == "" or j == m and i == n - 1 and lines[i] == "")):
            return True
        if i < n and lines[i] in _IMAGE_STAND_INS:
            todo.append((i + 1, j, removed + 1, dropped, phase))
        if j < m and _image_url_line(want[j]):
            todo.append((i, j + 1, removed, dropped + 1, phase))
        if trim and phase != 1:
            if i < n and not lines[i].strip():
                todo.append((i + 1, j, removed, dropped, phase))
            if j < m and not want[j].strip():
                todo.append((i, j + 1, removed, dropped, phase))
        if i < n and j < m and phase != 2:
            line, known = (lines[i].lstrip(), want[j].lstrip()) if trim and phase == 0 else (lines[i], want[j])
            if line == known:
                todo.append((i + 1, j + 1, removed, dropped, 1))
            if trim and line.rstrip() == known.rstrip():
                todo.append((i + 1, j + 1, removed, dropped, 2))
    return False


def _settled_round(state):
    """The tool round a Fusion turn accepted before ending with an empty stop
    (declaration and results), while that state is live, else None. Hermes
    may nudge and resend it; it is still that turn. Only Fusion's staged or
    routing no-answer ending keeps its round: any other empty stop after a
    tool round (a fixed model, Fusion Single) keeps nothing, and a retry of it
    is handled statelessly."""
    if (state is None or state.pending or state.dirty or len(state.known) < 3
            or state.config.model[0] != "fusion" or state.known[-1] != {"role": "assistant", "content": ""}
            or state.turn is None or not state.turn.no_answer):
        return None
    # Walk back from the empty stop to the declaration for the accepted batch.
    start = len(state.known) - 2
    while start > 0 and state.known[start]["role"] == "tool":
        start -= 1
    accepted = state.known[start:-1]
    if len(accepted) < 2 or not accepted[0].get("tool_calls"):
        return None
    return accepted


def empty_stop_retry(state, config, incoming):
    """Match a settled Fusion tool round, not a live pause. Hermes may rewrite
    the history prefix and append a nudge to the final result. Match the batch
    against the results we actually accepted, without depending on nudge text.
    The accepted results are rebuilt into a replacement SDK session, so like
    any carried pause it needs a verifiable sign-in (_same_grant): a native
    credential without a recorded grant fails closed (see _empty_stop_shape)."""
    return _empty_stop_shape(state, config, incoming) and _same_grant(state.config.fingerprint, config.fingerprint)


def _empty_stop_shape(state, config, incoming):
    """empty_stop_retry without the sign-in check (for its diagnostic)."""
    accepted = _settled_round(state)
    return accepted is not None and _round_matches(accepted, incoming)


def _round_matches(accepted, incoming):
    """Does *incoming* end with the *accepted* round, its final result
    possibly extended by Hermes's nudge? Every row compares whole (the
    assistant declaration included, images too), except that same_history
    lets an earlier result come back with its images replaced by Hermes's
    eviction stand-in, as its send path does to non-final tool images. The
    final result's text may only gain the nudge suffix. Hermes's nudge
    decorates only that outgoing result: the declaration resends as the row
    it stored, and canonical() drops what it may add (reasoning, metadata)."""
    if len(incoming) < len(accepted):
        return False
    retry = incoming[-len(accepted):]
    last, final = retry[-1], accepted[-1]
    return (same_history(accepted[:-1], retry[:-1])
            and isinstance(last.get("content"), str) and last["content"].startswith(final["content"])
            and same_history([final], [dict(last, content=final["content"])]))


def _resembles_round(accepted, incoming, *, walk):
    """Does *incoming* end with a copy of the *accepted* round whose images
    Hermes dropped or replaced by its stand-ins (_same_rows), the final
    result possibly extended by Hermes's nudge? It only decides whether the
    ledger's sign-in check applies: a request this close to the round is
    checked even when it reads as a new turn. It never makes a batch the
    round's retry; _round_matches still compares images for that.
    Reading through stand-ins spends the decision's *walk* budget."""
    if len(incoming) < len(accepted):
        return False
    retry = incoming[-len(accepted):]
    return (_same_rows(accepted[:-1], retry[:-1], walk=walk)
            and (_round_matches(accepted[-1:], retry[-1:])
                 or _imageless(accepted[-1], retry[-1], walk=walk, suffix=True)))


def for_adapter(adapter):
    if not hasattr(adapter, "registry"):
        adapter.registry = Registry(adapter)
    return adapter.registry
