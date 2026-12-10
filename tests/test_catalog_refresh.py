"""Offline ordering tests for overlapping credential-scoped catalog fetches."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from copilot_sdk.catalog import cached_models, get_models, invalidate_catalog_cache, known_vision


@pytest.fixture(autouse=True)
def clean_catalog():
    invalidate_catalog_cache()
    yield
    invalidate_catalog_cache()


def raw_catalog(vision):
    return {"models": [{"id": "fixed", "capabilities": {"supports": {"vision": vision}}}]}


async def start_pending_fetch(token):
    started = asyncio.Event()
    response = asyncio.get_running_loop().create_future()

    async def list_models(key):
        started.set()
        return await response

    task = asyncio.create_task(get_models(SimpleNamespace(list_models=list_models), token))
    await asyncio.wait_for(started.wait(), timeout=2)
    return task, response


@pytest.mark.asyncio
@pytest.mark.parametrize("force_refresh", [False, True], ids=["after-invalidation", "forced"])
async def test_older_fetch_cannot_replace_newer_catalog_or_vision(force_refresh):
    older, response = await start_pending_fetch("account")
    if not force_refresh:
        # Ordinary misses join an in-flight fetch; only a new generation overtakes it.
        invalidate_catalog_cache()
    adapter = SimpleNamespace(list_models=AsyncMock(return_value=raw_catalog(False)))
    newer = await get_models(adapter, "account", force_refresh=force_refresh)
    response.set_result(raw_catalog(True))
    await older

    assert cached_models("account") is newer
    assert known_vision("fixed") is False


@pytest.mark.asyncio
async def test_failed_force_refresh_does_not_let_older_fetch_repopulate_cache():
    older, response = await start_pending_fetch("account")
    adapter = SimpleNamespace(list_models=AsyncMock(side_effect=RuntimeError("unavailable")))
    with pytest.raises(RuntimeError, match="unavailable"):
        await get_models(adapter, "account", force_refresh=True)
    response.set_result(raw_catalog(True))
    await older

    assert cached_models("account") is None
    assert known_vision("fixed") is None


@pytest.mark.asyncio
async def test_concurrent_fetches_for_different_credentials_can_both_publish():
    first, first_response = await start_pending_fetch("account-a")
    second, second_response = await start_pending_fetch("account-b")
    second_response.set_result(raw_catalog(False))
    assert await second is cached_models("account-b")
    first_response.set_result(raw_catalog(True))
    assert await first is cached_models("account-a")


@pytest.mark.asyncio
async def test_invalidation_fences_all_inflight_credentials_but_not_later_fetches():
    first, first_response = await start_pending_fetch("account-a")
    second, second_response = await start_pending_fetch("account-b")
    invalidate_catalog_cache()
    current, current_response = await start_pending_fetch("account-a")
    first_response.set_result(raw_catalog(True))
    second_response.set_result(raw_catalog(True))
    await asyncio.gather(first, second)
    assert cached_models("account-a") is cached_models("account-b") is None
    assert known_vision("fixed") is None

    current_response.set_result(raw_catalog(False))
    assert await current is cached_models("account-a")
    assert known_vision("fixed") is False


class PendingAdapter:
    """models.list parks on a future the test settles; counts the RPCs it receives."""

    def __init__(self):
        self.calls = 0
        self.started = asyncio.Event()
        self.response = asyncio.get_running_loop().create_future()

    async def list_models(self, token):
        self.calls += 1
        self.started.set()
        return await self.response


def unused_adapter():
    return SimpleNamespace(list_models=AsyncMock(side_effect=AssertionError("unexpected models.list")))


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


async def spawn_fetch(token="account", **kwargs):
    adapter = PendingAdapter()
    task = asyncio.create_task(get_models(adapter, token, **kwargs))
    await asyncio.wait_for(adapter.started.wait(), timeout=2)
    return task, adapter


async def spawn_joiners(count, token="account"):
    tasks = [asyncio.create_task(get_models(unused_adapter(), token)) for _ in range(count)]
    await settle()
    assert not any(task.done() for task in tasks), "an ordinary miss started its own fetch"
    return tasks


async def finish(*tasks):
    return await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=2)


@pytest.mark.asyncio
async def test_concurrent_ordinary_misses_share_one_fetch_and_fill_cache():
    owner, adapter = await spawn_fetch()
    joiners = await spawn_joiners(3)
    adapter.response.set_result(raw_catalog(True))
    results = await finish(owner, *joiners)

    catalog = cached_models("account")
    assert catalog is not None and all(result is catalog for result in results)
    assert adapter.calls == 1
    assert known_vision("fixed") is True


@pytest.mark.asyncio
async def test_forced_refresh_during_shared_fetch_wins_and_later_misses_join_it():
    older, older_adapter = await spawn_fetch()
    (older_joiner,) = await spawn_joiners(1)
    forced, forced_adapter = await spawn_fetch(force_refresh=True)
    (newer_joiner,) = await spawn_joiners(1)

    forced_adapter.response.set_result(raw_catalog(False))
    newer, joined_newer = await finish(forced, newer_joiner)
    assert joined_newer is newer is cached_models("account")
    older_adapter.response.set_result(raw_catalog(True))
    stale, joined_stale = await finish(older, older_joiner)
    assert joined_stale is stale is not newer
    assert cached_models("account") is newer
    assert known_vision("fixed") is False
    assert older_adapter.calls == forced_adapter.calls == 1


@pytest.mark.asyncio
async def test_invalidation_during_shared_fetch_prevents_publishing_and_starts_new_generation():
    older, older_adapter = await spawn_fetch()
    (joiner,) = await spawn_joiners(1)
    invalidate_catalog_cache()
    current, current_adapter = await spawn_fetch()  # An ordinary miss: nothing left to join.

    older_adapter.response.set_result(raw_catalog(True))
    stale, joined = await finish(older, joiner)
    assert joined is stale
    assert cached_models("account") is None
    assert known_vision("fixed") is None
    current_adapter.response.set_result(raw_catalog(False))
    assert await current is cached_models("account")
    assert known_vision("fixed") is False


@pytest.mark.asyncio
async def test_failure_reaches_every_joiner_and_serves_no_stale_catalog():
    primed = SimpleNamespace(list_models=AsyncMock(return_value=raw_catalog(True)))
    assert await get_models(primed, "account") is cached_models("account")
    owner, adapter = await spawn_fetch(force_refresh=True)
    joiners = await spawn_joiners(2)
    adapter.response.set_exception(RuntimeError("unavailable"))
    results = await finish(owner, *joiners)

    assert [type(result) for result in results] == [RuntimeError] * 3
    assert cached_models("account") is None
    retry = SimpleNamespace(list_models=AsyncMock(return_value=raw_catalog(False)))
    assert await get_models(retry, "account") is cached_models("account")
    retry.list_models.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_joiner_leaves_the_shared_fetch_running():
    owner, adapter = await spawn_fetch()
    cancelled, joiner = await spawn_joiners(2)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    adapter.response.set_result(raw_catalog(True))
    catalog, joined = await finish(owner, joiner)

    assert joined is catalog is cached_models("account")
    assert adapter.calls == 1


@pytest.mark.asyncio
async def test_cancelled_owner_hands_the_fetch_to_its_joiners():
    owner, adapter = await spawn_fetch()
    retry = SimpleNamespace(list_models=AsyncMock(return_value=raw_catalog(False)))
    joiners = [asyncio.create_task(get_models(retry, "account")) for _ in range(2)]
    await settle()
    retry.list_models.assert_not_awaited()
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    first, second = await finish(*joiners)

    assert adapter.response.cancelled()  # The RPC is cancelled with its owner.
    assert first is second is cached_models("account")
    retry.list_models.assert_awaited_once()


@pytest.mark.asyncio
async def test_joiner_cancelled_with_its_owner_stays_cancelled():
    owner, adapter = await spawn_fetch()
    (joiner,) = await spawn_joiners(1)
    owner.cancel()
    joiner.cancel()
    results = await finish(owner, joiner)

    assert all(isinstance(result, asyncio.CancelledError) for result in results)
    assert cached_models("account") is None


@pytest.mark.asyncio
async def test_miss_on_another_live_loop_neither_joins_nor_supersedes():
    owner, adapter = await spawn_fetch()
    other = SimpleNamespace(list_models=AsyncMock(return_value=raw_catalog(False)))
    elsewhere = await asyncio.to_thread(asyncio.run, get_models(other, "account"))
    other.list_models.assert_awaited_once()
    assert cached_models("account") is None

    adapter.response.set_result(raw_catalog(True))
    (catalog,) = await finish(owner)
    assert catalog is cached_models("account") is not elsewhere
    assert known_vision("fixed") is True


def test_fetch_stranded_on_a_stopped_loop_is_superseded():
    stranded = asyncio.new_event_loop()
    task = None
    try:
        async def start():
            adapter = PendingAdapter()
            fetch = asyncio.create_task(get_models(adapter, "account"))
            await adapter.started.wait()
            return fetch

        task = stranded.run_until_complete(start())  # The loop stops with the fetch in flight.
        fresh = SimpleNamespace(list_models=AsyncMock(return_value=raw_catalog(False)))
        catalog = asyncio.run(get_models(fresh, "account"))
        fresh.list_models.assert_awaited_once()
        assert cached_models("account") is catalog
    finally:
        if task is not None:
            task.cancel()
            stranded.run_until_complete(asyncio.gather(task, return_exceptions=True))
        stranded.close()
    assert cached_models("account") is catalog  # The superseded fetch's exit retired nothing.
