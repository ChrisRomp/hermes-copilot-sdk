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
@pytest.mark.parametrize("force_refresh", [False, True], ids=["cache-miss", "forced"])
async def test_older_fetch_cannot_replace_newer_catalog_or_vision(force_refresh):
    older, response = await start_pending_fetch("account")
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
