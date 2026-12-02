import asyncio

import pytest

from placebo.bootstrap import coingecko

pytestmark = pytest.mark.live


def test_ping() -> None:
    async def run() -> None:
        async with coingecko(fresh=True, max_calls=1) as adapter:
            assert await adapter.ping()

    asyncio.run(run())


def test_api_usage() -> None:
    async def run() -> None:
        async with coingecko(fresh=True, max_calls=1) as adapter:
            assert (await adapter.api_usage()).current_total_monthly_calls is not None

    asyncio.run(run())


def test_megafilter_page() -> None:
    async def run() -> None:
        async with coingecko(fresh=True, max_calls=1) as adapter:
            pools = await adapter.megafilter_slice("solana", age_min_hours=0, age_max_hours=72, page=1)
            assert pools
            assert all(pool.ref.network == "solana" for pool in pools)

    asyncio.run(run())
