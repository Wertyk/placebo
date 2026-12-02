# ruff: noqa: PLR2004 - Literal values are the frozen test vectors.
from hashlib import sha256
from math import fsum
from pathlib import Path

from numpy.random import PCG64

from placebo.domain.semantics.version import (
    PLACEBO_B,
    PLACEBO_LAUNCH_BUCKET_BARS,
    PLACEBO_NULL_DESCRIPTION,
    PLACEBO_SEED,
    SEMANTICS_VERSION,
)


def test_placebo_version_seed_and_raw_stream_vector() -> None:
    assert SEMANTICS_VERSION == "placebo/semantics/v1"
    assert int.from_bytes(sha256(SEMANTICS_VERSION.encode("ascii")).digest()[:8], "big") == PLACEBO_SEED
    assert PLACEBO_SEED == 5_427_326_730_394_985_615
    assert PLACEBO_B == 10_000
    assert PLACEBO_LAUNCH_BUCKET_BARS == 72

    generator = PCG64(PLACEBO_SEED)
    state = 100435178046064020802942800717151905726
    inc = 235945746865959719563661358284591290307
    assert generator.state["state"] == {"state": state, "inc": inc}
    mask64 = (1 << 64) - 1
    mask128 = (1 << 128) - 1
    portable = []
    for _ in range(8):
        state = (state * 47026247687942121848144207491837523525 + inc) & mask128
        mixed = ((state >> 64) ^ state) & mask64
        rotation = state >> 122
        portable.append(((mixed >> rotation) | (mixed << (64 - rotation))) & mask64)
    assert generator.random_raw(8).tolist() == portable
    assert portable[:2] == [9460579793683131622, 15430561414705986445]


def test_placebo_null_description_matches_frozen_ui_copy() -> None:
    semantics = Path(__file__).resolve().parents[4] / "SEMANTICS_v1.md"
    assert f"> {PLACEBO_NULL_DESCRIPTION}" in semantics.read_text(encoding="utf-8").splitlines()


def test_placebo_tercile_and_fallback_vector() -> None:
    # The volumes of 28 eligible pools at g. Pool p19 is at age 2 with bars 4, missing, 5 USD.
    observations = [(f"p{i:02}", 9.0) for i in reversed(range(28))]
    ranked = [pool_id for pool_id, _ in sorted(observations, key=lambda row: (row[1], row[0]))]
    assert ranked[19] == "p19"
    assert sum((4.0, 0.0, 5.0)) == 9.0

    first, middle, last = ([pool for rank, pool in enumerate(ranked) if (3 * rank) // 28 == band] for band in range(3))
    assert (len(first), len(middle), len(last)) == (10, 9, 9)
    assert (first[0], first[-1]) == ("p00", "p09")
    assert last[0] == "p19"
    fallback_minimum = 10
    whole_age_fallback = min(len(first), len(middle), len(last)) < fallback_minimum
    for tercile in (first, middle, last):
        assert sorted(ranked if whole_age_fallback else tercile) == [f"p{i:02}" for i in range(28)]


def test_statistic_and_placebo_draw_order_and_p_value_vector() -> None:
    # Sorted by (global decision bar, pool_id), with each candidate list sorted by pool_id.
    # A written-off trade with PnL -1 SOL contributes to the statistic and can be drawn.
    strategy_pnl = (-1.0, 1.0)
    candidates = ((-1.0, 0.0), (-1.0, 0.0, 1.0))
    observed = fsum(strategy_pnl) / len(strategy_pnl)
    stream = PCG64(PLACEBO_SEED)
    first_four = []
    for _ in range(4):
        draws = [outcomes[(int(stream.random_raw()) * len(outcomes)) >> 64] for outcomes in candidates]
        first_four.append(fsum(draws) / len(draws))
    assert observed == 0.0
    assert first_four == [0.5, 0.0, -1.0, -0.5]
    assert (1 + sum(value >= observed for value in first_four)) / (len(first_four) + 1) == 0.6
