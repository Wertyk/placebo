import re
from dataclasses import FrozenInstanceError, replace
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from placebo.domain.cohort.model import COHORT_ARRAY_FIELDS, CandleProvider, Cohort, Provenance, compute_fingerprint


def build_cohort(**overrides: object) -> Cohort:
    opening = np.array([[1.0, 2.0, 2.0, 3.0], [4.0, 4.0, 4.0, 4.0]])
    closing = np.array([[2.0, 2.0, 3.0, 3.0], [4.0, 4.0, 4.0, 4.0]])
    fields: dict[str, Any] = {
        "t0_unix": 600,
        "n_global": 4,
        "pool_ids": ("pool-a", "pool-b"),
        "g0": np.array([0, 2], dtype=np.int64),
        "n_bars": np.array([4, 2], dtype=np.int64),
        "open": opening,
        "high": np.maximum(opening, closing),
        "low": np.minimum(opening, closing),
        "close": closing,
        "volume_usd": np.array([[5.0, 0.0, 6.0, 0.0], [2.0, 0.0, 0.0, 0.0]]),
        "tradeable": np.array([[True, False, True, False], [True, False, False, False]]),
        "alive_now": np.array([True, False]),
        "open_q0_lamports": np.array([84_990_359_056, 60_000_000], dtype=np.int64),
        "open_b0_raw": np.array([206_900_000_000_000, 123], dtype=np.int64),
        "base_decimals": np.array([6, 18], dtype=np.int64),
        "mayhem": np.array([False, True]),
        "provenance": Provenance(synthetic=False, source="fixture", seed=None, params={}, candle_provider="fixture"),
    }
    fields.update(overrides)
    return Cohort(**fields)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("t0_unix", 601, "t0_unix"),
        ("t0_unix", 600.0, "t0_unix"),
        ("n_global", 0, "n_global"),
        ("n_global", True, "n_global"),
        ("pool_ids", ["pool-a", "pool-b"], "pool_ids"),
        ("pool_ids", ("pool-a", "pool-a"), "unique"),
        ("pool_ids", ("pool-a", ""), "nonempty strings"),
        ("pool_ids", ("pool-a", 1), "nonempty strings"),
        ("pool_ids", ("pool-a",), "shape"),
        ("g0", np.array([-1, 2], dtype=np.int64), "global grid"),
        ("g0", np.array([0, 5], dtype=np.int64), "global grid"),
        ("g0", np.array([0, np.iinfo(np.int64).max], dtype=np.int64), "global grid"),
        ("g0", np.array([0, 2], dtype=np.int32), "g0.*dtype"),
        ("n_bars", np.array([0, 2], dtype=np.int64), "n_bars"),
        ("n_bars", np.array([5, 2], dtype=np.int64), "n_bars"),
        ("n_bars", np.array([[4, 2]], dtype=np.int64), "n_bars.*shape"),
        ("alive_now", np.array([1, 0], dtype=np.int64), "alive_now.*dtype"),
        ("tradeable", np.zeros((2, 4), dtype=np.int8), "tradeable.*dtype"),
        ("tradeable", np.zeros((2, 4), dtype=np.bool_), "bar zero"),
        ("tradeable", np.ones((2, 4), dtype=np.bool_), "padding"),
        ("open", np.ones((2, 3), dtype=np.float64), "shape"),
        ("high", np.ones((2, 4), dtype=np.float32), "high.*dtype"),
    ],
)
def test_invalid_grid_vectors_and_shapes(field: str, value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_cohort(**{field: value})


@pytest.mark.parametrize(
    ("field", "cell", "value", "message"),
    [
        ("low", (0, 0), 1.5, "OHLC"),
        ("high", (0, 2), 2.5, "OHLC"),
        ("low", (0, 0), 0.0, "positive"),
        ("open", (0, 0), float("nan"), "finite"),
        ("high", (1, 3), float("inf"), "finite"),
        ("volume_usd", (0, 0), -1.0, "negative"),
        ("volume_usd", (0, 1), 1.0, "zero volume"),
        ("volume_usd", (1, 3), 1.0, "zero volume"),
        ("volume_usd", (0, 0), float("inf"), "finite"),
    ],
)
def test_invalid_bar_values(field: str, cell: tuple[int, int], value: float, message: str) -> None:
    data = getattr(build_cohort(), field).copy()
    data[cell] = value
    with pytest.raises(ValueError, match=message):
        build_cohort(**{field: data})


@pytest.mark.parametrize("bar", [1, 3])
def test_missing_and_padding_must_copy_previous_close(bar: int) -> None:
    cohort = build_cohort()
    fields = {}
    for field in ("open", "high", "low", "close"):
        data = getattr(cohort, field).copy()
        data[1, bar] = 5.0
        fields[field] = data
    with pytest.raises(ValueError, match="previous close"):
        build_cohort(**fields)


def test_padding_cannot_be_traded_even_with_flat_prices_and_zero_volume() -> None:
    tradeable = build_cohort().tradeable.copy()
    tradeable[1, 2] = True
    with pytest.raises(ValueError, match="padding"):
        build_cohort(tradeable=tradeable)


def test_arrays_and_metadata_are_immutable_snapshots() -> None:
    original = np.array([0, 2], dtype=np.int64)
    params = {"trial": 1}
    cohort = build_cohort(
        g0=original,
        provenance=Provenance(synthetic=True, source="fixture", seed=1, params=params, candle_provider="synthetic"),
    )
    original[0] = 1
    params["trial"] = 2
    assert cohort.g0[0] == 0
    assert cohort.provenance.params["trial"] == 1
    with pytest.raises(FrozenInstanceError):
        setattr(cohort, "t0_unix", 300)  # noqa: B010
    for field in COHORT_ARRAY_FIELDS:
        assert not getattr(cohort, field).flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            getattr(cohort, field).setflags(write=True)


@pytest.mark.parametrize(("no_trade_count", "accepted"), [(96, False), (97, True)])
def test_coingecko_cohort_constructor_enforces_one_percent_of_the_full_census(
    no_trade_count: int, accepted: bool
) -> None:
    provenance = Provenance(
        False,
        "fixture-market",
        None,
        {},
        "coingecko",
        acquired_at_unix=1800,
        no_trade_pool_ids=tuple(f"no-trade-{i}" for i in range(no_trade_count)),
        coingecko_unindexed_pool_ids=("excluded",),
    )
    if accepted:
        assert build_cohort(provenance=provenance).provenance.coingecko_unindexed_pool_count == 1
    else:
        with pytest.raises(ValueError, match="too_many_unindexed"):
            build_cohort(provenance=provenance)


@given(st.dictionaries(st.text(min_size=1), st.integers(), min_size=2, max_size=5))
def test_fingerprint_ignores_mapping_and_memory_layout(params: dict[str, int]) -> None:
    provenance = Provenance(synthetic=True, source="fixture", seed=3, params=params, candle_provider="synthetic")
    first = build_cohort(provenance=provenance)
    second = build_cohort(
        open=np.asfortranarray(first.open.astype(first.open.dtype.newbyteorder("S"))),
        provenance=replace(provenance, params=dict(reversed(list(params.items())))),
    )
    assert compute_fingerprint(first) == first.provenance.fingerprint == second.provenance.fingerprint
    switched_label = build_cohort(provenance=replace(provenance, synthetic=False, candle_provider="fixture"))
    assert first.provenance.fingerprint != switched_label.provenance.fingerprint
    shifted_grid = build_cohort(t0_unix=900, provenance=provenance)
    assert first.provenance.fingerprint != shifted_grid.provenance.fingerprint


@pytest.mark.parametrize("n_global", [0, 1])
def test_empty_cohort_has_a_fingerprint(n_global: int) -> None:
    floats = np.empty((0, 0), dtype=np.float64)
    index = np.empty(0, dtype=np.int64)
    cohort = Cohort(
        t0_unix=0,
        n_global=n_global,
        pool_ids=(),
        g0=index,
        n_bars=index,
        open=floats,
        high=floats,
        low=floats,
        close=floats,
        volume_usd=floats,
        tradeable=np.empty((0, 0), dtype=np.bool_),
        alive_now=np.empty(0, dtype=np.bool_),
        open_q0_lamports=index,
        open_b0_raw=index,
        base_decimals=index,
        mayhem=np.empty(0, dtype=np.bool_),
        provenance=Provenance(synthetic=False, source="empty-fixture", seed=None, params={}, candle_provider="fixture"),
    )
    assert re.fullmatch(r"[0-9a-f]{64}", cohort.provenance.fingerprint)


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("open_q0_lamports", np.array([0, 1], dtype=np.int64)),
        ("open_b0_raw", np.array([1, -1], dtype=np.int64)),
        ("base_decimals", np.array([-1, 0], dtype=np.int64)),
        ("base_decimals", np.array([0, 19], dtype=np.int64)),
        ("base_decimals", np.array([0, 6], dtype=np.int32)),
        ("open_q0_lamports", np.array([[1, 2]], dtype=np.int64)),
        ("mayhem", np.array([0, 1], dtype=np.int64)),
    ],
)
def test_opening_facts_validate_units_dtype_and_shape(field: str, values: np.ndarray) -> None:
    with pytest.raises(ValueError, match=field):
        build_cohort(**{field: values})


@pytest.mark.parametrize("field", ["open_q0_lamports", "open_b0_raw", "base_decimals", "mayhem"])
def test_each_opening_fact_is_snapshotted_and_fingerprinted(field: str) -> None:
    original = build_cohort()
    array = getattr(original, field).copy()
    array[0] = not array[0] if field == "mayhem" else array[0] + 1
    modified = build_cohort(**{field: array})
    array[0] = getattr(original, field)[0]
    assert original.provenance.fingerprint != modified.provenance.fingerprint
    assert getattr(modified, field)[0] != array[0]


def test_trade_free_migration_is_in_census_and_outside_candle_rows() -> None:
    provenance = Provenance(
        synthetic=False,
        source="fixture",
        seed=None,
        params={},
        candle_provider="fixture",
        no_trade_pool_ids=("no-trades",),
    )
    cohort = build_cohort(provenance=provenance)
    assert cohort.provenance.no_trade_pool_count == 1
    assert cohort.provenance.no_trade_pool_ids == ("no-trades",)
    assert cohort.pool_ids == ("pool-a", "pool-b")
    assert cohort.provenance.fingerprint != build_cohort().provenance.fingerprint
    with pytest.raises(ValueError, match="no-trade"):
        build_cohort(provenance=replace(provenance, no_trade_pool_ids=("pool-a",)))


def test_coingecko_builder_uses_interval_start_opens_and_missing_bars() -> None:
    provenance = Provenance(
        synthetic=False, source="coingecko", seed=None, params={}, candle_provider="coingecko", acquired_at_unix=2_000
    )
    cohort = build_cohort(provenance=provenance)
    np.testing.assert_array_equal(cohort.g0, [0, 2])
    last_bar_close = 1_800
    assert cohort.t_end_unix == last_bar_close
    assert cohort.tradeable[0, 0]
    assert not cohort.tradeable[0, 1]
    assert cohort.open[0, 2] == cohort.close[0, 0]
    opening = cohort.open.copy()
    opening[0, 2] = 2.5  # A first-trade proxy differs from the last spot.
    with pytest.raises(ValueError, match="interval opens"):
        build_cohort(provenance=provenance, open=opening)


@pytest.mark.parametrize(
    ("synthetic", "provider", "source"),
    [
        (False, "synthetic", "synthetic/v1"),
        (True, "coingecko", "coingecko"),
        (False, "fixture", "Synthetic/v1"),
    ],
)
def test_provenance_rejects_contradictory_labels(synthetic: bool, provider: CandleProvider, source: str) -> None:
    with pytest.raises(ValueError, match="provenance"):
        Provenance(synthetic, source, None, {}, provider, acquired_at_unix=300)


@pytest.mark.parametrize("source", ["PumpSwap migrations", "solana-rpc"])
def test_coingecko_provider_is_independent_of_aggregate_source(source: str) -> None:
    provenance = Provenance(False, source, None, {}, "coingecko", acquired_at_unix=300)
    assert provenance.is_coingecko
    with pytest.raises(ValueError, match="requires its original acquisition timestamp"):
        Provenance(False, source, None, {}, "coingecko")


def test_fixture_provider_can_describe_synthetic_data() -> None:
    assert Provenance(True, "fixture", None, {}, "fixture").synthetic
