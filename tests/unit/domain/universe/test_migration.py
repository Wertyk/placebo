from datetime import UTC, datetime
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from placebo.domain.universe.migration import WSOL_DECIMALS, WSOL_MINT, Migration


@given(reserves=st.integers(min_value=1), decimals=st.integers(min_value=0, max_value=18))
def test_preserves_integer_reserves_and_decimals(reserves: int, decimals: int) -> None:
    result = Migration(
        "pool",
        "base",
        WSOL_MINT,
        "signature",
        0,
        datetime.now(UTC),
        reserves,
        reserves,
        decimals,
        WSOL_DECIMALS,
        "standard",
        "migrate_v2",
        "authority",
    )
    assert result.q0_lamports == result.b0_raw == reserves
    assert result.base_decimals == decimals
    assert result.quote_decimals == WSOL_DECIMALS


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("slot", True),
        ("q0_lamports", 1.0),
        ("b0_raw", 0),
        ("quote_decimals", 19),
        ("quote_decimals", 6),
        ("base_decimals", False),
    ],
)
def test_integer_invariants(field: str, value: object) -> None:
    values = {"slot": 0, "q0_lamports": 1, "b0_raw": 1, "base_decimals": 6, "quote_decimals": 9}
    values[field] = cast("int", value)
    with pytest.raises(ValueError, match=field):
        Migration(
            "pool",
            "base",
            WSOL_MINT,
            "signature",
            values["slot"],
            datetime.now(UTC),
            values["q0_lamports"],
            values["b0_raw"],
            values["base_decimals"],
            values["quote_decimals"],
            "standard",
            "migrate_v2",
            "authority",
        )


@pytest.mark.parametrize("timestamp", ["2026-12-02T09:00", "2026-12-02T09:00+01:00"])
def test_requires_utc(timestamp: str) -> None:
    with pytest.raises(ValueError, match="UTC"):
        Migration(
            "pool",
            "base",
            WSOL_MINT,
            "signature",
            0,
            datetime.fromisoformat(timestamp),
            1,
            1,
            6,
            9,
            "standard",
            "migrate_v2",
            "authority",
        )
