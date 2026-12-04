from typing import Any

import pytest

from placebo.interfaces.http.verdict import verdict


@pytest.mark.parametrize(
    ("changed", "expected", "reason"),
    [
        ({"n_attempts": 0}, "inconclusive", "no uncensored attempts"),
        ({"degenerate_null": True}, "inconclusive", "no spread"),
        ({"status": "unreliable: strata too small"}, "inconclusive", "unreliable"),
        ({"adjusted_significance_unattainable": True}, "inconclusive", "Monte Carlo resolution"),
        ({"adjusted_p_value": None}, "inconclusive", "undefined"),
        ({"adjusted_p_value": float("nan")}, "inconclusive", "undefined"),
        ({"status": "ok"}, "edge_survives_placebo", None),
        ({}, "edge_survives_placebo", None),
        ({"adjusted_p_value": 0.05}, "edge_survives_placebo", None),
        ({"adjusted_p_value": 0.05, "t_obs": -0.02}, "beats_placebo_unprofitable", None),
        ({"adjusted_p_value": 0.5}, "indistinguishable_from_luck", None),
        ({"t_obs": 0.0}, "beats_placebo_unprofitable", None),
        ({"t_obs": -0.15}, "beats_placebo_unprofitable", None),
        ({"t_obs": None}, "inconclusive", "The realistic mean is undefined."),
        ({"t_obs": float("nan")}, "inconclusive", "The realistic mean is undefined."),
        ({"t_obs": float("-inf")}, "inconclusive", "The realistic mean is undefined."),
        ({"t_obs": float("inf"), "adjusted_p_value": 0.5}, "inconclusive", "The realistic mean is undefined."),
        ({"t_obs": -0.15, "adjusted_p_value": 0.5}, "indistinguishable_from_luck", None),
    ],
)
def test_verdict(changed: dict[str, Any], expected: str, reason: str | None) -> None:
    options: dict[str, Any] = {
        "n_attempts": 20,
        "degenerate_null": False,
        "status": None,
        "adjusted_significance_unattainable": False,
        "adjusted_p_value": 0.049,
        "t_obs": 0.02,
    }
    result = verdict(**(options | changed))
    assert result.status == expected
    if reason is None:
        assert result.reason is None
    else:
        assert reason in (result.reason or "")
        assert reason in result.text
    if expected == "edge_survives_placebo":
        assert "5%" in result.text
        assert "Šidák" in result.text
