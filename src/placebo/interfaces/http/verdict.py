"""Judge-facing interpretation of the primary placebo evidence."""

from math import isfinite

from placebo.interfaces.http.schemas import Verdict

_ALPHA = 0.05


def verdict(  # noqa: PLR0913
    *,
    n_attempts: int,
    degenerate_null: bool,
    status: str | None,
    adjusted_significance_unattainable: bool,
    adjusted_p_value: float | None,
    t_obs: float | None,
) -> Verdict:
    """Read the adjusted placebo p-value together with the sign of the realistic mean.

    The placebo compares selection against matched random picks. Beating the placebo while
    losing money after modelled costs is not a profitable edge, so it gets its own status.
    """
    if n_attempts == 0:
        reason = "The strategy produced no uncensored attempts."
    elif t_obs is None or not isfinite(t_obs):
        reason = "The realistic mean is undefined."
    elif degenerate_null:
        reason = "The placebo distribution has no spread."
    elif status not in (None, "ok"):
        reason = f"The placebo result is {status}."
    elif adjusted_significance_unattainable:
        reason = "The Monte Carlo resolution cannot reach 5% significance after the Šidák adjustment."
    elif adjusted_p_value is None or not isfinite(adjusted_p_value):
        reason = "The adjusted p-value is undefined."
    elif adjusted_p_value < _ALPHA and t_obs <= 0:
        return Verdict(
            status="beats_placebo_unprofitable",
            text=(
                "The selection beats this placebo test at 5% after the Šidák adjustment, but the realistic mean "
                "is not positive. No profitable edge."
            ),
        )
    elif adjusted_p_value < _ALPHA:
        return Verdict(
            status="edge_survives_placebo",
            text="The edge survives this placebo test. Evidence at 5% after the Šidák adjustment, not a guarantee.",
        )
    else:
        return Verdict(
            status="indistinguishable_from_luck",
            text="The result is indistinguishable from luck at 5% after the Šidák adjustment.",
        )
    return Verdict(status="inconclusive", reason=reason, text=f"Inconclusive. {reason}")
