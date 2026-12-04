"""Judge-facing interpretation of the primary placebo evidence."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

type ConclusiveStatus = Literal["edge_survives_placebo", "beats_placebo_unprofitable", "indistinguishable_from_luck"]


@dataclass(frozen=True, slots=True)
class Verdict:
    status: Literal["inconclusive"] | ConclusiveStatus
    text: str
    reason: str | None = None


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
    elif adjusted_p_value <= _ALPHA:
        return conclusive_verdict("edge_survives_placebo" if t_obs > 0 else "beats_placebo_unprofitable")
    else:
        return conclusive_verdict("indistinguishable_from_luck")
    return inconclusive_verdict(reason)


def inconclusive_verdict(reason: str) -> Verdict:
    return Verdict(status="inconclusive", reason=reason, text=f"Inconclusive. {reason}")


def conclusive_verdict(status: ConclusiveStatus) -> Verdict:
    text = {
        "edge_survives_placebo": (
            "The edge survives this placebo test. Evidence at 5% after the Šidák adjustment, not a guarantee."
        ),
        "beats_placebo_unprofitable": (
            "The strategy beats the placebo at 5% after the Šidák adjustment but still loses money."
        ),
        "indistinguishable_from_luck": "The result is indistinguishable from luck at 5% after the Šidák adjustment.",
    }
    return Verdict(status=status, text=text[status])
