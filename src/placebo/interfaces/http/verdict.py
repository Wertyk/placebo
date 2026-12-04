"""Serialize the shared placebo verdict for the HTTP API."""

from dataclasses import asdict

from placebo.domain.stats.verdict import ConclusiveStatus
from placebo.domain.stats.verdict import conclusive_verdict as interpret_conclusive_verdict
from placebo.domain.stats.verdict import verdict as interpret_verdict
from placebo.interfaces.http.schemas import Verdict


def verdict(  # noqa: PLR0913
    *,
    n_attempts: int,
    degenerate_null: bool,
    status: str | None,
    adjusted_significance_unattainable: bool,
    adjusted_p_value: float | None,
    t_obs: float | None,
) -> Verdict:
    result = interpret_verdict(
        n_attempts=n_attempts,
        degenerate_null=degenerate_null,
        status=status,
        adjusted_significance_unattainable=adjusted_significance_unattainable,
        adjusted_p_value=adjusted_p_value,
        t_obs=t_obs,
    )
    return Verdict(**asdict(result))


def conclusive_verdict(status: ConclusiveStatus) -> Verdict:
    return Verdict(**asdict(interpret_conclusive_verdict(status)))
