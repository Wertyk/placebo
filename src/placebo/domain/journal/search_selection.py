"""The fixed Batch 2 selection rule shared by publication and validation."""

from collections.abc import Callable, Iterable
from math import inf, isfinite

from placebo.domain.journal.chain import TrialStatus

_MIN_ATTEMPTS = 30
BATCH_2_SELECTION_RULE = (
    f"Highest finite t_obs among journal trials with status ok and at least {_MIN_ATTEMPTS} uncensored attempts. "
    "Break ties by ascending spec SHA-256."
)


def select_batch_2_winner[Trial](
    trials: Iterable[Trial], fields: Callable[[Trial], tuple[TrialStatus, int, float | None, str]]
) -> Trial | None:
    best = None
    best_key = (inf, "")
    for trial in trials:
        status, attempts, score, spec_sha256 = fields(trial)
        if status != "ok" or attempts < _MIN_ATTEMPTS or score is None or not isfinite(score):
            continue
        key = (-score, spec_sha256)
        if key < best_key:
            best, best_key = trial, key
    return best
