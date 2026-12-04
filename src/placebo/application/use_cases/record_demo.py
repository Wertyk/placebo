"""Publish the explicitly allowed aggregates from a run."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import time
from typing import Protocol, cast

from placebo.application.use_cases.run_strategy import RunResult
from placebo.domain.engine.ladder import LadderStep
from placebo.domain.spec.canonical import canonical_bytes
from placebo.domain.spec.model import StrategySpec
from placebo.domain.stats.placebo import PlaceboResult


class DemoWriter(Protocol):
    def __call__(self, path: Path, payload: dict[str, object], /) -> None: ...


def record_demo(result: RunResult, path: Path, *, write: DemoWriter, clock: Callable[[], float] = time) -> None:
    if result.diagnostic:
        raise ValueError("diagnostic runs cannot be recorded as demos")
    provenance = result.provenance
    evidence = result.evidence
    payload: dict[str, object] = {
        "spec_name": result.spec_name,
        "spec_sha256": provenance.spec_sha256,
        "spec": normalized_spec_document(result.spec),
        "recorded_at": datetime.fromtimestamp(clock(), UTC).isoformat(),
        "provenance": {
            **_fields(
                provenance,
                "label",
                "run_id",
                "spec_sha256",
                "cohort_fingerprint",
                "evaluation_fingerprint",
                "journal_anchor",
                "journal_anchor_reason",
                "diagnostic",
                "status",
                "git_sha",
                "dirty",
                "source_sha256",
                "coingecko_endpoints",
                "coingecko_dispatched_endpoints",
                "coingecko_calls",
                "coingecko_endpoints_complete",
                "fetched_at",
                "expires_at",
                "journal_spec_hashes",
            ),
            "semantics": _fields(
                provenance.semantics,
                "semantics_version",
                "semantics_sha256",
                "reference_sha256",
                "version_sha256",
                "spec_schema_sha256",
                "canonicalizer_sha256",
            ),
            **{
                key: _fields(head, "entry_count", "entry_hash") if head is not None else None
                for key, head in (
                    ("submitted_journal_head", provenance.submitted_journal_head),
                    ("journal_head", provenance.journal_head),
                )
            },
        },
        "ladder": {
            "steps": [
                {
                    **_fields(
                        step,
                        "label",
                        "mean_pnl_sol",
                        "total_pnl_sol",
                        "attempts",
                        "decisions",
                        "filled",
                        "unfilled",
                        "slippage_rejected",
                        "written_off",
                        "censored",
                        "pools_excluded",
                    ),
                    **ladder_step_details(step, result.spec),
                }
                for step in result.ladder.steps
            ],
            "no_trade_pool_count": result.ladder.no_trade_pool_count,
            "cost_sensitivity": _fields(
                result.ladder.cost_sensitivity,
                "mean_at_zero",
                "mean_at_one",
                "mean_at_two",
                "break_even_multiple",
                "break_even_status",
            ),
        },
        "placebo": {**_placebo_summary(result.placebo), "sidak_journal_anchor": provenance.journal_anchor},
        "evidence": {
            **_fields(
                evidence,
                "n_trials",
                "n_recomputed",
                "n_eff",
                "n_eff_status",
                "excluded_partial_bars",
                "subset_estimate",
                "covered_digests",
                "missing_digests",
            ),
            "dsr_journal_anchor": provenance.journal_anchor,
            "moments": _fields(evidence.moments, "n_periods", "sharpe", "skewness", "kurtosis", "degenerate"),
            "psr": _fields(evidence.psr, "probability", "benchmark", "moments_unstable", "status"),
            "dsr": _fields(evidence.dsr, "probability", "benchmark", "moments_unstable", "status"),
            "pbo": _fields(
                evidence.pbo,
                "status",
                "probability",
                "dropped_periods",
                "inactive_is_splits",
                "qualification",
                "subset_estimate",
                "covered_digests",
                "missing_digests",
            ),
        },
        "counts": _fields(
            result.counts,
            "pools_with_candles",
            "no_trade_pools",
            "survivors",
            "unknown_snapshots",
            "decisions",
            "attempts",
            "filled",
            "unfilled",
            "slippage_rejected",
            "written_off",
            "censored",
        ),
    }
    write(path, payload)


def _placebo_summary(result: PlaceboResult) -> dict[str, object]:
    mde = result.mde
    return {
        **_fields(
            result,
            "t_obs",
            "n_attempts",
            "replicates",
            "seed",
            "n_trials",
            "p_value",
            "adjusted_p_value",
            "degenerate_null",
            "raw_significance_unattainable",
            "adjusted_significance_unattainable",
            "collisions",
            "collision_rate",
            "later_matching_attempts",
            "later_matching_share",
            "status",
            "null_description",
        ),
        "mde": _fields(
            mde,
            "sol_per_attempt",
            "fraction_of_notional",
            "sidak_alpha",
            "sidak_sol_per_attempt",
            "sidak_fraction_of_notional",
            "method",
        )
        if mde is not None
        else None,
        "histogram": _fields(result.histogram, "bin_edges", "counts"),
        "strata": [
            _fields(
                stratum,
                "launch_bucket",
                "age",
                "population_size",
                "tercile_sizes",
                "used_fallback",
                "attempts",
                "later_matching_attempts",
            )
            for stratum in result.strata
        ],
    }


def _fields(source: object, *names: str) -> dict[str, object]:
    return {name: getattr(source, name) for name in names}


def normalized_spec_document(spec: StrategySpec) -> dict[str, object]:
    """Return canonical fields with the optional display name restored."""
    document = cast("dict[str, object]", json.loads(canonical_bytes(spec)))
    if spec.name is not None:
        document["name"] = spec.name
    return document


def ladder_step_details(step: LadderStep, spec: StrategySpec) -> dict[str, object]:
    return {
        "mean_fraction_of_notional": (
            step.mean_pnl_sol / (spec.size.notional_lamports / 1e9) if step.mean_pnl_sol is not None else None
        ),
        "assumptions": [{"key": key, "value": value, "source": source} for key, value, source in step.assumptions],
    }
