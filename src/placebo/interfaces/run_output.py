"""Price-safe JSON representation of a run."""

from dataclasses import asdict

from placebo.application.use_cases.run_strategy import RunResult
from placebo.domain.semantics.reference_v1 import Trade


def _modeled_trade(trade: Trade) -> dict[str, object]:
    return {
        "pool_id": trade.pool_id,
        "decision_bar": trade.decision_bar,
        "entry_fill_bar": trade.entry_fill_bar,
        "exit_decision_bar": trade.exit_decision_bar,
        "exit_fill_bar": trade.exit_fill_bar,
        "entry_price": trade.entry_price,
        "exit_price": trade.exit_price,
        "tokens": trade.tokens,
        "entry_fee_sol": trade.entry_fee_sol,
        "exit_fee_sol": trade.exit_fee_sol,
        "entry_base_fee_sol": trade.entry_base_fee_sol,
        "exit_base_fee_sol": trade.exit_base_fee_sol,
        "entry_priority_fee_sol": trade.entry_priority_fee_sol,
        "exit_priority_fee_sol": trade.exit_priority_fee_sol,
        "net_pnl_sol": trade.net_pnl_sol,
        "outcome": trade.outcome,
    }


def run_document(result: RunResult) -> dict[str, object]:
    strategy = result.strategy
    anchor = result.provenance.journal_anchor
    return {
        "provenance": asdict(result.provenance),
        "status": result.status,
        "diagnostic": result.diagnostic,
        "spec_name": result.spec_name,
        "computed_by": "Placebo",
        "strategy": {
            "execution_prices_computed_by": "Placebo",
            "trades": [_modeled_trade(trade) for trade in strategy.trades],
            "decisions": strategy.decisions,
            "filled": strategy.filled,
            "unfilled": strategy.unfilled,
            "slippage_rejected": strategy.slippage_rejected,
            "written_off": strategy.written_off,
            "censored": strategy.censored,
            "attempts": [
                {
                    "pool_id": attempt.pool_id,
                    "decision_bar": attempt.decision_bar,
                    "global_decision_bar": attempt.global_decision_bar,
                    "settlement": _modeled_trade(attempt.settlement)
                    if isinstance(attempt.settlement, Trade)
                    else attempt.settlement,
                }
                for attempt in strategy.attempts
            ],
        },
        "ladder": asdict(result.ladder),
        "placebo": {**asdict(result.placebo), "sidak_journal_anchor": anchor},
        "evidence": {**asdict(result.evidence), "dsr_journal_anchor": anchor},
        "calendar": asdict(result.calendar),
        "series": asdict(result.series),
        "journal": asdict(result.journal) if result.journal is not None else None,
        "counts": asdict(result.counts),
    }
