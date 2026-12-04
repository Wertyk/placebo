import asyncio
import json
from dataclasses import replace
from decimal import Decimal

import httpx
import numpy as np
import pytest

from placebo.application.use_cases.check_execution import check_execution
from placebo.domain.engine.execution_check import TapeSolMatches
from placebo.domain.market.models import CursorPage
from placebo.infrastructure.solana.buy_evidence import SolanaBuyEvidence
from placebo.infrastructure.solana.rpc import SolanaRpc
from tests.application.use_cases.test_check_execution import FILLED_AT, SPEC, Tape, _buy, _cohort
from tests.unit.infrastructure.solana.test_buy_evidence import BUY, BUY_EXACT_QUOTE_V2, _key, _synthetic_buy


@pytest.mark.parametrize(
    ("sol_amounts", "matches"),
    [
        (("1.0125", "1.0125"), TapeSolMatches(2, 0, 0, 0)),
        (("1.0", "1.0"), TapeSolMatches(0, 2, 0, 0)),
        (("1.0125", "1.0002"), TapeSolMatches(1, 0, 1, 0)),
        (("1.0", "1.015"), TapeSolMatches(0, 1, 0, 1)),
    ],
)
def test_chain_read_verifies_both_buys_and_only_uses_tape_sol_for_counts(
    sol_amounts: tuple[str, str], matches: TapeSolMatches
) -> None:
    pools = ("pool-0", "pool-1")
    signatures = ("2" * 87, "3" * 87)
    base = _key(4)
    transactions = {
        signature: _synthetic_buy(form, pool_id=_key(ident), signature=signature)
        for signature, form, ident in zip(signatures, (BUY, BUY_EXACT_QUOTE_V2), (1, 21), strict=True)
    }
    cohort = _cohort(len(pools))
    pool_ids = tuple(_key(ident) for ident in (1, 21))
    cohort = replace(
        cohort,
        pool_ids=pool_ids,
        base_decimals=np.full_like(cohort.base_decimals, 6),
        provenance=replace(cohort.provenance, fingerprint=""),
    )
    tape = Tape(
        {
            (pool, None): CursorPage(
                (
                    replace(
                        _buy(FILLED_AT, 0, block=100),
                        tx_hash=signature,
                        to_token_address=base,
                        from_token_amount=Decimal(amount),
                        to_token_amount=Decimal("9.900990"),
                    ),
                )
            )
            for pool, signature, amount in zip(pool_ids, signatures, sol_amounts, strict=True)
        },
        base_mint=base,
    )
    seen = []

    def respond(request: httpx.Request) -> httpx.Response:
        call = json.loads(request.content)
        assert call["method"] == "getTransaction"
        signature, config = call["params"]
        assert config == {"commitment": "finalized", "encoding": "json", "maxSupportedTransactionVersion": 1}
        seen.append(signature)
        return httpx.Response(200, json={"result": transactions[signature]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        rpc = SolanaRpc(client, "https://rpc.example.test", min_interval=0)
        report = asyncio.run(check_execution(SPEC, cohort, tape, rpc=SolanaBuyEvidence(rpc)))
    assert seen == [signature for _, signature in sorted(zip(pool_ids, signatures, strict=True))]
    assert report.tape_sol_matches == matches
    assert report.rpc_http_attempts == len(pools)
    assert report.summary.n_verified == len(pools)
    assert report.summary.gross_price_error_bp is not None
    assert report.summary.curve_price_error_bp is not None
    # The reconstructed quote reserve is sqrt(100 SOL * 10,000 tokens) at an open of 1.
    # A 1 SOL curve input has unit price 1.001, and both buys return 9.900990 tokens.
    expected_error = 10_000 * (1.001 * 9.900990 - 1)
    assert report.summary.gross_price_error_bp.median_abs_bp == pytest.approx(expected_error)
    assert report.summary.curve_price_error_bp.median_abs_bp == pytest.approx(expected_error)
