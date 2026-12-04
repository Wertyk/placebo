import asyncio
import json
from dataclasses import replace
from decimal import Decimal

import httpx
import numpy as np
import pytest

from placebo.application.use_cases.check_execution import check_execution
from placebo.domain.market.models import CursorPage
from placebo.infrastructure.solana.buy_calibration import SolanaBuyCalibration
from placebo.infrastructure.solana.rpc import SolanaRpc
from tests.application.use_cases.test_check_execution import FILLED_AT, SPEC, Tape, _buy, _cohort
from tests.unit.infrastructure.solana.test_buy_calibration import BUY, BUY_EXACT_QUOTE_V2, _key, _synthetic_buy


@pytest.mark.parametrize(
    ("sol_amounts", "convention", "matched"),
    [
        ((1.0125, 1.0125), "gross_wallet_spend", 2),
        ((1.0, 1.0), "curve_input", 2),
        ((1.0125, 1.0), None, 2),
        ((1.0, 1.015), None, 1),
    ],
)
def test_tape_calibrates_from_synthetic_finalized_transactions(
    sol_amounts: tuple[float, float], convention: str | None, matched: int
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
                        from_token_amount=Decimal(str(amount)),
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
        assert config["commitment"] == "finalized"
        seen.append(signature)
        return httpx.Response(200, json={"result": transactions[signature]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        rpc = SolanaRpc(client, "https://rpc.example.test", min_interval=0)
        report = asyncio.run(check_execution(SPEC, cohort, tape, rpc=SolanaBuyCalibration(rpc)))
    assert set(seen) == set(signatures)
    assert report.calibration.convention == convention
    assert (report.calibration.n_matched, report.calibration.n_read) == (matched, len(pools))
    assert report.summary.n_verified == (len(pools) if convention else 0)
    assert (report.summary.bar_open_vs_first_in_bar_buy_error_bp is not None) == (convention is not None)
