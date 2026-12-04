"""Read finalized PumpSwap buy evidence without persisting transaction data."""

from placebo.application.ports import BuyAmounts, BuyRequest
from placebo.application.ports_onchain import OnchainReadError
from placebo.infrastructure.solana.decode import decode_buy_amounts
from placebo.infrastructure.solana.rpc import SolanaRpc


class SolanaBuyCalibration:
    def __init__(self, rpc: SolanaRpc) -> None:
        self._rpc = rpc

    def read_buy(self, request: BuyRequest) -> BuyAmounts | None:
        try:
            transaction = self._rpc.call(
                "getTransaction",
                [
                    request.trade.tx_hash,
                    {"commitment": "finalized", "encoding": "json", "maxSupportedTransactionVersion": 0},
                ],
            )
        except OnchainReadError:
            return None
        return decode_buy_amounts(transaction, request)
