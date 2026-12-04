"""Read finalized PumpSwap buy evidence without persisting transaction data."""

from placebo.application.ports import BuyRead, BuyRequest
from placebo.application.ports_onchain import OnchainReadError
from placebo.infrastructure.solana.decode import decode_buy_amounts
from placebo.infrastructure.solana.rpc import RpcCallBudgetError, SolanaRpc

_MAX_TRANSACTION_VERSION = 1


class SolanaBuyEvidence:
    def __init__(self, rpc: SolanaRpc) -> None:
        self._rpc = rpc

    @property
    def rpc_attempts(self) -> int:
        return self._rpc.calls

    def read_buy(self, request: BuyRequest) -> BuyRead:
        try:
            transaction = self._rpc.call(
                "getTransaction",
                [
                    request.trade.tx_hash,
                    {
                        "commitment": "finalized",
                        "encoding": "json",
                        "maxSupportedTransactionVersion": _MAX_TRANSACTION_VERSION,
                    },
                ],
            )
        except RpcCallBudgetError:
            return "rpc_budget_exhausted"
        except OnchainReadError:
            return "unreadable"
        if transaction is None or (
            isinstance(transaction, dict)
            and type(version := transaction.get("version")) is int
            and version > _MAX_TRANSACTION_VERSION
        ):
            return "unreadable"
        return decode_buy_amounts(transaction, request) or "undecodable"
