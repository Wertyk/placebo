"""A canonical PumpSwap pool and its migration-time effective reserves."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

WSOL_MINT = "So11111111111111111111111111111111111111112"
MAINNET_GENESIS_HASH = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d"
WSOL_DECIMALS = 9
_MAX_DECIMALS = 18

type MigrationMode = Literal["standard", "mayhem"]
type MigrationInstruction = Literal["migrate", "migrate_v2"]


@dataclass(frozen=True, slots=True)
class Migration:
    """The opening reserves use raw token units and include the signed boost offset."""

    pool_address: str
    base_mint: str
    quote_mint: str
    migration_signature: str
    slot: int
    block_time: datetime
    q0_lamports: int
    b0_raw: int
    base_decimals: int
    quote_decimals: int
    mode: MigrationMode
    instruction: MigrationInstruction
    withdraw_authority: str

    def __post_init__(self) -> None:
        for field in ("pool_address", "base_mint", "quote_mint", "migration_signature", "withdraw_authority"):
            value = getattr(self, field)
            if type(value) is not str or not value:
                raise ValueError(f"{field} must be a nonempty string")
        if self.quote_mint != WSOL_MINT or self.base_mint == self.quote_mint:
            raise ValueError("migration requires a distinct base mint and a WSOL quote mint")
        if type(self.slot) is not int or self.slot < 0:
            raise ValueError("slot must be a nonnegative integer")
        if not isinstance(self.block_time, datetime) or self.block_time.utcoffset() != timedelta(0):
            raise ValueError("block_time must be timezone-aware UTC")
        for field in ("q0_lamports", "b0_raw"):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        for field in ("base_decimals", "quote_decimals"):
            value = getattr(self, field)
            if type(value) is not int or not 0 <= value <= _MAX_DECIMALS:
                raise ValueError(f"{field} must be an integer between 0 and {_MAX_DECIMALS}")
        if self.quote_decimals != WSOL_DECIMALS:
            raise ValueError(f"quote_decimals must be {WSOL_DECIMALS} for WSOL")
        if self.mode not in ("standard", "mayhem"):
            raise ValueError("mode must be standard or mayhem")
        if self.instruction not in ("migrate", "migrate_v2"):
            raise ValueError("instruction must be migrate or migrate_v2")
