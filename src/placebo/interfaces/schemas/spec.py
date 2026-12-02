"""Pydantic declarations for exporting the editor's JSON Schema."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from placebo.domain.spec.model import (
    DEFAULT_LATENCY_BARS,
    DEFAULT_PRIORITY_FEE_LAMPORTS,
    MAX_CONDITIONS,
    MAX_NAME_LENGTH,
    MAX_RAW_CONDITIONS,
    MAX_SAFE_INTEGER,
    MIN_CONDITIONS,
    Operator,
)

SafeInt = Annotated[int, Field(strict=True, ge=-MAX_SAFE_INTEGER, le=MAX_SAFE_INTEGER)]
PositiveInt = Annotated[int, Field(strict=True, ge=1, le=MAX_SAFE_INTEGER)]
NonnegativeInt = Annotated[int, Field(strict=True, ge=0, le=MAX_SAFE_INTEGER)]


class _SpecSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True, frozen=True)


class UniverseSchema(_SpecSchema):
    kind: Literal["pumpswap_graduates"]
    max_age_bars: PositiveInt


class _ConditionSchema(_SpecSchema):
    op: Operator
    v: SafeInt


class ParameterlessConditionSchema(_ConditionSchema):
    f: Literal["age", "since_launch"]


class WindowConditionSchema(_ConditionSchema):
    f: Literal["ret", "vol", "dd"]
    n: PositiveInt


class VolumeRatioConditionSchema(_ConditionSchema):
    f: Literal["vol_ratio"]
    n: PositiveInt
    m: PositiveInt


ConditionSchema = Annotated[
    ParameterlessConditionSchema | WindowConditionSchema | VolumeRatioConditionSchema, Field(discriminator="f")
]


class EntrySchema(_SpecSchema):
    all: list[ConditionSchema] = Field(
        min_length=MIN_CONDITIONS,
        max_length=MAX_RAW_CONDITIONS,
        description=f"At most {MAX_CONDITIONS} conditions may remain after normalization.",
    )


class ExitSchema(_SpecSchema):
    tp_bp: PositiveInt
    sl_bp: Annotated[int, Field(strict=True, ge=1, le=10_000)]
    max_hold_bars: PositiveInt


class SizeSchema(_SpecSchema):
    notional_lamports: PositiveInt


class ImpactSchema(_SpecSchema):
    model: Literal["cpmm_pool_open_k"]


class ExecutionSchema(_SpecSchema):
    latency_bars: PositiveInt = DEFAULT_LATENCY_BARS
    pool_fee_bp: Annotated[int, Field(strict=True, ge=0, le=10_000)]
    priority_fee_lamports: NonnegativeInt = DEFAULT_PRIORITY_FEE_LAMPORTS
    max_entry_slippage_bp: PositiveInt
    impact: ImpactSchema


class StrategySpecSchema(_SpecSchema):
    model_config = ConfigDict(
        json_schema_extra={"description": "Editor input shape exposed through model_json_schema()."}
    )

    dsl: Literal["placebo/v1"]
    name: str = Field(max_length=MAX_NAME_LENGTH, default_factory=str)
    universe: UniverseSchema
    entry: EntrySchema
    exit: ExitSchema
    size: SizeSchema
    exec: ExecutionSchema
