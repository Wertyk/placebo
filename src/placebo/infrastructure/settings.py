"""Runtime configuration, including the gitignored dotenv file."""

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from placebo.application.use_cases.refresh_cohort import RefreshPolicy
from placebo.domain.cohort.model import COINGECKO_COHORT_MAX_AGE_SECONDS
from placebo.infrastructure.cache.sqlite_ttl import MAX_AGE_SECONDS
from placebo.infrastructure.coingecko.client import CacheMode


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True, hide_input_in_errors=True
    )

    coingecko_api_key: SecretStr | None = Field(default=None, repr=False)
    coingecko_rpm: int = Field(default=450, ge=1)
    coingecko_timeout_seconds: float = Field(default=15, gt=0, allow_inf_nan=False)
    coingecko_max_attempts: int = Field(default=3, ge=1, le=8)
    coingecko_cache_mode: CacheMode = "live"
    coingecko_cache_ttl_seconds: int = Field(default=MAX_AGE_SECONDS, ge=1, le=MAX_AGE_SECONDS)


_REFRESH_DEFAULTS = RefreshPolicy()


class CohortRefreshSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PLACEBO_COHORT_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    start_days: int | None = Field(default=_REFRESH_DEFAULTS.start_days, ge=1, le=150)
    end_days: int | None = Field(default=_REFRESH_DEFAULTS.end_days, ge=0, le=149)
    cutoff_lag_seconds: int = Field(default=_REFRESH_DEFAULTS.cutoff_lag_seconds, ge=0)
    refresh_after_seconds: int = Field(
        default=_REFRESH_DEFAULTS.refresh_after_seconds, gt=0, lt=COINGECKO_COHORT_MAX_AGE_SECONDS
    )
    retry_seconds: int = Field(default=_REFRESH_DEFAULTS.retry_seconds, gt=0)
    reserve_calls: int = Field(default=_REFRESH_DEFAULTS.reserve_calls, ge=0)
    max_calls: int = Field(default=_REFRESH_DEFAULTS.max_calls, gt=0)

    @model_validator(mode="after")
    def validate_window(self) -> CohortRefreshSettings:
        try:
            window = self.policy().window(0)
        except OverflowError, OSError:
            raise ValueError("cohort cutoff lag is out of range") from None
        window.validate(window.t_end)
        return self

    def policy(self) -> RefreshPolicy:
        return RefreshPolicy(**self.model_dump())


class SolanaCacheSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PLACEBO_SOLANA_CACHE_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    max_age_seconds: int = Field(default=7 * 86400, ge=0)
    max_bytes: int = Field(default=300_000_000, ge=0)


class WalletRegistrationSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=False, hide_input_in_errors=True
    )

    placebo_wallet_registration: bool = False

    @field_validator("placebo_wallet_registration", mode="before")
    @classmethod
    def parse_wallet_flag(cls, value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            if value.lower() == "true":
                return True
            if value.lower() in {"", "false"}:
                return False
        raise ValueError("expected true or false")


class WalletAuditSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PLACEBO_WALLET_AUDIT_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    daily_calls: int = Field(default=1_000, ge=1)
