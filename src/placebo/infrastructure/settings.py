"""Runtime configuration, including the gitignored dotenv file."""

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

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
