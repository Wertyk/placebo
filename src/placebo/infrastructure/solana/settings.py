"""Settings specific to Solana RPC."""

from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

PUBLIC_RPC_URL = "https://api.mainnet-beta.solana.com"
DEFAULT_MIN_INTERVAL_SECONDS = 0.55


class SolanaSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SOLANA_", env_file=".env", extra="ignore")

    rpc_url: SecretStr = SecretStr(PUBLIC_RPC_URL)
    rpc_min_interval_seconds: float = Field(default=DEFAULT_MIN_INTERVAL_SECONDS, ge=0, allow_inf_nan=False)

    @field_validator("rpc_url", mode="before")
    @classmethod
    def use_default_for_empty_url(cls, value: object) -> object:
        return PUBLIC_RPC_URL if value == "" else value


class SolanaSigningSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SOLANA_", env_file=".env", env_ignore_empty=True, extra="ignore")

    keypair_path: Path | None = None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Accept the keypair path only from the project's .env."""
        return (dotenv_settings,)
