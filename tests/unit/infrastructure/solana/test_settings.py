from pathlib import Path

import pytest

from placebo.infrastructure.solana.settings import DEFAULT_MIN_INTERVAL_SECONDS, PUBLIC_RPC_URL, SolanaSettings


def test_mainnet_default_and_environment_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SOLANA_RPC_URL", raising=False)
    monkeypatch.delenv("SOLANA_RPC_MIN_INTERVAL_SECONDS", raising=False)
    settings = SolanaSettings()
    assert settings.rpc_url.get_secret_value() == PUBLIC_RPC_URL
    assert settings.rpc_min_interval_seconds == DEFAULT_MIN_INTERVAL_SECONDS

    (tmp_path / ".env").write_text("SOLANA_RPC_URL=https://dotenv.example\n", encoding="utf-8")
    assert SolanaSettings().rpc_url.get_secret_value() == "https://dotenv.example"

    monkeypatch.setenv("SOLANA_RPC_URL", "https://rpc.example")
    monkeypatch.setenv("SOLANA_RPC_MIN_INTERVAL_SECONDS", "1.25")
    settings = SolanaSettings()
    assert settings.rpc_url.get_secret_value() == "https://rpc.example"
    assert settings.rpc_min_interval_seconds == float("1.25")

    monkeypatch.setenv("SOLANA_RPC_URL", "")
    assert SolanaSettings().rpc_url.get_secret_value() == PUBLIC_RPC_URL
