from placebo.domain.semantics.version import SEMANTICS_VERSION
from placebo.interfaces.http.rate_limit import DEFAULT_RATES, TokenBuckets
from placebo.interfaces.http.run_store import RunStore
from placebo.interfaces.http.schemas import LedgerMetadata, TradeLedger


def test_run_bucket_refills_at_six_seconds_despite_intermediate_retries() -> None:
    now = 0
    limiter = TokenBuckets(DEFAULT_RATES, lambda: now)
    for _ in range(3):
        assert limiter.retry_after("client", "run") is None
    for second in range(1, 6):
        now = second
        assert limiter.retry_after("client", "run") is not None
    now = 6
    assert limiter.retry_after("client", "run") is None


def test_client_bucket_eviction_is_bounded() -> None:
    limiter = TokenBuckets(DEFAULT_RATES, lambda: 10, capacity=2)
    for _ in range(DEFAULT_RATES["run"].burst):
        assert limiter.retry_after("first", "run") is None
    assert limiter.retry_after("first", "run") == 6  # noqa: PLR2004
    assert limiter.retry_after("second", "run") is None
    assert limiter.retry_after("third", "run") is None
    assert limiter.retry_after("first", "run") is None


def test_ledger_evicts_least_recently_used_and_expires() -> None:
    now = 0.0
    store = RunStore(lambda: now, capacity=2, ttl=20)
    ledger = TradeLedger(
        provenance=LedgerMetadata(
            semantics_version=SEMANTICS_VERSION,
            git_sha="a" * 40,
            dirty=False,
            run_id="run",
            label="synthetic",
            cohort_fingerprint="b" * 64,
        ),
        rows=(),
    )
    store.put("a", ledger)
    store.put("b", ledger)
    assert store.get("a") is ledger
    now = 5
    store.put("c", ledger)
    assert store.get("b") is None
    assert store.get("a") is ledger
    now = 20
    assert store.get("a") is None
    assert store.get("c") is ledger
