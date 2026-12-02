# Placebo

Placebo — is your Solana trading edge real or luck?

## Verify a registration

From the source checkout, replace `<git_commit>` with the revision recorded in the published payload.

```sh
uv run placebo semantics manifest --commit <git_commit>
uv run placebo registry list
```

Compare the manifest with the payload's `semantics` object. In the registry output, `verified` means the authoritative
finalized transaction's memo matches the canonical payload, the forward window is valid, and the manifest and every
spec hash check out against the named commit. [Evaluation semantics v1](SEMANTICS_v1.md#s15-registration-manifest)

## Development

```sh
uv sync
uv run ruff check
uv run ruff format --check
uv run ty check
uv run lint-imports
uv run pytest
uv run pre-commit run --all-files
```

### CoinGecko data probe and fixtures

`uv run placebo probe --max-calls 60 --page-cap 5 --out .cache/data-probe.md` loads the key from
`.env` and measures live Solana coverage. The cap includes retries and the two
`/key` readings. The page cap applies to each age slice and the category sample.
The report contains derived evidence and public pool addresses.

CoinGecko responses are cached locally in `.cache/coingecko.sqlite3`.
The effective TTL is capped at 23 hours from response origin.
`COINGECKO_CACHE_MODE=record` fetches and records fresh responses.
`COINGECKO_CACHE_MODE=replay` serves unexpired recordings from SQLite in read-only mode.

Run `uv run placebo dev scrub <in> <out>` on a captured JSON response. For a cached
response, pass `.cache/coingecko.sqlite3` as `<in>` and the matching `origin_responses.key`
as `--request-key`. Keep raw recordings in `.cache/` and put only the scrubbed JSON
and its `.denylist` sidecar in `tests/fixtures/coingecko/`.

### Historical PumpSwap cohort

```sh
uv run placebo build-cohort --from 2026-12-01T12:00:00Z --to 2026-12-01T13:00:00Z \
  --cutoff 2026-12-02T13:15:00Z --max-calls 400
```

The migration window is half-open and the observation cutoff is a closed five-minute UTC boundary.
The default cutoff rounds `--to + 48h15m` up to that boundary. The 579-bar extension covers the example
strategies' 288-bar decision age, 288-bar hold, two one-bar execution latencies, and the final bar required by S8.
Use an explicit cutoff for another horizon, up to 150 days after `--from`.

The CLI prints the coverage census and saves an NPZ v5 archive in `.cache/cohorts/<fingerprint>.npz` when the
chain, candle and listing evidence cover the window. Repeat the command to reuse finalized RPC data and
unexpired chart and trade responses with an origin at or after the relevant close. The archive's 24-hour
ceiling uses its earliest CoinGecko origin. The origin is the request-send time minus HTTP `Age`, capped at
`Date` when present. CoinGecko's call cap counts HTTP attempts, including retries. The census includes those counts.
CoinGecko v4 archives require a rebuild. Synthetic v4 archives retain their original fingerprints.

The builder starts with two OHLCV calls per migration. Both specify the migrated mint and verify the returned
base and WSOL quote. The builder joins SOL prices from `currency=token` with volume from `currency=usd` by candle
start. Each chart pages backward from its oldest returned candle until it reaches the launch bar or returns an
empty page. A late start or two empty charts require completed trade-range evidence, one call per interval of up
to 30 days when the tape is empty. Every candle row runs through the common cutoff.

Megafilter cross-checks the finalized migration census in overlapping age queries anchored to absolute
creation times. Each slice can use up to 40 pages of 20 pools before retries. The report counts distinct
noncanonical addresses and marks unmatched addresses as unverified when source coverage is incomplete.
Listings can display WSOL on either side. An unmatched canonical pool blocks publication unless its finalized
creation transaction, signature index and slot time agree it was created outside the window.
Repeat `--authority PUBKEY` to scan additional historical withdrawal authorities.

Reserve snapshots use one multi-pool call per batch of up to 50. A reported reserve at or below $1 counts as
dead. A reserve older than 15 minutes at build time counts as unknown. Unknown statuses are recorded in the
archive and excluded from the naive-survivors step. Replay prints the census and withholds the archive because
the fresh listing is unavailable. Eligibility comes from finalized migrations.

The live run for the window above found the same 19 canonical pools in both sources, all with candles and
zero coverage gaps. It used 51 CoinGecko HTTP attempts and 4 Solana RPC attempts.
