# Placebo

Placebo tests whether a memecoin trading rule on Solana PumpSwap graduates has an edge or got lucky. It
backtests the full cohort, including dead pools, with modelled execution costs. It compares the rule with
matched placebo trades and adjusts for every variant recorded in the trial journal. For each registered
payload, pre-registration on Solana fixes the strategy rules and evaluation cutoff before the forward cohort
launches. Placebo is for traders and researchers who build these rules and judges who check the claims.

## Live demo

[Open the live lab](https://placebo-edge-or-luck.fly.dev) for the recorded demo, a daily real PumpSwap cohort rebuilt from CoinGecko, synthetic seeds, the Solana registry and browser registration. The daily cohort appears after its first successful build.

[Watch the demo video](https://youtu.be/YWLXSPtKNCM) (2:17, English subtitles). It covers the honesty ladder, the
placebo test, the 54-variant search, the Solana registration and the final forward results.
The same video is in this repository as [demo.mp4](demo.mp4), with English subtitles in [demo.srt](demo.srt). The
pitch deck is available as [PDF](placebo-deck.pdf) and [PPTX](placebo-deck.pptx).

## Screenshots

![Landing page showing the recorded strategy](media/landing.png)

Landing. Recorded demo `grad-vol-spike`. Run `c77d7105ff64716efe44ab14be70f7a97f5ab3bfa44b1b7f04eee6929b89dd46`.
Cohort `68eb48d57a99c2324987f5e863a1d769c480e8d3a0cc4f2beacf3d6d283bb36e`.

![Lab showing the verdict, smallest detectable edge and honesty ladder](media/lab.png)

Lab. Verdict, smallest detectable edge and honesty ladder for `grad-vol-spike`.
Run `c77d7105ff64716efe44ab14be70f7a97f5ab3bfa44b1b7f04eee6929b89dd46`.
Cohort `68eb48d57a99c2324987f5e863a1d769c480e8d3a0cc4f2beacf3d6d283bb36e`.

![Batch 2 search heatmap and selected strategy](media/search.png)

Volume-spike panel from the 54-variant batch-2 search, with the rule-selected winner and the “discovery that wasn’t.”
Journal head `f1824ae196e7ee059f5777d96f32df6aa52a715f11e5d72a887c8577a12ca49a`.
Cohort `68eb48d57a99c2324987f5e863a1d769c480e8d3a0cc4f2beacf3d6d283bb36e`.

![Registry page showing the final forward result of batch 1](media/registry.png)

Registry. Final forward result of `batch-1` at the registered cutoff, with verified evaluator code and the verdict for each strategy. Payload
`1bc09db8adf7fe97d96697e368d5ef8fea945bd722cf1342a04c425c7615de93`.
Transaction `63WmHRzZiis411XF8RJQWZxPcxeuzWQDdHp2By8e4AT4NMy6QYKtMn8Fb2yDuyGKPpJsYzWc1b3CNorydb9rvBNB`.

Every chart and result built from market data carries CoinGecko and GeckoTerminal attribution, visible in all four
screenshots.

Powered by [CoinGecko API](https://www.coingecko.com/en/api) · On-chain data provided by
[GeckoTerminal](https://www.geckoterminal.com)

## Quick start

Install Git and `uv`. The checkout pins Python 3.15.2 in [.python-version](.python-version), and `uv` can install it.

```sh
git clone https://github.com/Wertyk/placebo.git
cd placebo
uv sync
uv run placebo serve
```

Open http://127.0.0.1:8000. Without a CoinGecko key you can use the landing page, load the recorded demo or run
synthetic data in the lab, and browse the saved search results. The registry page and the search page’s live
registration badge need a working Solana mainnet RPC with finalized registry history back to activation. With
`SOLANA_RPC_URL` unset or empty, Placebo uses Solana’s public RPC at `https://api.mainnet-beta.solana.com`. It
verified both published batches in the quick-start check. If it is rate-limited or misses history, set
`SOLANA_RPC_URL` to a mainnet endpoint with that history.

In another terminal, from the checkout, run the synthetic control and verify the published registrations.

```sh
uv run placebo run --spec specs/examples/control.json --synthetic-seed 123
uv run placebo registry list
uv run placebo semantics manifest --commit 4ffd49fcda385557286ca9adb0409cabf230bee3
```

The manifest example uses the commit in [the batch-2 payload](registry/batch-2.json). Use the commit in the
[batch-1 payload](registry/batch-1.json) to check that batch’s manifest.

### Acquire real data

Copy the template with `cp .env.example .env` and set `COINGECKO_API_KEY` in the local `.env`. The cohort
builder uses CoinGecko’s paid API. Use Analyst or above for Megafilter and the trade-range check.
[CoinGecko endpoint access](https://docs.coingecko.com/reference/endpoint-overview)

```sh
uv run placebo build-cohort --from 2026-12-01T12:00:00Z --to 2026-12-01T13:00:00Z \
  --cutoff 2026-12-02T13:15:00Z --max-calls 400
uv run placebo run --spec specs/examples/control.json --cohort COHORT_FINGERPRINT
uv run placebo forward batch-1
```

Replace `COHORT_FINGERPRINT` with the fingerprint printed by the builder. Builds vary with the window, cache,
paging and retries. The forward command can cover a much larger window. Its default budget is 40,000 CoinGecko
attempts, with up to 8 pool candle reads in flight. It defaults to an observation time 15 minutes behind the current time, rounded down
to a candle boundary. [Forward options and archive reuse](registry/README.md#forward-evaluations)

## Run with Docker

Build from a fresh clone of the public repository. Keep its `.git` directory and build from the published commit
you want wallet registrations to reference. The container runs one web process and a supervised cohort refresher.
Wallet registration also requires a clean checkout with the frozen v1 manifest.

```sh
cp .env.example .env
docker build -t placebo .
docker run --env-file .env -p 8080:8080 -v placebo-data:/data placebo
```

Open http://127.0.0.1:8080. The recorded demo, synthetic lab, saved search, terms and privacy pages work without
a CoinGecko key. The registry and live registration badges use the Solana RPC. The HTTP service answers
`GET /healthz` independently of the RPC and the cache.

With an Analyst or higher CoinGecko key, the refresher checks the newest valid real archive at startup. It rebuilds
when the archive reaches 20 hours from its earliest response origin or when no real archive is available. The cutoff
is 15 minutes behind the current time, rounded down to five minutes. The default exclusive migration bound is
48 hours and 15 minutes before cutoff (`DEFAULT_HORIZON`, or 579 five-minute bars), giving the example
strategies their full evaluation horizon. The inclusive bound is three days earlier. The lab selects the newest
valid real archive when it opens.

The daemon and `cohort refresh --once` share a cache lock from the archive and quota checks through publication.
The cap includes the single `/key` probe. The refresher persists its allowance and retry deadline before spending
and pauses paid checks at the reserve until the next UTC calendar month. Run
`uv run placebo cohort refresh --reset-budget` after confirming the account has more headroom. Add `--once` to
check the schedule immediately after the reset. A complete build publishes alongside the previous archive and
schedules its next check from acquisition time. Failures wait for the retry interval.

Housekeeping purges expired market data and prunes the reconstructible Solana cache on startup and every five minutes,
even when builds are disabled. The container keeps the cache in `/data/cache`. Run
`uv run placebo cohort refresh --once` for one purge and scheduled check. It exits nonzero if the purge or an
attempted refresh fails. The current refresh state is available in `/api/status`.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `COINGECKO_API_KEY` | Unset | Paid API key for the refresher and data commands. |
| `SOLANA_RPC_URL` | Public Solana mainnet RPC | Migration scans, registry reads and unsigned registration. Set a mainnet RPC with finalized history for deployment. |
| `SOLANA_RPC_MIN_INTERVAL_SECONDS` | `0.55` | Minimum time between Solana RPC attempts. |
| `COINGECKO_RPM` | `450` | CoinGecko request pacing per minute. |
| `COINGECKO_TIMEOUT_SECONDS` | `15` | CoinGecko HTTP timeout in seconds. |
| `COINGECKO_MAX_ATTEMPTS` | `3` | Per-request attempt limit. The refresher's usage check uses one attempt. |
| `COINGECKO_CACHE_MODE` | `live` | Use `live` or `record` for refreshes. `replay` allows only local cache reads. |
| `COINGECKO_CACHE_TTL_SECONDS` | `86400` | Response cache TTL. The effective read TTL is capped at 23 hours. |
| `PLACEBO_CACHE_DIR` | `.cache` locally, `/data/cache` in Docker | Cache for cohort archives, API responses and Solana scan data. |
| `PLACEBO_COHORT_START_DAYS` | Unset | Override the inclusive migration bound in days before cutoff. |
| `PLACEBO_COHORT_END_DAYS` | Unset | Override the exclusive migration bound in days before cutoff. |
| `PLACEBO_COHORT_CUTOFF_LAG_SECONDS` | `900` | Lag applied before rounding the cutoff down to five minutes. |
| `PLACEBO_COHORT_REFRESH_AFTER_SECONDS` | `72000` | Archive age that triggers a fresh build. |
| `PLACEBO_COHORT_RETRY_SECONDS` | `1800` | Time to wait after a failed or skipped build. |
| `PLACEBO_COHORT_RESERVE_CALLS` | `60000` | Monthly calls reserved for the final forward evaluation. |
| `PLACEBO_COHORT_MAX_CALLS` | `12000` | CoinGecko HTTP attempt cap per refresh, including the usage probe. |
| `PLACEBO_WALLET_AUDIT_DAILY_CALLS` | `1000` | Daily CoinGecko HTTP attempt cap for hosted wallet audits. |
| `PLACEBO_SOLANA_CACHE_MAX_AGE_SECONDS` | `604800` | Maximum age for cached Solana RPC entries. |
| `PLACEBO_SOLANA_CACHE_MAX_BYTES` | `300000000` | Total size cap for cached Solana RPC entries after housekeeping. |
| `PLACEBO_TRUST_FLY_PROXY` | `false` locally, `true` on Fly | Use Fly's client IP header for rate limits when serving through Fly Proxy. |
| `PLACEBO_WALLET_REGISTRATION` | `false` locally, `true` on Fly | Enable unsigned wallet registration on a clean, frozen checkout. |

### Deploy to Fly.io

Create the app in Fly and pass its name explicitly with `--app`. The app in `fly.toml` is a placeholder for the
tracked configuration. Set `COINGECKO_API_KEY` as an app secret and set `SOLANA_RPC_URL` there if you use a separate RPC.

Provision the 1 GB cache volume once per app. Check the existing volumes first and create `placebo_cache` only if it
is missing. Keep its scheduled snapshots disabled.

```sh
fly volumes list --app <name>
fly volumes create placebo_cache --app <name> --region iad --size 1 --scheduled-snapshots=false
```

Maintainers deploy using the private `ops/deploy-fly.sh <name> <expected-public-sha>` script. It builds from a fresh,
verified clone of this repository, requires at most one Machine and exactly one `placebo_cache` volume, and deploys
with `fly deploy --app <name> --config fly.toml --remote-only --ha=false` and the verified SHA as a build argument.

Confirm `/healthz` returns 200, then check `/api/status` for a real cohort and enabled wallet registration.
A dirty checkout reports `wallet_registration: false` and a reason.
[Fly volume configuration](https://docs.fly.io/reference/configuration#scheduled_snapshots)

## How the CoinGecko API is used

The CoinGecko adapter serves the cohort builder, CLI data probe, execution check and wallet audit.
Endpoint paths are relative to the paid API base. [CoinGecko adapter](src/placebo/infrastructure/coingecko/endpoints.py)

| Endpoint | What Placebo uses it for | Code |
| --- | --- | --- |
| `/onchain/networks/solana/pools/{pool}/ohlcv/minute` | Read five-minute candles. Join SOL prices from `currency=token` with USD volume from `currency=usd` at each candle start. Page backward by oldest candle with an inclusive overlap until launch or exhaustion. The probe checks candle coverage and timestamps. | [Cohort builder](src/placebo/application/use_cases/build_cohort.py), [probe](src/placebo/application/use_cases/probe_data.py) |
| `/onchain/networks/solana/pools/{pool}/trades/range` | Check whether trades are absent before the first candle or through the cutoff for a no-trade pool. The probe checks candle timestamp conventions and trade depth. The execution check reads the first buy in each sampled entry bar. | [Cohort builder](src/placebo/application/use_cases/build_cohort.py), [probe](src/placebo/application/use_cases/probe_data.py), [execution check](#bar-open-prediction-error-against-the-first-in-bar-buy-amounts-verified-on-chain) |
| `/onchain/pools/megafilter` | Cross-check the finalized migration census. Page overlapping pool-age queries tied to absolute creation times. The probe also samples pools by age and reserve. | [Cohort builder](src/placebo/application/use_cases/build_cohort.py), [probe](src/placebo/application/use_cases/probe_data.py) |
| `/onchain/networks/solana/pools/multi/{addresses}` | Read build-time survivor volume for historical cohorts in batches of up to 50 pools. This feeds the naive-survivors rung. Wallet audits also read base mints for older cohorts that lack them. | [Cohort builder](src/placebo/application/use_cases/build_cohort.py) |
| `/onchain/categories`, `/onchain/categories/{id}/pools` | Page through categories and sample PumpSwap pools for the data probe. | [Probe](src/placebo/application/use_cases/probe_data.py) |
| `/onchain/networks/solana/pools/{pool}/trades`, `/onchain/networks/solana/wallets/{address}/trades` | Probe recent trades and historical wallet-trade depth. The wallet audit pages public wallet trades over up to 30 days. | [Probe](src/placebo/application/use_cases/probe_data.py) |
| `/key` | Read account and key monthly usage before and after the probe and before a scheduled build. | [Probe](src/placebo/application/use_cases/probe_data.py) |

`COINGECKO_RPM` defaults to 450 requests per minute in the client. A command’s `--max-calls` counts HTTP attempts,
including retries. The historical build defaults to 400 attempts. CoinGecko responses are cached in
`.cache/coingecko.sqlite3`, with an effective read TTL capped at 23 hours from response origin. CoinGecko cohort
archives expire by 24 hours from their earliest source origin. CoinGecko data older than 24 hours is never used.
The next applicable cache operation deletes expired data, or you can run `uv run placebo cache purge`. The
container purges every five minutes so idle caches are cleaned too. Keep persistent caches on an encrypted volume.
[S2 cache rule](SEMANTICS_v1.md#s2-common-observation-cutoff-missing-bars-and-the-migration-census)

If CoinGecko API access terminates, stop processes writing to the cache and promptly run
`uv run placebo cache purge --all`. It removes cached CoinGecko API responses and CoinGecko cohort archives
of any age, preserving synthetic archives and unrelated files. Pass a cache directory as a positional argument
to clean a different location. Permanently delete any additional stored copies, including backups.

The repository contains no raw CoinGecko responses. The HTTP API calls CoinGecko only for wallet audits.
Strategy runs use local unexpired archives or synthetic candles. Other published results are served locally.
Market-data charts and tables carry CoinGecko and GeckoTerminal attribution. Placebo labels its computed metrics.

## Audit a wallet

Open the Wallet audit section of the lab or run the command below. Supply a public Solana wallet address and
the number `K` of wallets you screened before picking it. The default `K` is 1. The audit uses the newest
unexpired real CoinGecko cohort. The CLI can select a specific unexpired real cohort with `--cohort <fingerprint>`.

```sh
uv run placebo wallet audit <address> --k 10 --max-calls 20 --json wallet-audit.json
```

- **Trade coverage.** CoinGecko returns up to 300 public swaps per page over the last 30 days. Placebo follows the
  cursor and deduplicates swaps. Coverage is cohort WSOL volume divided by known wallet WSOL volume in the requested
  window. A swap with a missing counter mint still contributes its known WSOL amount. Unclassified swaps,
  incomplete pagination, unresolved pool mints, and missing usable amounts flag the audit as incomplete.
- **FIFO and pricing.** Match token quantities FIFO per pool in integer base units at the mint’s decimals.
  Count and exclude buy lots whose matches depend on unverified within-slot order. Report unmatched sells and count
  open lots at cutoff. Price each hold at 1 SOL with the S9–S13 opening-product curve, a 125 bp pool fee, 5,000 base
  plus 1,000,000 priority lamports per leg, and a 1,500 bp entry-slippage cap. Swap legs use the next bar’s open.
  A lot needs observed and tradeable bars through all of its modeled exits. Rejected or unfilled holds return zero.
- **Matched placebo.** Draw one eligible pool per buy lot from its launch bucket `floor(g0 / 72)` in each of 10,000
  replicates, with replacement. Hold the entry bar and every exit bar fixed. Within each lot, weight exits by the
  share of matched entry SOL allocated pro rata by token units. Combine fills in the same model bar before
  weighting. Take the `fsum` mean across equally weighted buy lots. The wallet’s own pool is eligible.
  PCG64 uses the first eight SHA-256 bytes of `placebo/wallet-audit/v2`, a NUL byte, the ASCII cohort fingerprint,
  and the SHA-256 bytes of the ASCII wallet address, interpreted big-endian. Raw words select pools by multiply-high
  in replicate-major order with lots in buy order and pools in cohort row order.
- **Evidence.** Report the upper-tail p-value `(1 + count(T_b >= T_obs)) / (B + 1)`, the share of placebo means
  below the wallet’s, and Šidák `p_K = 1 - (1 - p)^K`. Šidák assumes independent tests. Fewer than 10 used buy
  lots, coverage below 20%, incomplete trade data, or any eligible group under 10 pools makes the verdict
  inconclusive. The report includes results for closed portions and for the same entries with open units settled
  at the final cohort bar’s open. A significant closed-lot result supports the wallet-wide verdict only when the
  settled variant also rejects at `p_K ≤ 0.05` with the same sign and the open exposure can be priced.
- **Execution quality.** The wallet tape’s fee basis is unverified. The report shows
  `unverified (fee basis unknown)` for execution quality. The placebo uses the same model on each side.

The hosted API accepts `POST /api/wallet-audit` with `{address, k}` and returns HTTP 202 with a job ID.
Poll `GET /api/wallet-audit/{id}` for queued, running, done, failed, or refused status. Job IDs expire after an
hour or at cohort expiry. The lab retries transient polling failures with the same job ID. A repeat audit on the
same cohort can reuse a cached report with zero CoinGecko calls and recomputes both adjustments for the requested K.

Expect `max(1, ceil(swaps / 300))` wallet page calls when pages are full and no retry is needed. Older cohorts
can add one pool metadata call per 50 distinct eligible pool addresses. Retries count against the 20-attempt
cap. The web service allows three submissions per rolling hour per IP, one running job and five waiting,
100 submissions per UTC day and 1,000 CoinGecko attempts per UTC day by default. Daily counters persist on the
volume. The service pauses audits if the refresher’s persisted monthly balance, net of wallet attempts that
could be absent from the snapshot, is unavailable or falls below its reserve plus 20,000 calls. The CLI has its
own per-audit attempt cap. [CoinGecko wallet-trades reference](https://docs.coingecko.com/reference/wallet-trades)

## How Solana is used

A mainnet registration contains a Memo v2 instruction `placebo/v1 <sha256>` and a 0-lamport transfer to
`D1RrJyUDXTFwdd933qSifhQSvbDmEXutq1TUC7zMSVau`, the registry PDA derived under Memo v2 with seed
`placebo-registry`. Registry history and verification use finalized commitment. Unsigned transaction preparation
uses a `confirmed` blockhash. For a payload hash, authority goes to the first valid
registration at or after activation slot 476628959. Use the lowest slot, breaking ties by the lexicographically
smallest signature. Verification checks the chain history, payload hash, committed semantics and spec preimages,
trial count and forward cutoff. [S2 registry rules](SEMANTICS_v1.md#s2-common-observation-cutoff-missing-bars-and-the-migration-census)
and [S15 verification](SEMANTICS_v1.md#s15-registration-manifest)

The CLI prepares unsigned bytes with `placebo register`. Use `--batch`, repeatable `--spec` and a Unix-seconds
`--report-at` to build a batch, or `--payload` to use an existing canonical payload. Supply `--payer` for
unsigned preparation or use a local keypair via `SOLANA_KEYPAIR_PATH` in `.env`. Sending with the local keypair
requires `--send --yes` and writes the canonical payload under `registry/`.

The lab uses Wallet Standard. The server prepares an unsigned transaction, then the user’s wallet signs and sends
it and pays the fee. The memo is public and permanent. The user keeps the bundle with the payload, strategy
preimages and trial journal. The payload binds the server’s current clean `HEAD`. For S15, that revision must
already contain a canonical preimage under `specs/` for every strategy in the journal and the journal entries at
`registry/journals/<journal_head>.json` before signing. Adding files later creates a different commit and cannot
make the original payload pass S15.

The cohort universe also comes from Solana. Finalized Pump → PumpSwap migration transactions supply pool
eligibility, each pool’s opening reserves and its Mayhem flag.
[Opening facts in S3](SEMANTICS_v1.md#s3-opening-facts)

| Mainnet registration | Payload SHA-256 prefix | Transaction |
| --- | --- | --- |
| `batch-1` | `1bc09db8…` | [63WmHRzZ…](https://solscan.io/tx/63WmHRzZiis411XF8RJQWZxPcxeuzWQDdHp2By8e4AT4NMy6QYKtMn8Fb2yDuyGKPpJsYzWc1b3CNorydb9rvBNB) |
| `batch-2` | `6dce9c2b…` | [2HGqY2Ro…](https://solscan.io/tx/2HGqY2Rozt7baxEz9eyxur47iuihPPoBEFSLgHDEWvYFfK5BN8mxpk8J9LSKsW4f9eo6EsDpVZqRCvZbn5D3CC3p) |
| Browser wallet | `ed4bd602…` | [39WgZg4z…](https://solscan.io/tx/39WgZg4zNR5a4km67PuU9npk5DWJ3ZBafTgCQMjL2wfcvpKo2aFkq1wYS7YSm2Pu3bFHs5Avddk8Gsmd8hWBap13) |

The browser transaction shows “Payload not published.” Browser registrations are self-custodied. That transaction
has a finalized memo, and its payload has no published copy in the registry. S15 requires the preimages in the
payload’s named commit. [Published payloads](registry/README.md)

## Methodology

- **Cohort.** Include all canonical WSOL-quoted PumpSwap graduates in the migration window. Keep dead pools and
  account for migrations with no trades. Check finalized chain, candle and listing coverage before saving.
  [S2](SEMANTICS_v1.md#s2-common-observation-cutoff-missing-bars-and-the-migration-census)
- **Execution.** The honesty ladder starts with free fills on survivors. “Add dead pools” shows the change
  from widening the cohort. “Real execution” shows the change from applying the execution model. “Realistic”
  shows the final mean. The model uses each pool’s opening reserves to estimate price impact, with fees,
  a one-bar latency in the examples, an entry slippage limit and exit write-offs. Cost sensitivity varies fees.
  [Honesty ladder](web/lab-charts.js), [S8](SEMANTICS_v1.md#s8-censoring-and-entry-fill) and
  [S9–S13](SEMANTICS_v1.md#pricing-and-settlement)
- **Look-ahead guard.** Decisions use past-only features from closed bar `t`. Realistic execution fills on later
  tradeable bars. Both naive ladder rungs enter at `close[t]` with zero latency. A forward pool must have migrated
  strictly after the registration block time.
  [S1](SEMANTICS_v1.md#s1-grid-candles-and-decision-times),
  [S4](SEMANTICS_v1.md#s4-historical-features-and-the-inclusive-age-range),
  [S2](SEMANTICS_v1.md#s2-common-observation-cutoff-missing-bars-and-the-migration-census) and
  [naive ladder execution](src/placebo/domain/engine/ladder.py)
- **Placebo.** Resample sibling pools in the same six-hour launch bucket, decision age and trailing USD volume
  tercile, with a fallback for small terciles. Run 10,000 replays under the same execution model. The one-sided
  p-value compares mean net SOL per uncensored attempt to the replay distribution. Unfilled attempts contribute
  zero. Collisions above 1% flag the p-value as unreliable.
  [S16–S19](SEMANTICS_v1.md#statistic-and-placebo)
- **Multiple testing.** The trial journal counts distinct tried spec hashes in N, including failures. Placebo
  reports a Šidák-adjusted p-value for that search. It also reports probabilistic Sharpe ratio (PSR), deflated
  Sharpe ratio (DSR) and probability of backtest overfitting (PBO) when available. PSR needs usable return
  moments. DSR needs the comparable trial series. PBO needs at least 10 recomputed comparable trials and
  enough periods with activity. A missing trial panel can leave DSR incomplete and PBO a subset estimate.
  [Trial counts in S15](SEMANTICS_v1.md#s15-registration-manifest) and
  [evidence calculation](src/placebo/application/use_cases/run_strategy.py)
- **Forward evaluation.** Each payload fixes its own rules, trial count and cutoff before the forward cohort
  launches. `placebo forward` prints results for the registered specs on that cohort. Results before `report_at`
  are provisional and have no verdict. The final run evaluates through the registered cutoff.
  `--publish` writes the result file, which we then commit to the public repository. We commit to publishing
  every completed forward evaluation of a registered batch, whatever the verdict.
  [Forward evaluations](registry/README.md#forward-evaluations)

## Results so far

Powered by [CoinGecko API](https://www.coingecko.com/en/api) · On-chain data provided by
[GeckoTerminal](https://www.geckoterminal.com)

- **Recorded demo.** `grad-vol-spike` evaluated 1,964 pools with candles and made 944 uncensored attempts on the
  full cohort. Mean net return per attempt was +12.56% on naive survivors, +0.57% with dead pools included and
  −15.34% with realistic execution. The placebo result was raw p = 0.514 and adjusted p = 0.514 (N = 1).
  The smallest detectable edge was about 2.86% of notional per attempt. The result was indistinguishable from luck.
  [Recorded run](demo/recorded-run.json)
- **Batch-2 search.** The selection rule chose the highest finite placebo statistic among successful variants
  with at least 30 uncensored attempts, with ties broken by ascending spec hash. Among 54 variants, it selected
  `b2-spike-v100000-tp10000-sl4000-h72`. Its realistic mean return was −10.54% per attempt, with raw p = 0.2377
  and adjusted p = 0.9999996. The lowest raw p in the search was 0.002800 for
  `b2-dip-vm5000-tp20000-sl5000-h72`. Its adjusted p was 0.1405.
  [Batch-2 search report](registry/search/batch-2.json)
- **Registrations.** The published `batch-1` and `batch-2` registrations both specify 2026-12-13 at 00:00 UTC
  as their report time. We commit to publishing every completed forward evaluation of a registered batch in
  `registry/forward/`, whatever the verdict.
  [Registry and report dates](registry/README.md)
- **Forward results (final).** Both batches were evaluated through the registered cutoff, 2026-12-13 00:00 UTC, on
  pools that migrated after each registration block. The evaluator ran from a clean checkout of this repository at
  commit 28c8334. None of the strategies beat the placebo after the Šidák adjustment.
  - `batch-1`, 6,186 pools with candles, N = 4: `grad-dip-buy` returned −12.24% net per attempt over 5,143
    attempts (raw p = 0.228, adjusted p = 0.644). `grad-vol-spike` returned −14.99% over 2,692 attempts (raw
    p = 0.656, adjusted p = 0.986). `grad-launch-momentum` returned −23.88% over 1,300 attempts (raw p = 0.837,
    adjusted p = 0.999). The age-six control returned −13.04% over 5,381 attempts. Its placebo has no spread, so it
    has no verdict.
  - `batch-2`, 5,508 pools with candles, N = 54: `b2-spike-v100000-tp10000-sl4000-h72` returned −11.23% over 2,317
    attempts (raw p = 0.896, adjusted p = 1.00). On the historical cohort it returned −10.54%.
  - Each build excluded one migration that CoinGecko does not index,
    `7zkZuuZQbvmtkav2ep96wkYdvo7bJttRnHPGXVcCiWiw` (1 of 6,187 in `batch-1`, 1 of 5,509 in `batch-2`).

  [Batch-1 result](registry/forward/batch-1.json), [batch-2 result](registry/forward/batch-2.json) and
  [final forward results](registry/README.md#final-forward-results)

## Limitations

- The model uses five-minute candles and the candle open as a price proxy. It omits MEV. The
  `placebo execution check` command compares modeled prices against the first in-bar buy found on the CoinGecko tape
  and verified on Solana. The published check ran on the live cohort `f760e83d…` (run `d6f8827d…`, snapshot `3999550`).
  It verified 22 of 50 sampled model-accepted entries on-chain:
  - **gross basis:** median |error| 100 bp, P90 125 bp, median signed error −40 bp;
  - **curve basis:** median |error| 89 bp, P90 125 bp, median signed error −61 bp.

  A negative error means the model priced the entry below the actual first buy, so modeled entry prices are
  optimistic by about 0.4% at the median. The lab shows the published check under the Real execution assumptions,
  and `GET /api/execution-check` serves the derived report.
  [Command reference](#bar-open-prediction-error-against-the-first-in-bar-buy-amounts-verified-on-chain),
  [report](registry/checks/execution.json),
  [lab](web/lab.html),
  [S1](SEMANTICS_v1.md#s1-grid-candles-and-decision-times) and [S9](SEMANTICS_v1.md#s9-reserve-reconstruction-at-a-candle-price-proxy)
- The placebo assumes exchangeability within matched groups. Calendar effects within a launch bucket can
  violate that assumption. [S18](SEMANTICS_v1.md#s18-past-only-draws-collision-diagnostics-and-p-value)
- Small forward samples can miss a real edge. The minimum detectable effect estimates the uplift the test
  can detect under its normal approximation. [Minimum detectable effect implementation](src/placebo/domain/stats/placebo.py)
- Cohort completeness depends on the current Pump withdraw authority, any supplied historical authorities and
  the listing cross-check. The builder does not automatically detect authority rotation.
  [S2](SEMANTICS_v1.md#s2-common-observation-cutoff-missing-bars-and-the-migration-census)
- As a disclosed deviation from SEMANTICS_v1 S2, the cohort can exclude a migration after fresh post-cutoff HTTP 404
  responses from both CoinGecko's candle and pool lookups, provided no candle page succeeded and no canonical listing
  contradicts the exclusion. The build is incomplete if exclusions exceed 1% of the migration census.
- After the 24-hour archive expires, the run cannot be repeated byte for byte. The two published historical
  results have source snapshots. [Published result provenance](registry/README.md#source-of-the-published-results)
- Placebo is a research tool. It does not provide financial advice.

## Errata

None so far. Corrections to published results will be recorded here with the date and affected artifact.

## Built during Long Tail

Placebo was built from scratch for the CoinGecko × Solana Long Tail hackathon, Trading & Financial Markets track.
The hackathon opened on 1 December 2026, and development started on 2 December. The first public snapshot is dated
2 December 2026. The v1 semantics were frozen and activated on 2026-12-02 at slot
476628959. [Activation in S2](SEMANTICS_v1.md#s2-common-observation-cutoff-missing-bars-and-the-migration-census)

## Terms, privacy and license

[Terms of use](TERMS.md) · [Privacy policy](PRIVACY.md) · [MIT license](LICENSE)

The CoinGecko and GeckoTerminal logos are trademarks outside the MIT license. [Brand assets](web/assets/README.md)

## Verify a registration

Find the exact canonical payload in [the registry index](registry/README.md). Hash its file bytes and compare the
digest with the finalized memo. Run `uv run placebo semantics manifest --commit <git_commit>` with the payload's
commit and compare the result with the whole `semantics` object. Check that the selected specs and every journal entry
have matching canonical spec preimages at that commit, and verify the trial count and forward cutoff. Run
`uv run placebo registry list` for the complete scan that establishes authority. It reports `verified` when these
checks pass.
[Verification rules in S15](SEMANTICS_v1.md#s15-registration-manifest)

## Run a strategy

From the source checkout, run the age-six control on generated candles. Both the terminal report and the JSON
identify the cohort as synthetic.

```sh
uv run placebo run --spec specs/examples/control.json --synthetic-seed 123 --json .cache/synthetic-run.json
```

For a cached cohort, replace `--synthetic-seed 123` with `--cohort COHORT_FINGERPRINT` or
`--cohort /path/to/cohort.npz`. Use cohort archives from a trusted local build. The command evaluates the
archive offline for market data. Reportable runs use the frozen placebo replicate count.
Use `--diagnostic --replicates N` for a shorter check. The terminal and JSON mark these runs as
**diagnostic — not reportable**.

With `--journal journal.json`, supply an object with these fields.

| Field | Value |
|---|---|
| `entries` | Ordered array of `TrialEntry` objects with `seq`, `prev_hash`, `spec_sha256`, `status`, `cohort_fingerprint`, `semantics_hash`, and `entry_hash`. |
| `specs` | Optional object mapping each trial's canonical spec SHA-256 to its strategy spec JSON object. The command supplies the spec from `--spec` automatically. |
| `expected_head` | Optional checkpoint with `entry_count` and `entry_hash`. Take it from an independently trusted copy of the head. |

A bare array of entries is also accepted. Use the manifest's `semantics_sha256` for `semantics_hash`.
For entries written by the run, `cohort_fingerprint` is the **evaluation fingerprint** of the calendar grid,
pool IDs and offsets, observed OHLC, volumes, tradeability and opening facts. It is independent of survivor
snapshots and acquisition metadata. Run provenance includes both fingerprints. Older journal entries match
when they carry the exact full fingerprint of the archive being evaluated. Their entry hashes are preserved.

The CLI requires the current spec to appear somewhere in the chain. After verification, the run appends the current
evaluation unless the tail already matches its spec, cohort, semantics and status. Repeats leave **N**
unchanged. Every digest counts in N, including failed-only trials. The DSR trial variance, N_eff and PBO use
comparable successful trials, including no-trade evaluations. Missing preimages for those trials make DSR
`incomplete_trial_panel` and mark N_eff and PBO as subset estimates with coverage counts. A successful retry can
supply the series. PBO needs at least 10 recomputed trials as well as enough periods and activity.

Provenance records the submitted and resulting journal heads. The anchor describes the submitted head.
It is `registered:<batch>` when a verified published payload names that head and a finalized Solana registration
memo matches the payload's SHA-256 digest. Other submitted chains are `self_reported` with a
`registration_unverified` or `not_registered` reason. Without a journal the anchor is `none`. The Šidák and DSR
adjustments carry the anchor label. A matching `expected_head` confirms consistency with the submitted checkpoint.
Files are limited to 64 KiB for a spec and 256 KiB for a journal. A run allows up to 512 journal entries,
64 evaluated trial series and 43,200 five-minute bars (150 days).

All series share the cohort's calendar window. A filled trade contributes its net SOL PnL at fixed notional to
`(g0 + entry_fill_bar) // 48`. Filled entries count as activity even for write-offs and zero-PnL trades.
Unfilled and slippage-rejected attempts still count in the placebo denominator. The final partial bucket is
retained for PnL reconciliation and excluded from PSR, DSR, N_eff and PBO. PBO purges fills whose inclusive
dependency interval crosses between its in-sample and out-of-sample blocks. The interval starts at the pool's
first bar and ends at the exit fill or the last cohort bar for a write-off. For each S17 stratum, the placebo
report shows population and tercile sizes, fallback use, and attempts exposed to a later matching window
anywhere in the eligible ranking population.

`run_id` is the lower-case SHA-256 of compact, ASCII JSON with sorted keys and separators `,` and `:`.
The object contains `spec_sha256`, `cohort_fingerprint`, `evaluation_fingerprint`, `semantics` (the complete
manifest), `submitted_journal_head` and `journal_head` (head objects or null), `journal_spec_hashes` (sorted
available preimage hashes, including the current spec when a journal is present), `journal_anchor`,
`journal_anchor_reason`, `diagnostic`, `replicates`, `git_sha`, and `source_sha256`. Include
`verified_n_trials` only for forward evaluations. The process hashes the
sources when importing `placebo` and checks the digest before each run. It records the Git revision and dirty
flag on the first run. The digest hashes each `*.py` under `src/placebo` in sorted
package-relative POSIX path order. For each file, feed the 8-byte big-endian path length, UTF-8 path,
8-byte big-endian content length, and file bytes. A display-name edit preserves the canonical spec hash.

For older CoinGecko archives, `coingecko_endpoints_complete` indicates whether provenance can establish all
endpoint families used during acquisition. This includes the optional trade-range check for a late first candle.
Run JSON includes the calendar series and the trade ledger with execution prices computed by Placebo.
Use `--demo PATH` for an allowlisted snapshot with provenance, aggregates, the placebo histogram and evidence
statistics. Demo exports require a reportable run.

### Bar-open prediction error against the first in-bar buy, amounts verified on-chain

```sh
uv run placebo execution check --cohort COHORT_FINGERPRINT \
  --spec specs/examples/control.json --sample 50 --seed 0 --max-calls 200 --max-rpc 100
```

Pass a cached fingerprint or an NPZ path for an unexpired CoinGecko cohort. All flags except `--cohort` are optional.
The default spec is the age-six control. Publication requires a clean checkout, CoinGecko Analyst or higher access
to trade range reads, and finalized Solana RPC history (`SOLANA_RPC_URL`). A full 50-pool sample ordinarily uses
one batched pool-metadata request and 50 first-page trade requests. Extra pages and retries count against the
CoinGecko limit of 200 HTTP attempts by default. A CoinGecko request failure or exhausted CoinGecko budget leaves
the prior report in place.

The report gives **verified on-chain of sampled model-accepted entries** and counts entries the slippage limit
excluded from sampling. The check sorts model-accepted fills, including entries later written off, by pool and
fill bar, then samples without replacement using the seed. It finds the earliest buy by timestamp and block that
spends WSOL for the pool token during the sampled five-minute bar. Each trade page must originate at or after bar
close, and the final page must explicitly end pagination. A trade in that bar with a missing mint that could be the
first buy or tie it makes the entry incomplete. The denominator includes bars without a buy, ambiguous first buys
with tied timestamps and blocks, and incomplete tape reads.

Each candidate buy requires one finalized Solana `getTransaction` read in the ordinary case. Reads run sequentially
using the configured RPC pacing. The RPC limit defaults to twice the sample size, so 50 candidate buys typically
take 50 RPC requests with a cap of 100 attempts including retries. The report counts unreadable transactions,
decoding failures, tape token amounts that disagree with chain, and candidates skipped when the RPC budget runs out.
Both price statistics use only verified buys.

- **Gross basis (primary).** Quote the model using actual swap spend, which includes curve input and the LP,
  protocol and creator fees. Compare gross SOL per token. This includes the effect of the model's 125 bp pool fee
  in the default spec versus the pool's actual fees. Swap spend excludes network fees, priority fees and account rent.
- **Curve basis (secondary).** Choose the model input that yields the actual on-chain curve input and compare
  curve SOL per token. This measures the price model at the matched trade size.

The model uses the fill candle's open and the opening reserve product. Trades between the bar open and the first buy,
including sells, contribute to the error. Positive error means the model predicts a higher price. P90 is the
absolute error at rank `ceil(0.90 × n_verified)`. The report counts how often verified buys' tape SOL matches gross
spend, curve input or curve input plus LP fee at relative tolerance 1e-6. A buy can match several quantities or none.

The command defaults to `registry/checks/execution.json` in the checkout root. An explicit `--out` path resolves
relative to the caller. Report version 3 contains price errors in basis points, coverage, counts and run provenance.
The tape and transactions stay in memory, and the report omits transaction hashes and trade amounts. The check computes
strategy fills without running the placebo. The run ID identifies the corresponding reportable run without a journal.
The lab matches the report on the current run's spec hash, cohort fingerprint and evaluator source hash.
[Local API with CoinGecko attribution](http://127.0.0.1:8000/api/execution-check)

## Strategy lab

Start with `uv run placebo serve` and open http://127.0.0.1:8000.

| Route | What you can do |
| --- | --- |
| `/` | See the recorded strategy's naive and realistic returns, matched placebo result and search summary. |
| `/lab.html` | Load the recorded demo, check and run your own spec, inspect the honesty ladder, evidence and paged trades, or register a strategy. |
| `/search.html` | Compare the 54 Batch 2 variants across strategy families, thresholds and exits. See the selection rule, the best raw p-value after adjustment and the batch's registration status. |
| `/registry.html` | Browse finalized memos and verify registrations or saved bundles. |
| `/spike/` | Open the original wallet registration demo. |

The landing reads `GET /api/demo/recorded` and `GET /api/search/batch-2`. The search endpoint serves the checked-in
derived report. The search page uses the cached registry index to confirm whether a finalized memo matches the
published batch payload. Lab runs use the full placebo replicate count.

The lab allows two concurrent runs with a 15-second slot wait. Per IP, it allows 10 runs/minute (burst 3),
60 checks/minute and 120 reads/minute. The run request cap is 384 KiB, with 64 KiB for the spec and 256 KiB for
the journal. The browser starts a local journal on the first run, counts distinct specs, and exports a
`{entries, specs}` JSON file for `placebo run --journal`. The journal holds up to 512 entries.
Inter, Space Grotesk and JetBrains Mono are self-hosted under the SIL Open Font License 1.1.
[Vendored fonts](web/vendor/README.md)

## Register a strategy from the browser

Run a strategy in the lab, then open **Register on Solana**. Choose a label, a UTC report time and up to 16 journal
strategies, then connect Phantom or another Solana Wallet Standard wallet. Review the memo and S15 readiness
before choosing **Open wallet**. The server uses its current clean `HEAD` as the payload’s Git commit. For S15,
every journal strategy must already have a preimage under `specs/` and the journal entries must already be at
`registry/journals/<journal_head>.json` in that revision before you sign. If anything is missing, confirm the
self-reported registration before opening the wallet. It timestamps the commitment on Solana, and anyone can
check it against your bundle. That registration cannot pass S15.
Approve the transaction in your wallet within about a minute. Prepare it again if the blockhash expires. If finality
polling times out after submission, check the existing signature on Solscan before retrying.

Download the registration bundle and keep it safe. The browser saves a copy before requesting wallet approval and
updates it with the signature after submission. Before opening the wallet prompt, the browser decodes the transaction
and checks its memo, fee payer and 0-lamport transfer to the registry. The bundle contains the canonical payload,
strategy preimages and trial journal. If 50 bundles are saved, download and remove one from the registry page before
preparing another.

Set `PLACEBO_WALLET_REGISTRATION=true` to enable the lab's `POST /api/registry/payload` on a clean checkout with the
frozen v1 manifest. The default is `false`. The legacy `POST /api/registry/unsigned` used by the spike still prepares the
DEMO payload and exact canonical payloads published as `registry/*.json` with preimages committed in Git.
It returns HTTP 409 for a published payload that already has a finalized registration, even after its report
time, and HTTP 422 for an unregistered payload whose report time has passed.
Submit custom registrations through the gated `POST /api/registry/payload` route. Use a finalized Solana mainnet
RPC with registry history back to the activation slot.

## Registry page

Open **Solana registry** from the lab to browse finalized memos, inspect duplicates and check which official
batches verified. The index is cached for 60 seconds and can refresh in the background. If the RPC fails, the
page marks the previous scan stale and can show it for up to 10 minutes from its fetch time. Opening a registry
link or selecting a memo is read-only and never sends bundle contents. To send a bundle for verification,
explicitly verify a saved bundle or import a bundle file. The server checks chain and source provenance, and the
browser independently recomputes payload and strategy hashes with WebCrypto. Use HTTPS or localhost for WebCrypto.

The main interactive pages load local ES modules and register their components before starting the shared Alpine CSP
runtime.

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

`COINGECKO_CACHE_MODE=record` fetches and records fresh responses in the local SQLite cache.
`COINGECKO_CACHE_MODE=replay` serves unexpired recordings from SQLite in read-only mode.

Run `uv run placebo dev scrub <in> <out>` on a captured JSON response. For a cached
response, pass `.cache/coingecko.sqlite3` as `<in>` and the matching `origin_responses.key`
as `--request-key`. Keep raw recordings in `.cache/` and put only the scrubbed JSON
and its `.denylist` sidecar in `tests/fixtures/coingecko/`.

### Historical PumpSwap cohort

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

Both candle requests specify the migrated mint and verify the returned base and WSOL quote. Empty trade-tape
intervals require one trade-range request per interval of up to 30 days. Every candle row runs through the common
cutoff.

Megafilter cross-checks the finalized migration census in overlapping age queries anchored to absolute
creation times. Each slice can use up to 40 pages of 20 pools before retries. The report counts distinct
noncanonical addresses and marks unmatched addresses as unverified when source coverage is incomplete.
Listings can display WSOL on either side. An unmatched canonical pool blocks publication unless its finalized
creation transaction, signature index and slot time agree it was created outside the window.
Repeat `--authority PUBKEY` to scan additional historical withdrawal authorities.

The RPC supplies the current withdraw authority. The archive records the scanned authorities and flags their
history as unverified. A pool qualifies as a survivor with at least $1,000 in 24-hour USD volume. Missing, invalid,
conflicting or more than 15-minute-old volume counts as unknown. The naive-survivors step excludes unknowns.
Older historical results used a reserve rule that counted pools with reserves of $1 or less as dead. Replay mode
prints the census and withholds the archive because the fresh listing is unavailable.
