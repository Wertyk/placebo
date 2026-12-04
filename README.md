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

## Run a strategy

From the source checkout, run the age-six control on generated candles. Both the terminal report and the JSON
identify the cohort as synthetic.

```sh
uv run placebo run --spec specs/examples/control.json --synthetic-seed 123 --json .cache/synthetic-run.json
```

For a cached cohort, replace `--synthetic-seed 123` with `--cohort COHORT_FINGERPRINT` or
`--cohort /path/to/cohort.npz`. The command uses the existing 24-hour acquisition ceiling and makes zero
CoinGecko calls. Cohort archives are trusted local build artifacts. Reportable runs use 10,000 replicates.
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
Files are limited to
64 KiB for a spec and 256 KiB for a journal. A run allows up to 512 journal entries, 64 evaluated trial series
and 43,200 five-minute bars (150 days).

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
`journal_anchor_reason`, `diagnostic`, `replicates`, `git_sha`, and `source_sha256`. The process hashes the
sources when importing `placebo` and checks the digest before each run. It records the Git revision and dirty
flag on the first run. The digest hashes each `*.py` under `src/placebo` in sorted
package-relative POSIX path order. For each file, feed the 8-byte big-endian path length, UTF-8 path,
8-byte big-endian content length, and file bytes. A display-name edit preserves the canonical spec hash.

For older CoinGecko archives, `coingecko_endpoints_complete` indicates whether provenance can establish all
endpoint families used during acquisition. This includes the optional trade-range check for a late first candle.
Run JSON includes the calendar series and the trade ledger with execution prices computed by Placebo.
Use `--demo PATH` for an allowlisted snapshot with provenance, aggregates, the placebo histogram and evidence
statistics. Demo exports require a reportable run.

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
derived report at `registry/search/batch-2.json`. The search page uses the cached registry index to confirm whether
a finalized memo matches `registry/batch-2.json`. The HTTP API never calls CoinGecko. Lab runs use unexpired local
archives or a synthetic seed and evaluate 10,000 placebo replicates each.

The lab allows two concurrent runs with a 15-second slot wait. Per IP, it allows 10 runs/minute (burst 3),
60 checks/minute and 120 reads/minute. The run request cap is 384 KiB, with 64 KiB for the spec and 256 KiB for
the journal. The browser starts a local journal on the first run, counts distinct specs, and exports a
`{entries, specs}` JSON file for `placebo run --journal`. The journal holds up to 512 entries.
Every chart and table built from market data carries CoinGecko and GeckoTerminal attribution, and Placebo's own metrics
are labelled as computed by Placebo. Inter, Space Grotesk and JetBrains Mono are self-hosted under the SIL Open Font
License 1.1. The dark-background logos are unmodified CoinGecko trademarks outside this project's MIT license.
See the [vendored fonts](web/vendor/README.md) and [brand assets](web/assets/README.md) for sources and hashes.

## Register a strategy from the browser

Run a strategy in the lab, then open **Register on Solana**. Choose a label, a UTC report time and up to 16 journal
strategies, then connect Phantom or another Solana Wallet Standard wallet. Registration is permanent on Solana
mainnet, and your wallet pays the transaction fee. The memo commits to a payload hash covering the selected specs,
report cutoff, frozen semantics, Git commit and trial journal. The registration API prepares unsigned bytes and keeps
no copy of your input.

Approve the transaction in your wallet within about a minute, and press **Register** again if it expires.

Download the registration bundle and keep it safe. The browser saves a copy before requesting wallet approval and
updates it with the signature after submission. Before opening the wallet prompt, the browser decodes the transaction
and checks its memo, fee payer and 0-lamport transfer to the registry. The bundle contains the canonical payload,
strategy preimages and trial journal. Keep it to show which preimages match the memo. S15 verification also requires
the journal and its preimages to be published in the commit named by the payload.
If 50 bundles are saved, download and remove one from the registry page before preparing another.

Set `PLACEBO_WALLET_REGISTRATION=true` to enable the lab's `POST /api/registry/payload` on a clean checkout with the
frozen v1 manifest. The default is `false`. The legacy `POST /api/registry/unsigned` used by the spike still prepares the
DEMO payload and exact canonical payloads published as `registry/*.json` with preimages committed in Git.
Submit custom registrations through the gated `POST /api/registry/payload` route. Use a finalized Solana mainnet
RPC with registry history back to the activation slot.

## Registry page

Open **Solana registry** from the lab to browse finalized memos, inspect duplicates and check which official
batches verified. The index is cached for 60 seconds and can refresh in the background. If the RPC fails, the
page marks the previous scan stale and can show it for up to 10 minutes from its fetch time. Opening a registry
link or selecting a memo is read-only and never sends bundle contents. To send a bundle for verification,
explicitly verify a saved bundle or import a bundle file. The server checks chain and source provenance, and the
browser independently recomputes payload and strategy hashes with WebCrypto. Use HTTPS or localhost for WebCrypto.

The pages load local ES modules and register their components before starting the shared Alpine CSP runtime.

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
Run `uv run placebo cache purge` to remove response rows beyond the 24-hour retention limit and expired cohort archives.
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

Eligibility comes from finalized migrations. Cohort completeness relies on scanning the current withdrawal authority
and any supplied historical authorities, plus an independent CoinGecko listing cross-check with zero CoinGecko-only
canonical pools in the window. Standard Solana RPC supplies the current authority. The archive records the scanned
authorities and flags their history as unverified. Survivor snapshots use one multi-pool call per batch of up to 50.
A pool survives with at least $1,000 in 24-hour USD volume. Missing, invalid, conflicting, or more than 15-minute-old
volume counts as unknown. The archive records unknown statuses and excludes them from the naive-survivors step.
The historical reserve rule counted reserves of $1 or less as dead. Replay prints the census and withholds the
archive because the fresh listing is unavailable.

The live run for the window above found the same 19 canonical pools in both sources, all with candles and
zero coverage gaps. It used 51 CoinGecko HTTP attempts and 4 Solana RPC attempts.
