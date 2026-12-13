# Registry

Each `<batch>.json` file holds the exact canonical payload bytes of a batch registered on Solana mainnet. The
registration memo is `placebo/v1 <sha256 of the file>`. `uv run placebo registry list` reads every registration from
the chain and checks it against these files.

| Batch | Payload sha256 | Report at (UTC) | Transaction | Slot | Block time (UTC) |
|---|---|---|---|---|---|
| `batch-1` | `1bc09db8adf7fe97d96697e368d5ef8fea945bd722cf1342a04c425c7615de93` | 2026-12-13 00:00 | [63WmHRzZ…b9rvBNB](https://solscan.io/tx/63WmHRzZiis411XF8RJQWZxPcxeuzWQDdHp2By8e4AT4NMy6QYKtMn8Fb2yDuyGKPpJsYzWc1b3CNorydb9rvBNB) | 476980423 | 2026-12-03 13:02:26 |
| `batch-2` | `6dce9c2b9ddd5f73ae478e5ae95d71b828572bc19a5ddbb971bc78bf12ac9a60` | 2026-12-13 00:00 | [2HGqY2Ro…D3CC3p](https://solscan.io/tx/2HGqY2Rozt7baxEz9eyxur47iuihPPoBEFSLgHDEWvYFfK5BN8mxpk8J9LSKsW4f9eo6EsDpVZqRCvZbn5D3CC3p) | 477349226 | 2026-12-04 11:00:16 |

`batch-1` commits four strategies from `specs/examples/` (`n_trials` = 4): the volume spike, the dip buy, the launch
momentum and the control. The control signals on every graduate at age 6 bars; with the 1-bar latency its earliest
fill is at age 7.

The forward cohort includes only pools that migrated strictly after the registration block time,
2026-12-03 13:02:26 UTC. The candle grid starts at that time floored to 5 minutes (13:00:00 UTC), so a qualifying
pool keeps a first candle that opens before registration. The final evaluation cuts off at `t_end` =
2026-12-13 00:00 UTC.

## Batch 2 search

Batch 2 searches the historical cohort with the spike, dip and momentum examples. Each family crosses three entry
thresholds with three take-profit and stop-loss pairs and two holding periods. The journal counts all 54 distinct
spec hashes in `n_trials`. The selection uses the highest finite placebo `t_obs` among journal trials with status
`ok` and at least 30 uncensored attempts, with ties going to the lexicographically smallest spec SHA-256.
Reproduce the search from a clean checkout with
`uv run python scripts/search_batch2.py --cohort <fingerprint> --out-root .cache/batch-2-reproduction`.
This command requires the unexpired archive for that same fingerprint in `.cache/cohorts/`. CoinGecko cohort
archives expire 24 hours after acquisition. A new acquisition can produce a different fingerprint even for the same
migration window. The summary records the inclusive migration start, exclusive migration end, and candle cutoff as
Unix timestamps in `cohort_window` when the archive provides those bounds. To target the same window in a later
rebuild, convert those timestamps to ISO 8601 UTC and pass them to `uv run placebo build-cohort` with `--from`,
`--to`, and `--cutoff`, respectively.

Replace `<SNAPSHOT_COMMIT>` in the printed dry-run command with the commit that contains the generated specs and
journal. The dry run prepares a new registration, so it needs a future report time and a valid payer; for the
published batch-2 it fails after 2026-12-13 00:00 UTC. To check the published batch-2 registration, run
`uv run placebo registry list` and `uv run placebo semantics manifest --commit 4ffd49fcda385557286ca9adb0409cabf230bee3`.

`batch-2` commits the selected variant `b2-spike-v100000-tp10000-sl4000-h72` (spec `041c9fc6…`) with `n_trials` = 54
and the journal head `f1824ae1…` (`registry/journals/f1824ae196e7ee059f5777d96f32df6aa52a715f11e5d72a887c8577a12ca49a.json`),
at Git commit `4ffd49fcda385557286ca9adb0409cabf230bee3`, which holds every one of the 54 spec preimages under
`specs/search/batch-2/`. On the historical cohort the winner's realistic mean was −10.5% per attempt, raw placebo
p = 0.24 and Šidák-adjusted p = 1.00 for 54 trials. Its forward cohort includes only pools that migrated strictly
after 2026-12-04 11:00:16 UTC and cuts off at `t_end` = 2026-12-13 00:00 UTC.

Powered by [CoinGecko API](https://www.coingecko.com/en/api) · On-chain data provided by
[GeckoTerminal](https://www.geckoterminal.com)

## Source of the published results

Two published results were computed at development commits that are not part of this repository's history. Each
has a source snapshot here with the same code:

| Result | Recorded `git_sha` | Source snapshot | How to check |
|---|---|---|---|
| `demo/recorded-run.json` (run `c77d7105…`) | `7d2bc19` | `1696b89acdaf1749da9c061876eee6709f1d8750` | The demo's `provenance.source_sha256` `8ba41e49…` equals the source digest of `src/placebo` at the snapshot (the `_source_digest` in `src/placebo/__init__.py`: every `*.py` path and its bytes, length-prefixed, in sorted order). |
| `registry/search/batch-2.json` | `6d935cc` | `a848f591e557da47693e398781612db2c52997b6` | At the development commit the Git trees were `src` `e9f54de5…`, `scripts` `3df00c2a…`, `specs` `b7523e72…` and `registry/journals` `b1a46cef…`; `git rev-parse a848f59:<path>` gives the same trees. |

The cohort archive behind both results (fingerprint `68eb48d5…`) expired under the 24-hour CoinGecko cache rule and
is not redistributed, so neither run can be repeated byte for byte; the batch-2 registration itself verifies against
`4ffd49f` alone.

## Final forward results

Both batches were evaluated on 2026-12-13 through the registered cutoff, 2026-12-13 00:00 UTC, from a clean checkout of
this repository at commit 28c8334. The files are [`forward/batch-1.json`](forward/batch-1.json) and
[`forward/batch-2.json`](forward/batch-2.json). Mean net return is per uncensored attempt with realistic execution.

| Batch | Strategy | Decisions | Attempts | Mean net return | Raw p | Adjusted p | MDE | Verdict |
|---|---|---|---|---|---|---|---|---|
| `batch-1` (N = 4) | `grad-dip-buy` | 5,898 | 5,143 | −12.24% | 0.228 | 0.644 | 1.09% | Indistinguishable from luck |
| `batch-1` | `grad-vol-spike` | 3,104 | 2,692 | −14.99% | 0.656 | 0.986 | 2.13% | Indistinguishable from luck |
| `batch-1` | `grad-age-6-control` | 6,165 | 5,381 | −13.04% | 1 | 1 | — | Inconclusive: the placebo has no spread |
| `batch-1` | `grad-launch-momentum` | 1,465 | 1,300 | −23.88% | 0.837 | 0.999 | 5.16% | Indistinguishable from luck |
| `batch-2` (N = 54) | `b2-spike-v100000-tp10000-sl4000-h72` | 2,412 | 2,317 | −11.23% | 0.896 | 1.00 | 2.60% | Indistinguishable from luck |

The `batch-1` cohort has 6,186 pools with candles. The `batch-2` cohort has 5,508. Each build excluded one migration
that CoinGecko does not index, `7zkZuuZQbvmtkav2ep96wkYdvo7bJttRnHPGXVcCiWiw`. That is 1 of 6,187 migrations in
`batch-1` and 1 of 5,509 in `batch-2`. The `batch-1` build used 14,824 CoinGecko HTTP attempts and 2,246 Solana RPC
attempts. The `batch-2` build reused unexpired candle responses and used 2,463 CoinGecko and 4 RPC attempts.

Powered by [CoinGecko API](https://www.coingecko.com/en/api) · On-chain data provided by
[GeckoTerminal](https://www.geckoterminal.com)

## Forward evaluations

Run `uv run placebo forward batch-1` or `uv run placebo forward batch-2` from the checkout. By default the
observation time is the current time minus 15 minutes, floored to a five-minute boundary. Use `--as-of` with a
whole-second ISO 8601 UTC timestamp to choose another observation time. An observation before the registered
report time is provisional. The verdict becomes available on or after the report time, using the registered cutoff.

A fresh build saves its cohort under `.cache/cohorts/` and prints CoinGecko HTTP attempts by endpoint. Pool candle
reads run with up to eight in flight by default. Use `--candle-concurrency` to change that limit and `--max-calls` to
set the CoinGecko budget, which defaults to 40,000 attempts. Use repeatable `--authority PUBKEY` options to include
known historical withdraw authorities. The result lists the authorities scanned and requires complete coverage.
Reuse an unexpired archive with `--cohort <fingerprint>` when its payload digest, registration signature, window,
grid and cutoff match and its scanned authorities include every `--authority` you pass. CoinGecko archives expire 24 hours after acquisition.

As a disclosed deviation from SEMANTICS_v1 S2, forward results list the IDs and count of migrations excluded after fresh
post-cutoff HTTP 404 responses from both CoinGecko's candle and pool lookups. A successful candle page or a contradictory
canonical listing prevents a complete build with that exclusion. The build is incomplete if exclusions exceed 1% of the
migration census.

Published forward results are computed from a clean checkout of the public repository so the evaluator commit
resolves on the server. `--publish` writes `registry/forward/<batch>.json` after the full 10,000 placebo replicates.
The cohort must use real CoinGecko candles, record every CoinGecko endpoint it used, and come from a clean builder at
the evaluator's Git commit and package-source digest. Forward publication files are excluded from the checkout's dirty check.

Version 2 uses kind `placebo/forward` and UTF-8 JSON with sorted object keys, two-space indentation, ASCII escapes and
one trailing LF. It contains aggregate counts and statistics, cohort fingerprints, registration and code provenance,
and any fallback attempts with up to 50 strata. Both exclusion fields are required, including when the count is zero.
Readers default omitted exclusion fields to empty values for version 1 only. Decisions awaiting settlement count as
censored. Publication refuses to replace a newer snapshot or replace a final result with a provisional result.
