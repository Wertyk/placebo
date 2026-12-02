# Placebo evaluation semantics v1

Version `placebo/semantics/v1`. The executable reference is
[`reference_v1.py`](src/placebo/domain/semantics/reference_v1.py). S1–S15 govern reference evaluation and cohort inputs.
S16–S19 freeze the statistic and sampling contract. The reference returns strategy attempts and their mean. The
placebo sampler ships in TASK-14. The tests use a small oracle with exhaustive matching and the same settlement rules.

## Grid and data

### S1. Grid, candles and decision times

Each bar is 300 seconds. A source candle timestamp is its interval start. Pool row `p`, local bar `i`, maps to global
bar `g = g0[p] + i`, with start `t0_unix + 300*g` and close 300 seconds later. Decide at the close. A candle with
start `900` and `t0_unix = 600` maps to global bar `1`. Result trade indices are pool-local.

For the base asset of a WSOL-quoted CoinGecko pool, take native OHLC in SOL per token from the `currency=token`
series and `volume_usd` from the `currency=usd` series of the same pool. Fetch both at the same bar resolution and
join by interval start. A bar present in only one series is a coverage gap. Classifying an interval as non-traded
requires established coverage and absence from both series. USD price conversion is prohibited. Volume features
use only `volume_usd`. See the [CoinGecko pool OHLCV reference](https://docs.coingecko.com/reference/pool-ohlcv-contract-address).

GeckoTerminal candle `open` is the preceding close, the last trade's average execution price. It can differ from
the post-trade marginal spot. Use the reported `open` as the execution reference price `P` for each fill, including
on the first candle. A manual check of 624 unique trades across three candles counted 19, 1, and 600 (page cap) trades
in `[t, t+300)` and zero in `[t-300, t)`, with exact highs and closes, volume deviations of +0.12% and 0.00% for the two
complete candles, and opens +9.01% and +1.69% above their first in-bar trade prices.

Tests `test_r2_timestamped_candle_maps_to_global_bar_one`, `test_r2_h5_identical_usd_candles_cannot_supply_native_drawdown`,
`test_r2_h4_candle_average_is_the_proxy_even_when_marginal_slippage_would_reject`,
`test_coingecko_builder_uses_interval_start_opens_and_missing_bars`, `test_invalid_grid_vectors_and_shapes`.

### S2. Common observation cutoff, missing bars and the migration census

V1 activates at Solana mainnet slot `S0 = 476628959`, observed at finalized commitment on 2026-12-02 at 16:04:13 UTC.
No v1 registration can precede S0. A registration requires a finalized transaction at or after S0 with `meta.err`
equal to `null`. Apply these rules to its compiled top-level instructions in any order.

1. Exactly one account-free Memo v2 instruction under `MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr` with ASCII data
   `placebo/v1 <hash>`, where `<hash>` is exactly 64 lowercase hexadecimal characters.
2. Exactly one System Program (`11111111111111111111111111111111`) instruction with instruction index `2` (`Transfer`).
   Its data is exactly 12 bytes, a little-endian `u32` equal to `2` followed by a little-endian `u64` equal to `0`.
   It has exactly two account indexes in order, the fee payer and `REGISTRY`. The registry address is
   `D1RrJyUDXTFwdd933qSifhQSvbDmEXutq1TUC7zMSVau`, the program-derived address under Memo v2 with the single
   UTF-8 seed `placebo-registry`.
3. Any remaining instruction must belong to Compute Budget (`ComputeBudget111111111111111111111111111111`) or
   Lighthouse (`L2TExMFKdjpN9kozasaurPirfHy9P8sbXoAN1qA3S95`).

For each payload hash, the authoritative registration is the matching v1 registration in the lowest slot. If several
registrations tie at the lowest slot, use the lexicographically smallest base58 signature. Transactions in the same
slot share one block time. Only the authoritative registration is eligible for forward evaluation. S15 specifies how
to verify its payload and source provenance.

The registrant submits each payload once. Before signing or preparing wallet transaction bytes, check the finalized
registry index and refuse a payload hash with an existing registration. Verifiers must use a complete-history archive
for the finalized chain and registry index from S0 through the verification point. A gap can leave an
earlier duplicate invisible to a verifier who sees a later registration, even when S0 remains available.

The cohort has one cutoff `T_end` in Unix seconds, aligned to a 300-second boundary. A backtest uses its declared cohort
end.

A forward cohort uses `t0_unix = floor(registration_block_time / 300) * 300`, with the authoritative registration's
block time in Unix seconds. Include only pools that migrated strictly after that block time. Keep a qualifying pool's
first traded candle even when its interval starts before registration. A final forward evaluation uses the registered
cutoff `floor(report_at / 300) * 300`, which must be strictly after `t0_unix`. The payload commits this cutoff through
its `report_at` in Unix seconds. An interim evaluation at `as_of < report_at` uses
`T_as_of = floor(as_of / 300) * 300` as the cohort's `T_end` and is labelled provisional.
Apply S8 to this actual observation window for both strategy and placebo, so unresolved decisions within the
administrative censoring horizon are censored. Do not encode bars that have yet to close as missing. The grid satisfies
`T_end = t0_unix + 300*n_global`, exposed as `cohort.t_end_unix`. Local bar zero is a pool's first five-minute bar
containing a trade inside the cohort window. Its observed window `[0, n_bars[p])` runs through the last bar that closes
at or before `T_end`, including that close. Enforce `n_bars[p] = n_global - g0[p]` with no other cap.
A snapshot with no closed bars can have an empty grid and no candle rows.

Candles with no trades are absent at the source. Inside the observed window the builder represents each such interval
with zero `volume_usd`, OHLC copied from the previous close, and `tradeable = False`. It occupies a grid bar, contributes
to age, features and close-based decisions, and cannot fill either leg. Array padding is outside the observed window.
The cutoff is independent of death. Keep a dead pool's non-tradeable bars through the common cutoff. The evaluator
never reads `alive_now`.

Record migrations with no trades in the cohort window in `provenance.no_trade_pool_ids`. The corresponding
`no_trade_pool_count` is the length of that immutable list of IDs. These migrations have no candle rows or local ages,
produce no strategy decisions, and cannot satisfy the age and observation predicates in S17. The census includes both
these IDs and the pool IDs with rows. Preserve the census in the fingerprint and NPZ. Establish coverage before labeling
a migration as having no trades. The descending scan assumes finalized block times are non-decreasing with slot.
Buffer consecutive slots whose index timestamps are at or after the exclusive upper bound. Confirm the lowest slot
in each run with its finalized slot time or transaction-body time. A confirmed time at or after the upper bound also
excludes the higher slots in that run. Otherwise check the next higher slot, and check finalized bodies for any slot
confirmed in the window. If two confirmed times violate slot order, confirm every buffered slot individually,
including any previously excluded by inference, and report the fallback. Confirm the first slot below the lower
bound independently before ending the scan. Timestamp disagreement or missing confirmation leaves a gap to retry
before treating the census as complete.

Record the validated `candle_provider` in provenance and the NPZ fingerprint. The values are `coingecko`, `synthetic`,
and `fixture`. Use `coingecko` for CoinGecko candles regardless of the source label for the whole cohort.
Use the earliest original acquisition timestamp of any cached
source data in the cohort. For `coingecko`, both NPZ save and load require an acquisition age in `[0, 24 hours]`. An
optional load `max_age` can shorten the read interval. Copying or saving preserves the acquisition timestamp.
An expired CoinGecko archive is deleted when detected on load or save. Run `placebo cache purge` to remove expired
CoinGecko cohort NPZ archives recursively from `.cache`, or supply a directory as a positional argument. New saves
require a `.npz` suffix. Purge discovers archives by format metadata regardless of filename. It covers unopened
archives and preserves fresh, synthetic and unrelated files. For legacy Placebo archives, provider detection matches
`coingecko` case-insensitively at word boundaries in the source label and uses save time if acquisition time is unavailable.
Save publication and expiry deletion use the same per-target interprocess lock. Recheck the target's expiry while
holding the lock before unlinking it. For other providers the optional age check uses the save timestamp.

Tests `test_r3_h3_registration_620_keeps_the_qualified_pools_600_candle`,
`test_r3_expired_archives_removed_on_load_save_and_cache_purge`,
`test_r4_purge_discovers_suffixless_archives_and_rejects_new_suffixless_saves`,
`test_r4_legacy_coingecko_word_boundaries_trigger_expiry`,
`test_r4_purge_and_fresh_replace_hold_the_same_interprocess_target_lock`,
`test_h5_five_flat_bars_at_report_cutoff_cannot_be_capped_at_four`,
`test_r2_h6_interim_cutoff_censors_pending_exit_instead_of_writing_it_off`,
`test_r2_stale_coingecko_cannot_be_saved_or_loaded_under_any_source_label`,
`test_empty_cohort_has_a_fingerprint`, `test_missing_and_padding_must_copy_previous_close`,
`test_padding_cannot_be_traded_even_with_flat_prices_and_zero_volume`,
`test_missing_bars_carry_close_and_never_fill`, `test_written_off_dead_pool_and_alive_snapshot_is_ignored`,
`test_trade_free_migration_is_in_census_and_outside_candle_rows`,
`test_coingecko_builder_uses_interval_start_opens_and_missing_bars`,
`test_coingecko_24h_ceiling_and_resave_preserve_acquisition`,
`test_opening_facts_across_mayhem_shares`, `test_full_universe_matches_analytic_rug_expectation_and_survivors_exceed_it`.

### S3. Opening facts

A cohort stores four immutable vectors of shape `[n_pools]`. `open_q0_lamports` is positive effective WSOL in lamports
at migration. `open_b0_raw` is positive opening base reserves in raw units. Both are `int64`. `base_decimals` is `int64`
in `[0, 18]`. `mayhem` is a boolean migration fact. All four participate in the cohort fingerprint and NPZ round-trip.
For forward cohorts, take `q0`, `b0`, base decimals, and mode from each pool's finalized Pump-to-PumpSwap migration
transaction. Use the `create_pool` deposits and authenticated `CreatePoolEvent` to obtain the opening reserves and
check decimals against the token balances. Reconcile effective `q0` with the opening quote vault and any signed virtual
quote offset. Read the Mayhem flag at pool creation. The standard example below opens at 84,990,359,056 WSOL lamports
and 206,900,000,000,000 raw base units at six base decimals. The Mayhem example opens with the same base amount and
60,483,747 WSOL lamports. [Standard migration](https://solscan.io/tx/36oBztCX46YZPZqi5PVYpXaAKTGokHru7c8RunUBPywBMHprz3dxB9L164XBgdFArh5ZMvV2wKtR8wHTkDR4KHdW) · [Mayhem migration](https://solscan.io/tx/47GnQ7798VjRk4Jx5AMihcL3YcsRQHc2gNL2beZnSWoLGpFP11AdHaEyxztXM4FM9GN1ATPykHJtLQEbpQsLA85C)

The Mayhem flag does not change eligibility, fee rates, or formulas. Pricing uses each pool's own reserves.
NPZ v4 requires all four facts, the common cutoff and the expanded provenance including the candle provider. Rebuild older archives from source.

The synthetic builder uses `84_990_359_056` quote lamports for standard pools, `206_900_000_000_000` raw base units and
six base decimals. Each pool independently has probability `mayhem_share` of being Mayhem, with quote lamports sampled
uniformly from the integers `60_000_000` through `1_900_000_000`, inclusive. Each synthetic candle series starts at the generated spot ratio
`(q0 / 1_000_000_000) / (b0 / 10**base_decimals)` and subsequently applies the sampled price returns.

Tests `test_opening_facts_validate_units_dtype_and_shape`, `test_each_opening_fact_is_snapshotted_and_fingerprinted`,
`test_round_trip`, `test_load_rejects_tampering`, `test_legacy_archive_requires_rebuilding_with_opening_facts`,
`test_opening_facts_across_mayhem_shares`,
`test_mayhem_share_is_a_probability`, `test_entry_slippage_limit_and_opening_reserve_units`,
`test_seed_6_flat_mayhem_spot_uses_its_opening_reserve_ratio`.

## Features and entries

### S4. Historical features and the inclusive age range

At a decision bar `t`, use bars with local indices at most `t`. Only observed ages `0..max_age_bars`, inclusive, can
produce a decision. `age = t`. A condition with an undefined feature is false. All entry conditions must be true.

Tests `test_max_age_is_inclusive_and_all_conditions_must_match`,
`test_future_bars_cannot_change_past_decisions_and_fills_respect_latency`.

### S5. Feature formulas

All indexed endpoints below are inclusive. Price-based features use basis points. Volume is in USD and `vol` thresholds
are in whole USD.

| Feature | Value at `t` | Undefined when |
| --- | --- | --- |
| `ret(n)` | `10_000 * (close[t] / close[t-n] - 1)` | `t < n` |
| `vol(n)` | Sum `volume_usd[t-n+1..t]` | `t < n-1` |
| `vol_ratio(n,m)` | `10_000 * ((vol(n)/n) / (vol(m)/m))` | `t < max(n,m)-1` or the computed denominator mean is zero, including when `vol(m) = 0` |
| `dd(n)` | `10_000 * (close[t] / max(high[t-n+1..t]) - 1)`, at most zero | `t < n-1` |
| `since_launch` | `10_000 * (close[t] / open[0] - 1)` | Always defined for finite arithmetic |

Tests `test_feature_windows_terms_and_inclusive_comparisons`,
`test_zero_denominator_is_undefined_but_zero_numerator_can_match`.

### S6. Float policy

Use IEEE 754 binary64, round to nearest with ties to even. Convert array elements to scalars before arithmetic and integer
thresholds to binary64 before comparison. Respect expression order in the formulas, round each operation, and disable
fused operations and reassociation. Sum volume from earliest to latest, starting at `0.0` and adding one value at a time.
A nonfinite feature or denominator mean in S5 is undefined. `gte` means `>=`, and `lte` means `<=`, with no epsilon,
quantization, or integer rounding. Execution requires finite positive reserves and prices and finite trade amounts.
Inputs outside that arithmetic range raise an error instead of returning a partial result. Fees and token amounts are
continuous, with no on-chain unit rounding.

Tests `test_feature_windows_terms_and_inclusive_comparisons`, `test_float64_inclusive_threshold_has_no_epsilon`,
`test_volume_sums_left_to_right_in_binary64`, `test_nonfinite_feature_is_undefined_and_unrepresentable_reserves_raise`,
`test_cpmm_trade_costs_and_prices`.

### S7. First signal

Scan each pool in ascending local bar order. Its only entry decision is the first bar `t` satisfying S4–S6. Later signals
in that pool are ignored whatever the result of the first decision.

Tests `test_r2_h3_rejected_early_attempt_still_claims_pool_and_gives_seven_of_64_tail`,
`test_first_signal_is_final_even_when_slippage_rejects_it`,
`test_future_bars_cannot_change_past_decisions_and_fills_respect_latency`.

### S8. Censoring and entry fill

Let `L = latency_bars >= 1` and `H = max_hold_bars`. Classify the decision as `censored` if
`t + 2*L + H >= n_bars[p]`. This administrative check precedes all fill logic and uses only `t`, the fixed window length,
and the spec. Censored decisions count in the audit counters and do not enter either the strategy statistic or its
placebo candidates.

Otherwise, attempt the open of the first tradeable bar `f >= t + L` in the observed window. With no such bar, the outcome
is `unfilled`. S10 can reject the attempt at the selected bar. Both results are attempts under S16, with PnL of `0.0` and no trade or fees.

Tests `test_r2_h6_interim_cutoff_censors_pending_exit_instead_of_writing_it_off`,
`test_censoring_uses_decision_and_observed_length_instead_of_padding`,
`test_censoring_excludes_a_trade_even_if_an_early_stop_could_fill`, `test_missing_bars_carry_close_and_never_fill`,
`test_latency_applies_to_both_legs`, `test_entry_slippage_limit_and_opening_reserve_units`,
`test_future_bars_cannot_change_past_decisions_and_fills_respect_latency`,
`test_placebo_forced_entry_uses_same_execution_and_keeps_writeoffs`.

## Pricing and settlement

### S9. Reserve reconstruction at a candle price proxy

The DSL model `cpmm_pool_open_k` uses `K = (q0 / 1_000_000_000) * (b0 / 10**base_decimals)` in SOL times tokens.
Round each integer ratio to binary64 before multiplying, with the power of ten formed exactly as an integer.
Reconstruct `Q = sqrt(K * P)` and `B = sqrt(K / P)` at the candle-open reference price `P` from S1. Use the same
migration-time product on both legs. Apply the slippage limit to these model reserves.

This reconstruction approximates execution. The last trade's average price can overstate or understate the current
marginal spot, so the impact estimate can err in either direction. Even with unchanged `K`, a fee-free sale of 25
tokens from reserves of 100 SOL and 100 tokens returns 20 SOL, giving a trade average of `0.8` and marginal spot
`0.64`. A 1 SOL buy models about 111.80 bp at `0.8` and passes a 120 bp limit. At the actual 80 SOL quote reserve,
125 bp would exceed that limit. At a fixed marginal price, growth of effective `K` makes the opening-product model
estimate more impact. Boost and virtual reserve changes alter the effective reserves, and standard-pool reserve
assumptions can materially understate impact in small Mayhem pools. The model uses each pool's opening facts and
omits MEV.

Tests `test_r2_h4_candle_average_is_the_proxy_even_when_marginal_slippage_would_reject`,
`test_cpmm_trade_costs_and_prices`, `test_entry_slippage_limit_and_opening_reserve_units`.

### S10. Buy, fee and slippage

Let `N = notional_lamports / 1_000_000_000` SOL and `phi = pool_fee_bp / 10_000`. The buy fee is charged on top of
curve input, so `N_net = N / (1 + phi)` and the SOL pool fee is `N - N_net`. At `f`, compute `slippage = N_net / Q`.
Strictly greater than `max_entry_slippage_bp / 10_000` gives `slippage_rejected`. Equality is accepted. A successful buy
receives `T = B * N_net / (Q + N_net)` tokens and has pre-fee average entry price `P * (Q + N_net) / Q`.
The batch-1 specs use a fixed modelling fee of 125 bp per side. The cited buy sent 1,234,567,900 lamports
through the curve from a 1,250,000,000-lamport budget at a scheduled 125 bp with on-chain integer rounding. The cited
sell also had a scheduled fee of 125 bp. [Buy at 125 bp](https://solscan.io/tx/4B3kbYZGsinW8CweYRyEnYBGqk3UcKp8GSBQQjUd5hQo1n9Jjxrt2uufHSHsqjuYQZhx8J3cto1F2n9nXYP9qM8Y) · [Sell at 125 bp](https://solscan.io/tx/bo8BoY5X4fh77Z9p5Pb7QkXH6nWengk9p4D4QB9BRnwwGn1CVUyjPntmxeBcAV4uiVV4GcLPWbVQZxHH52YRCrJ)

Tests `test_h3_pumpswap_buy_fee_crosses_the_slippage_limit`, `test_entry_slippage_limit_and_opening_reserve_units`,
`test_first_signal_is_final_even_when_slippage_rejects_it`, `test_cpmm_trade_costs_and_prices`.

### S11. Sell and per-transaction costs

At exit candle-open reference `P_x`, reconstruct `Q_x, B_x` by S9. Compute `gross = Q_x * T / (B_x + T)`, pool fee `gross * phi`, and
`net = gross * (1 - phi)`. The exit price reported is the pre-fee `gross / T`, or `P_x` if `T = 0`.

The base fee is 5,000 lamports per signature (`BASE_FEE_LAMPORTS = 5_000`). Each filled leg models one signature and
also pays the spec's priority fee. Report each fee in SOL. For PnL, add the two fees in integer lamports before dividing by `1_000_000_000` to obtain `network_fee`.
With both legs filled, net SOL PnL is `net - N - 2*network_fee`. For zero notional and two fills this is exactly
`-2*network_fee`, with zero pool fees. The DSL requires a positive notional for registered strategies.
See the [Solana fee schedule](https://solana.com/developers/docs/core/fees).

Tests `test_h4_base_fee_flips_a_5000_lamport_gain_to_a_loss`, `test_cpmm_trade_costs_and_prices`,
`test_zero_size_costs_only_network_fees`, `test_rejects_invalid_values_with_paths`.

### S12. Exit decisions

Scan closes in ascending order from the entry fill bar `f`, including `f`, until the first trigger or the observed
window ends. At each close, check `close[j] <= entry_price * (1 - sl_bp / 10_000)` first (`stop_loss`), then
`close[j] >= entry_price * (1 + tp_bp / 10_000)` (`take_profit`), then `j == f + H` (`time`). The entry price is the
pre-fee average CPMM price. High and low do not trigger exits. Non-tradeable bars use their carried close in these
checks, including on the time deadline, because the holding clock runs on the fixed grid.

Tests `test_gap_through_stop_and_exit_conditions_start_on_entry_bar`, `test_take_profit_takes_precedence_over_time_and_uses_close`,
`test_exit_price_thresholds_are_inclusive`, `test_missing_bars_carry_close_and_never_fill`.

### S13. Exit fill and write-off

A decision at `j` fills at the actual open of the first observed tradeable bar `x >= j + L`. An adverse gap can move
the exit open past the stop. With no such bar, classify the filled entry as `written_off`, with net SOL PnL `-N - network_fee`.
The entry pool fee is already part of `N`. Charge base and priority fees for the entry leg only. There is no exit fill,
exit price or exit fee. If an entry delay leaves no observed
exit decision before the window ends, the result is also a write-off, with no exit decision bar. A later delay cannot
change the censor status assigned at entry decision time.

Tests `test_latency_applies_to_both_legs`, `test_gap_through_stop_and_exit_conditions_start_on_entry_bar`,
`test_written_off_dead_pool_and_alive_snapshot_is_ignored`, `test_delayed_entry_beyond_nominal_horizon_is_written_off`,
`test_full_universe_matches_analytic_rug_expectation_and_survivors_exceed_it`.

### S14. Result records and counters

Return immutable trades in cohort row order. Each records the pool ID, local decision and fill bars for each leg, fill
opens and pre-fee execution prices in SOL per token, tokens, pool, base and priority fees per leg, net SOL PnL, and outcome.
An absent exit bar or price is `None`. Counters satisfy
`decisions = filled + unfilled + slippage_rejected + censored`. `filled` counts the trades in the tuple, which includes
`written_off` entries. Pools with no signal add nothing to the counters. Return the uncensored first decisions as
`attempts`, with pool ID, local and global decision bar, and either the trade record or failed execution outcome.
Their order and the `mean_pnl_sol` field follow S16.

Tests `test_result_is_frozen_and_rejects_inconsistent_counts_or_bars`, `test_cpmm_trade_costs_and_prices`,
`test_written_off_dead_pool_and_alive_snapshot_is_ignored`, `test_no_entry_means_no_trades_for_statistic_or_placebo`.

### S15. Registration manifest

From the source checkout root, `placebo semantics manifest [--commit REVISION]` emits a compact canonical JSON object
followed by one LF. The revision defaults to `HEAD`. Read artifact bytes with `git cat-file blob <commit>:<path>`.
`semantics_version` is the string literal assigned to `SEMANTICS_VERSION` in the committed version module. Hash these
individual blobs with SHA-256 and encode each digest as lowercase hex.

| Field | Committed path |
| --- | --- |
| `semantics_sha256` | `SEMANTICS_v1.md` |
| `reference_sha256` | `src/placebo/domain/semantics/reference_v1.py` |
| `version_sha256` | `src/placebo/domain/semantics/version.py` |
| `spec_schema_sha256` | `schemas/spec-v1.schema.json` |

The schema is the canonical JSON export of `placebo.interfaces.schemas.spec.StrategySpecSchema.model_json_schema()`.
Canonical JSON here uses ASCII escapes, lexicographically sorted object keys, compact `,` and `:` separators,
no nonfinite numbers and no trailing LF in the hashed bytes. The version module holds the base fee and random-stream constants.

For `canonicalizer_sha256`, read the following committed blobs in this exact order. Prefix each blob with its length
in bytes as an unsigned 8-byte big-endian integer. Concatenate the length-and-blob pairs without separators and hash
that byte sequence with SHA-256. Paths serve only to select the blobs.

1. `src/placebo/domain/spec/errors.py`
2. `src/placebo/domain/spec/model.py`
3. `src/placebo/domain/spec/normalize.py`
4. `src/placebo/domain/spec/canonical.py`
5. `src/placebo/interfaces/strict_json.py`
6. `src/placebo/interfaces/spec_input.py`

The six canonicalizer modules may import only the Python standard library and modules from that list. Verification
uses the canonicalizer whose source digest matches the commit.

A published payload is a canonical JSON object with exactly these ten fields. Reject duplicate object keys. All integer
values use the JavaScript safe integer range, from `-(2^53 - 1)` through `2^53 - 1`.

| Field | Type and constraints |
| --- | --- |
| `kind` | String literal `placebo/registration`. |
| `version` | Integer `1`. |
| `batch` | Nonempty printable string with no leading or trailing whitespace. |
| `specs` | Nonempty array of sorted, unique lowercase 64-hex SHA-256 spec digests. |
| `semantics` | Object matching the complete manifest above, including the version string and all five digest strings. |
| `git_commit` | String of 40 lowercase hex digits identifying a Git commit. |
| `report_at` | Integer Unix timestamp in seconds. |
| `t_end` | Integer equal to `floor(report_at / 300) * 300`, strictly after the authoritative registration's floored block time. |
| `n_trials` | Integer equal to the number of distinct `specs` entries when `journal_head` is null, or distinct canonical spec hashes in the verified journal when it is present. |
| `journal_head` | `null` or a lowercase 64-hex SHA-256 digest naming the committed journal's final entry. |

For a non-null `journal_head`, read the regular file `registry/journals/<journal_head>.json` from `git_commit`.
Use UTF-8 JSON without a BOM or duplicate object keys, with an array of entries in sequence order. Array spacing and
object key order in the file may vary. Each entry has exactly `seq`, `prev_hash`, `spec_sha256`, `status`,
`cohort_fingerprint`, `semantics_hash`, and `entry_hash`. `seq` is a nonnegative safe integer starting at `0` and
increasing by one per entry. `status` is `ok`, `failed`, or `no_trades`. The remaining fields are lowercase 64-hex
SHA-256 digests. Use 64 zeroes for the genesis `prev_hash`, then the previous entry's `entry_hash`. Recompute each
`entry_hash` as SHA-256 of the compact canonical JSON object containing the other six fields, with no trailing LF.
The terminal digest must equal `journal_head`. Require every digest in `specs` to appear in the journal and every
journal `spec_sha256` to have a committed canonical preimage. Normalize regular JSON blobs under `specs/` at
`git_commit` with the frozen canonicalizer and hash those canonical bytes. The entire payload fails verification if
any journal digest lacks a match. Count distinct matched canonical hashes across all statuses. Multiple files or
journal entries that normalize to the same strategy contribute one trial.

To verify a registration, use the following steps.

1. Require `getFirstAvailableBlock` to report a slot at or before S0. Page the finalized `getSignaturesForAddress`
   index for `REGISTRY`, using each page's last signature as the next `before` cursor, and fetch finalized transaction
   bodies with `getTransaction`. Compare the first signature, slot, block time, and success with the index, including
   entries whose index reports failure. Apply S2 to identify the authoritative registration. If evidence for a
   potentially earlier registration is missing or contradictory, authority is unverified. A body with the matching
   signature that clearly fails the instruction rules can be ruled out based on those instructions.
2. Hash the exact published canonical payload bytes, with no trailing LF, and match the SHA-256 digest in the memo.
3. Resolve the payload's `git_commit` locally. Recompute the manifest from that commit with
   `placebo semantics manifest --commit <git_commit>` and match the entire payload `semantics` object. For every digest
   in `specs`, find a regular JSON file committed under `specs/` at that same commit whose normalized canonical bytes
   hash to that digest. Extract the committed blob before using `placebo spec normalize`. Verify the trial count
   against the batch specs or the committed journal as specified above.
4. Check `t_end == floor(report_at / 300) * 300` and `floor(registration_block_time / 300) * 300 < t_end`, using the
   authoritative block time from S2. Both times are in Unix seconds.

Tests `test_canonicalizer_imports_only_frozen_sources_or_stdlib`, `test_semantics_manifest_is_canonical_and_recomputes_each_hash`,
`test_manifest_ignores_checkout_line_endings_and_python_optimization`, `test_manifest_changes_when_a_committed_source_changes`,
`test_frozen_schema_matches_runtime_export`, `test_frozen_schema_matches_runtime_export_without_docstrings`,
`test_example_golden_hash`.

## Statistic and placebo

### S16. First attempts and the mean net SOL PnL

The strategy's attempts are its uncensored first-signal decisions under S7–S8. Each attempt uses the settled net SOL
PnL if it filled, including a write-off, and exactly `0.0` if it was unfilled or slippage-rejected. Such failures have
no trade or fees and still occupy the pool's one attempt. Sort attempts by `(global decision bar, pool_id)`, comparing
pool IDs by ascending Unicode code point order.

`T = fsum(PnL over attempts) / n_attempts` for the strategy and for each replicate. `fsum` is the exact real sum of
the binary64 inputs rounded once to binary64, nearest with ties to even, as in Python `math.fsum`. The sum is
permutation-invariant. Divide the rounded sum by `n_attempts` in binary64. For `(1.0, 2**-53, -1.0)`, the sum is
`2**-53` and the mean is `2**-53 / 3`. If there are no attempts, `T_obs` and the p-value are undefined and no draws
are made.

Tests `test_r2_h1_identical_ten_pool_portfolios_always_tie`,
`test_r2_h3_rejected_early_attempt_still_claims_pool_and_gives_seven_of_64_tail`,
`test_statistic_cancellation_rounds_the_exact_binary64_sum`, `test_no_entry_means_no_trades_for_statistic_or_placebo`.

### S17. Launch buckets, age strata and volume terciles

> Each uncensored attempt is replaced by an attempt on a random sibling pool in the same 6-hour launch bucket, at the same age and with similar recent volume. Non-filled attempts count as 0. When fallback is used, we report it and draw from the whole launch bucket-and-age group. A collision reuses a pool when all candidates have already been drawn. The result shows the total collisions and their rate. Above 1%, the p-value is still shown with the flag "unreliable: strata too small".

Blind first-signal rules tend to attempt pools young. Outcomes depend on age, including high early mortality, so
matching pools at the same calendar bar can compare different age exposures. Launch buckets limit calendar drift
while matching at the same decision age.

For pool `q`, the launch bucket is `k(q) = floor(g0[q] / 72)`. The 72 five-minute bars in each bucket start from the
cohort grid origin. `g0[q]` is the global bar of the pool's first traded candle. For an attempt `e` on pool `p` at local
age `a_e`, its population `P_e` contains each cohort pool `q` with `k(q) = k(p)`, `0 <= a_e <= max_age_bars`,
`a_e < n_bars[q]`, and `a_e + 2*L + H < n_bars[q]` by S8. The population depends on the cohort, bucket, age, and
strategy settings and is independent of attempt history.

For each pool in `P_e`, sum its own USD volumes at local bars `max(0, a_e-11)..a_e` in S6 order. This uses bars
through the candidate pool's own decision age and treats volumes before launch as zero. Rank by
`(matching volume, pool_id)` ascending. With population size `M`, zero-based rank `r` has tercile `floor(3*r/M)`.
If all three terciles have at least 10 pools, the strategy pool's tercile is its fixed group `G_e`. If any tercile is
smaller than 10, every attempt at that `(launch bucket, age)` uses all of `P_e`, including attempts from a larger
tercile. Record and disclose fallback per `(launch bucket, age)` with the population and tercile sizes. If `P_e` is a
singleton, the strategy pool is its only candidate.

Sort `G_e` by ascending pool ID. The strategy pool belongs to its own group. Ignore each candidate's entry conditions,
previous signals and `alive_now`. Execution leaves group membership fixed. Unfilled and slippage-rejected forced
attempts can be drawn and contribute `0.0` PnL.

For 28 age-zero pools in one launch bucket with volumes 1–28, the tercile sizes are `10, 9, 9`. Every attempt uses
all 28 IDs. In the round-one audit vector with 30 pools in one bucket and volumes 1–30, `p20` keeps peers `p20`–`p29`
when `p00` stops filling. With exit opens of 0.5 below `p20`, 1 for `p20`, and 2 above, the strategy trade and `p = 1`
both hold.

Tests `test_launch_bucket_boundary_and_singleton_fallback_respect_censoring`,
`test_fallback_is_recomputed_when_one_stratum_age_loses_a_pool_to_censoring`,
`test_placebo_null_description_matches_frozen_ui_copy`,
`test_r4_whole_stratum_fallback_keeps_a_zero_pnl_slippage_rejected_attempt`,
`test_r3_h1_age_wide_fallback_for_28_pools_has_exact_size_below_nominal`,
`test_h1_ranking_peers_are_stable_when_only_p00_stops_filling`, `test_placebo_tercile_and_fallback_vector`,
`test_r2_h3_rejected_early_attempt_still_claims_pool_and_gives_seven_of_64_tail`,
`test_trade_free_migration_is_in_census_and_outside_candle_rows`.

### S18. Past-only draws, collision diagnostics and p-value

For each replicate `b = 0..9_999`, start with `used = ∅` and visit attempts in S16 order by global decision bar and
pool ID. For attempt `e`, form `R = G_e \ used` in ascending pool ID order. Take one raw word `u` from S19. If
`R` is nonempty, select `R[(u * |R|) >> 64]`. Otherwise count one collision and select from the full ascending
`G_e` at index `(u * |G_e|) >> 64`. Compute the product wide enough to retain the upper bits. Consume exactly
one raw word for each attempt, including singletons and collisions. The draw uses the current group and earlier
selections only. Later attempts' groups, volumes and outcomes have no role in the draw.

Add the selected ID to `used`. Settle a forced attempt on the selected pool `q` at its own age `a_e`, corresponding
to global bar `g0[q] + a_e`, using S8–S13. The population precludes censoring. A forced attempt can complete,
write off, be unfilled or be slippage-rejected. Its net PnL follows S16 and it occupies the pool even when execution
fails. Use S16 to compute `T_b`. The one-sided p-value is `(1 + count(T_b >= T_obs)) / (10_000 + 1)`, including ties.

For a registration, use its verified `n_trials` from S15 to compute the Šidák adjustment
`p_adjusted = 1 − (1 − p)^n_trials`. At the 5% level, significance requires `p_adjusted <= 0.05` before rounding
for display. With raw `p = 126/10001` and `n_trials = 4`, the exact adjustment is
`1 − (9875/10001)^4 = 494703480899376/10004000600040001`. This is approximately `0.0494505648967472`, displayed as
`0.04945` when rounded to the nearest five decimal places. The adjusted p-value is undefined when the raw p-value is
undefined.

Report total collisions and collision rate `collisions / (B * n_attempts)` over all replicates. The result carries
status `unreliable: strata too small` exactly when the rate exceeds 1%. Compute and show the p-value with the flag.
At exactly 1% the flag is absent. With no attempts there are zero collisions and the rate and p-value are undefined.

Under H0, assume that pools within a `(launch bucket, age, volume tercile)` stratum are exchangeable with respect to
future outcomes. When fallback pools all terciles, exchangeability extends to the resulting `(launch bucket, age)`
group. This is a modelling assumption checked by empirical calibration. Within-bucket calendar effects and
correlated outcomes across pools remain uncontrolled.

The multiply-high mapping differs by at most one raw word per index. A rule that attempts every eligible pool at
one age, such as the age-six control, has identical or disjoint groups. Every pool is drawn exactly once, all scores
tie, and `p = 1` exactly.

For the first four replicates of a two-attempt example with disjoint pool IDs between groups, observed PnLs `(-1, 1)`
give `T_obs = 0`. In visit order the groups have PnLs `(-1, 0)` and `(-1, 0, 1)`. The means are `0.5, 0, -1, -0.5`.
If only these four replicates were used, the formula would give `3/5`.

In the 28-pool audit, the blind-selection tail for seven lower-return pools is `2333/3795 ≈ 0.614756`. Exactly
34,335 of 3,108,105 signal sets reject at 5%, an exact size of about 1.1047%.

The staggered-launch audit (R3-H2) falls outside the exchangeability assumption. All launches are in the same
six-hour bucket and the payoff depends on the within-bucket launch bar. Each
of three terciles has 10 young-launch and 10 older-launch pools. Of the 10 early blind signals in a tercile, let
`y` choose young-launch pools. Those `y` age-zero slots all hold young launches in the observed portfolio. The
candidate group includes the older launches at their own age zero. If only young launches earn the early payoff,
the exact conditional tie probability is `C(10,y) / C(20,y)` per tercile. With six young early selections per
tercile the joint tail is about `1.59e-7`. Weighting all `11**3` count vectors by their blind-selection probabilities
gives about 99.9999987% rejections at 5% for this counterexample.

The round-one and round-two A/B windows each fit inside one launch bucket. Their paired fair-coin tails remain
`1/8` and `7/64` respectively. The matched null pools siblings across windows within the bucket and gives
exact tails of `1/20` and `37/924`.

In the R4 fixed-signal audit, eight buckets have 30 pools each and 160 strategy attempts altogether. Later volume
sorting depends on the fair coin that determines the early payoff. The past-only draw fixes the early selection
before the later volume groups enter sampling. With the frozen stream and 10,000 replicates, 8 of 256 blind cohorts
reject at 5%. The regression compares this rate against the nominal level plus two binomial standard errors.

The calibration suite uses blind first signals on synthetic cohorts with about 16 launches per hour across three
buckets and an age-dependent rug hazard. It uses 499 replicates per strategy for the test. The CI sample has
240 strategies and the extended sample has 1,000. At a nominal 5%, the rejection rate must be at most
`0.05 + 2*sqrt(0.05*0.95/n_strategies)`. Default pytest excludes the slow test. Run the extended test with
`uv run pytest -m slow -s`. Production evaluation uses `B` from S19.

Tests `test_s18_adjustment_vector`, `test_r3_h1_age_wide_fallback_for_28_pools_has_exact_size_below_nominal`,
`test_r3_h2_staggered_launches_outside_the_exchangeability_assumption`,
`test_blind_first_signal_calibration_on_synthetic_rug_cohorts`,
`test_r2_h1_identical_ten_pool_portfolios_always_tie`,
`test_r2_h2_five_staggered_pairs_keep_same_age_portfolio`,
`test_r2_h3_rejected_early_attempt_still_claims_pool_and_gives_seven_of_64_tail`,
`test_h2_three_fair_ab_windows_change_from_pairwise_to_age_level_assignment`,
`test_r4_past_only_placebo_calibrates_the_fixed_signal_schedule`,
`test_placebo_draw_is_prefix_only_and_consumes_one_word_even_on_collision`,
`test_collision_diagnostics_flag_only_above_one_percent_and_keep_p_value`,
`test_statistic_and_placebo_draw_order_and_p_value_vector`.

### S19. Placebo version, seed and portable random stream

`PLACEBO_B = 10_000`. `PLACEBO_SEED` is the unsigned big-endian integer in the first eight bytes of
`SHA-256(UTF-8("placebo/semantics/v1"))`, namely `5427326730394985615`. The fixed semantics seed keeps equivalent
strategy rewrites from choosing another random stream through their spec hashes.

Initialize NumPy `PCG64(PLACEBO_SEED)` once per evaluation and consume `random_raw` words. Its fixed-seed compatibility
guarantee covers the raw integer stream. To reproduce it in another language, initialize 128-bit state
`s = 100435178046064020802942800717151905726` and increment `inc = 235945746865959719563661358284591290307`. For each
word first advance `s = (s * 47026247687942121848144207491837523525 + inc) mod 2**128`. XOR the upper and lower 64-bit
halves of the new state and rotate that unsigned 64-bit result right by `s >> 122` bits. The first two outputs are
`9460579793683131622` and `15430561414705986445`. See the [NumPy PCG64 compatibility guarantee](https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html).

Tests `test_placebo_version_seed_and_raw_stream_vector`, `test_statistic_and_placebo_draw_order_and_p_value_vector`.
