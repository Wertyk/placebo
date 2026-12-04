# Registry

Each `<batch>.json` file holds the exact canonical payload bytes of a batch registered on Solana mainnet. The
registration memo is `placebo/v1 <sha256 of the file>`. `uv run placebo registry list` reads every registration from
the chain and checks it against these files.

| Batch | Payload sha256 | Report at (UTC) | Transaction | Slot | Block time (UTC) |
|---|---|---|---|---|---|
| `batch-1` | `1bc09db8adf7fe97d96697e368d5ef8fea945bd722cf1342a04c425c7615de93` | 2026-12-13 00:00 | [63WmHRzZ…b9rvBNB](https://solscan.io/tx/63WmHRzZiis411XF8RJQWZxPcxeuzWQDdHp2By8e4AT4NMy6QYKtMn8Fb2yDuyGKPpJsYzWc1b3CNorydb9rvBNB) | 476980423 | 2026-12-03 13:02:26 |

`batch-1` commits four strategies from `specs/examples/` (`n_trials` = 4): the volume spike, the dip buy, the launch
momentum and the control. The control signals on every graduate at age 6 bars; with the 1-bar latency its earliest
fill is at age 7.

The forward cohort includes only pools that migrated strictly after the registration block time,
2026-12-03 13:02:26 UTC. The candle grid starts at that time floored to 5 minutes (13:00:00 UTC), so a qualifying
pool keeps a first candle that opens before registration. The final evaluation cuts off at `t_end` =
2026-12-13 00:00 UTC.
