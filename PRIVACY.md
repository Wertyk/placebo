# Privacy policy

## Accounts and page assets

Placebo has no accounts, cookies or analytics. Scripts and fonts are served from the same origin. The site
does not load scripts from third-party servers.

## What the server receives

When the lab opens, it automatically requests the recorded demo, service status, spec schema and examples.
It then sends the public default example spec for validation. A status request can delete an expired local cohort archive
and create an empty lock file while checking local market-data availability. These are public example data and cache
housekeeping. The archive and lock file contain no user submissions.

The lab sends the current spec for validation after an edit or when you click Check. When you run a
strategy, it sends the spec, the selected cohort fingerprint or synthetic seed, and the trial journal with
its available specs to compute the evaluation. The lab sends the run ID automatically to fetch the first
page of the trade ledger and sends it again for subsequent pages you request. Selecting a journal file
for import sends it for validation before it can replace the local journal.

Opening a registry record sends its memo hash to retrieve the public record. If you verify a saved registration
bundle or select a bundle file to import, the site sends the payload, strategy preimages and journal for verification.

When you prepare a registration, the service receives the fee payer’s wallet public key, label, report
time, selected specs and journal to build the unsigned transaction. The signing demo sends the wallet public
key and demo payload instead. Connecting a wallet alone keeps the address in the browser. After submission, the
site sends the transaction signature to check finality.

When you run a wallet audit, the service receives the entered public Solana wallet address and how many
wallets you screened. The lab polls for results using a random job ID.

## Storage and logs

The HTTP service processes submitted specs, journals, bundles and fee payer addresses in memory for the
request. It does not write those submissions to disk or log their contents. It keeps a derived trade
ledger and run provenance in process memory for paging. Anyone with the run ID can read that ledger while
it is available. The default expiry for reads is one hour, shortened to the source cohort's expiry for CoinGecko
runs. The cache holds up to 64 runs and can evict
entries sooner. An expired entry is removed when looked up. A cache write removes all expired entries.

The wallet audit uses the submitted address in memory and does not log it or store its trade tape on disk.
Derived wallet audit results stay in memory up to 24 hours, ending when the source cohort expires. Anyone
with the job ID can read its result for up to an hour. The volume holds daily audit counters and CoinGecko
attempt timestamps without wallet addresses or IPs.

The service uses the client IP address to enforce rate limits with a bounded in-memory cache. Older entries
are evicted as the cache fills. There is no time-based expiry for those entries. Wallet audits use a separate
in-memory record of each IP address’s audit requests in the last hour. A later wallet audit request removes
entries older than an hour.

Registry and search requests can populate an in-memory index of public chain data to display records and check
registrations. The index includes payers, signatures, memo hashes, slots and block times. The snapshot is
replaced by a successful refresh. Reads can trigger a refresh after 60 seconds and can use a stale snapshot
for up to ten minutes when the RPC fails. These limits govern serving and refresh. The snapshot stays in
memory until replacement or restart.

The service tracks up to 1,024 pending finality hashes in memory until the address index catches up. Hashes
are removed when the index includes them or evicted in oldest-first order at capacity. The 60-second
notification window suppresses repeat refresh requests. Passing that window leaves the hash in memory.
A separate provenance cache retains up to 128 successful checks of published registration artifacts against
Git, to reuse them on later reads. It evicts the least recently used entry at capacity and has no timed expiry.

The HTTP service keeps no user data beyond the in-memory caches described here. A restart clears those
caches. Placebo is hosted on Fly.io in Ashburn, Virginia (`iad`). Fly.io collects the container's stdout logs.
Uvicorn access logs are disabled. The app can log error types and warnings about public registry memos for
diagnostics. The cohort refresher logs counts, timing and outcome summaries.

Fly reports that the volume storing the market-data cache is encrypted at rest. The operator purges expired
data every five minutes. The cache contains public market data and cohort archives. Scheduled volume snapshots
are disabled.

## Browser storage

The site stores the journal and strategy preimages in `localStorage` under `placebo.journal.v1` for later
lab sessions. It stores registration bundles under `placebo.registrations.v1` so you can recover, download
or verify them. A bundle contains the payload, strategy preimages, journal and, after submission, the
transaction signature. Copies stay in the browser until you clear or replace them. The site sends their
contents only when you use the actions described above. Downloading a copy saves it to your device.

## External services and public transactions

The HTTP service calls CoinGecko only for wallet audits. It sends the entered wallet address to CoinGecko’s
API to fetch its public trades. The CLI and cohort refresher also request data from CoinGecko using public
identifiers. The HTTP service uses the configured Solana RPC for public registry reads and recent
blockhashes. It sends the public transaction signature to that RPC when checking finality. These requests
do not forward submitted specs, journals, bundles or the fee payer address.

Your wallet submits the registration. The wallet’s fee payer address, memo hash, signature and other
transaction details are public on Solana and permanent. Placebo does not publish your bundle for you.

## Deletion requests and contact

To request deletion of data held by the service operator, open a privacy request on
[Wertyk/placebo](https://github.com/Wertyk/placebo) and ask for a private way to share any details needed to
identify your data. GitHub issues are public. Keep personal information and bundle contents out of the issue.
You can remove browser copies by clearing the site’s local storage and deleting any downloaded files.
Solana transactions are permanent and cannot be deleted by the operator.
