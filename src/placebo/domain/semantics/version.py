"""Version and sampling constants shared with the registration manifest."""

from hashlib import sha256

SEMANTICS_VERSION = "placebo/semantics/v1"
BASE_FEE_LAMPORTS = 5_000
PLACEBO_SEED = int.from_bytes(sha256(b"placebo/semantics/v1").digest()[:8], "big")
PLACEBO_B = 10_000
PLACEBO_LAUNCH_BUCKET_BARS = 72
PLACEBO_COLLISION_LIMIT_PERCENT = 1
PLACEBO_COLLISION_STATUS = "unreliable: strata too small"
PLACEBO_NULL_DESCRIPTION = (
    "Each uncensored attempt is replaced by an attempt on a random sibling pool in the same 6-hour launch bucket, "
    "at the same age and with similar recent volume. Non-filled attempts count as 0. When fallback is used, "
    "we report it and draw from the whole launch bucket-and-age group. A collision reuses a pool when all candidates "
    "have already been drawn. The result shows the total collisions and their rate. Above 1%, the p-value is still "
    'shown with the flag "unreliable: strata too small".'
)
