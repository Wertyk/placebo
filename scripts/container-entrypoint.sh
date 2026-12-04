#!/bin/sh
set -eu
exec 2>&1

# A newly mounted volume is root-owned. Only this setup runs as root.
install -d -m 0750 -o placebo -g placebo /data/cache
exec gosu placebo:placebo tini -- python /app/scripts/run-container.py
