FROM python:3.15.2-slim-trixie@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e

COPY --from=ghcr.io/astral-sh/uv:0.13.6-debian@sha256:f09daa206efebee043d8e39ce5d71af377600e596fd22d504f7542a0886edc65 /usr/local/bin/uv /usr/local/bin/uv
RUN apt-get update \
    && apt-get install -y --no-install-recommends git gosu tini \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 placebo \
    && useradd --uid 10001 --gid 10001 --create-home placebo \
    && git config --system --add safe.directory /app

WORKDIR /app
COPY . /app
ARG EXPECTED_SHA
RUN test -d .git \
    && { test -z "$EXPECTED_SHA" || test "$(git rev-parse HEAD)" = "$EXPECTED_SHA"; } \
    && test "$(cat .python-version)" = "$(python -c 'import platform; print(platform.python_version())')" \
    && git sparse-checkout set --no-cone '/*' '!/media/' \
    && { dirty="$(git status --porcelain)"; test -z "$dirty" \
         || { printf 'The build context must be a clean checkout; changed paths:\n%s\n' "$dirty" >&2; exit 1; }; } \
    && UV_NO_CACHE=1 uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:${PATH}" \
    PLACEBO_CACHE_DIR="/data/cache" \
    PYTHONDONTWRITEBYTECODE="1" \
    PYTHONUNBUFFERED="1"

EXPOSE 8080
STOPSIGNAL SIGTERM
ENTRYPOINT ["/bin/sh", "/app/scripts/container-entrypoint.sh"]
