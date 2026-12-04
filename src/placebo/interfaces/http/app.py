"""Same-origin strategy lab, Solana registry and static assets."""

import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import lru_cache
from http import HTTPStatus
from mimetypes import guess_file_type
from os import getenv
from pathlib import Path, PurePath
from time import time

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.types import Scope

from placebo import bootstrap
from placebo.application.ports_onchain import OnchainReadError
from placebo.domain.errors import PlaceboError
from placebo.domain.spec.errors import SpecError
from placebo.interfaces.execution_report import REPORT_PATH
from placebo.interfaces.http.envelope import error_response
from placebo.interfaces.http.limits import Limits
from placebo.interfaces.http.rate_limit import DEFAULT_RATES, TokenBuckets
from placebo.interfaces.http.registry_cache import RegistryCache
from placebo.interfaces.http.routers import registry, registry_browser
from placebo.interfaces.http.routers.execution import execution_router
from placebo.interfaces.http.routers.lab import lab_router
from placebo.interfaces.http.routers.search import CHECKOUT_SEARCH, search_router
from placebo.interfaces.http.routers.wallet_audit import WalletAuditJobs, wallet_audit_router
from placebo.interfaces.http.run_store import RunStore

_WEB = Path(__file__).resolve().parents[4] / "web"
_LOG = logging.getLogger(__name__)
_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
        "frame-ancestors 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class _CachedStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code in (HTTPStatus.OK, HTTPStatus.NOT_MODIFIED):
            file_path = PurePath(path)
            media_type = guess_file_type(file_path)[0] or ""
            cache_for_week = (file_path.is_relative_to("vendor/fonts") and media_type.startswith("font/")) or (
                file_path.is_relative_to("assets") and media_type.startswith("image/")
            )
            response.headers["Cache-Control"] = "public, max-age=604800" if cache_for_week else "no-cache"
        return response


def create_app(  # noqa: PLR0913
    *,
    cohort_dir: Path | None = None,
    demo_path: Path = Path("demo/recorded-run.json"),
    search_path: Path = CHECKOUT_SEARCH,
    execution_check_path: Path = REPORT_PATH,
    clock: Callable[[], float] = time,
    limits: Limits | None = None,
) -> FastAPI:
    limits = limits or Limits()
    directory = bootstrap.cache_directory() / "cohorts" if cohort_dir is None else cohort_dir
    wallet_jobs = WalletAuditJobs(directory, clock)

    @asynccontextmanager
    async def lifespan(_application: FastAPI) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            await wallet_jobs.close()

    application = FastAPI(title="Placebo", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    application.state.build_info = lru_cache(maxsize=1)(bootstrap.read_build_info)
    application.state.rate_limiter = TokenBuckets(DEFAULT_RATES | limits.rates, clock)
    application.state.trust_fly_proxy = getenv("PLACEBO_TRUST_FLY_PROXY", "").lower() == "true"
    application.state.clock = clock
    application.state.registry_cache = RegistryCache(clock)
    store = RunStore(clock, capacity=limits.run_store_capacity, ttl=limits.run_store_ttl_seconds)

    @application.exception_handler(HTTPException)
    def http_error(request: Request, error: HTTPException) -> Response:
        return error_response(request, error.status_code, str(error.detail), dict(error.headers or {}))

    @application.exception_handler(RequestValidationError)
    def validation_error(request: Request, _error: RequestValidationError) -> Response:
        return error_response(request, 422, "Invalid request parameters.")

    @application.exception_handler(SpecError)
    def spec_error(request: Request, error: SpecError) -> Response:
        return error_response(request, 422, {"path": error.path, "message": error.message})

    @application.exception_handler(PlaceboError)
    def placebo_error(request: Request, _error: PlaceboError) -> Response:
        return error_response(request, 422, "The request could not be processed.")

    @application.exception_handler(OnchainReadError)
    def rpc_error(request: Request, _error: OnchainReadError) -> Response:
        return error_response(request, 502, "Solana mainnet RPC is unavailable or returned invalid data.")

    @application.middleware("http")
    async def headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        try:
            response = await call_next(request)
        except Exception as error:
            _LOG.error("Unhandled %s in Placebo HTTP service", type(error).__name__)
            response = error_response(request, 500, "Internal server error.")
        response.headers.update(_SECURITY_HEADERS)
        if request.url.path == "/api" or request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @application.get("/healthz")
    async def healthz() -> Response:
        return Response(content="ok", media_type="text/plain")

    application.include_router(registry.router, prefix="/api")
    application.include_router(registry_browser.router, prefix="/api")
    application.include_router(wallet_audit_router(wallet_jobs), prefix="/api")
    application.include_router(lab_router(directory, demo_path, clock, limits, store), prefix="/api")
    application.include_router(search_router(search_path), prefix="/api")
    application.include_router(execution_router(execution_check_path), prefix="/api")
    application.mount("/", _CachedStaticFiles(directory=_WEB, html=True), name="web")
    return application


app = create_app()
