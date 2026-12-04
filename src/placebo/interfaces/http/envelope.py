"""Standard API provenance and sanitized error documents."""

from fastapi import Request
from fastapi.responses import JSONResponse

from placebo.application.use_cases.run_strategy import BuildInfo
from placebo.domain.semantics.version import SEMANTICS_VERSION
from placebo.interfaces.http.schemas import ErrorResponse, Provenance


def build_provenance(build: BuildInfo) -> Provenance:
    return Provenance(semantics_version=build.semantics.semantics_version, git_sha=build.git_sha, dirty=build.dirty)


def api_provenance(request: Request) -> Provenance:
    try:
        return build_provenance(request.app.state.build_info())
    except Exception:
        return Provenance(semantics_version=SEMANTICS_VERSION, git_sha=None, dirty=None)


def error_response(
    request: Request,
    status_code: int,
    detail: str | dict[str, str],
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        ErrorResponse(detail=detail, provenance=api_provenance(request)).model_dump(mode="json"),
        status_code=status_code,
        headers=headers,
    )
