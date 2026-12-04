"""Serve the published execution check without reading market data."""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException

from placebo.interfaces.execution_report import ExecutionReport, read_execution_report
from placebo.interfaces.http.rate_limit import rate_limit
from placebo.interfaces.http.schemas import Attribution, ReportModel, attribution


class Available(ExecutionReport):
    available: Literal[True] = True
    attribution: tuple[Attribution, ...]


class Unavailable(ReportModel):
    available: Literal[False] = False


def execution_router(path: Path) -> APIRouter:
    router = APIRouter()

    @router.get("/execution-check", dependencies=[Depends(rate_limit("read"))])
    def execution_check() -> Available | Unavailable:
        try:
            report = read_execution_report(path)
        except FileNotFoundError:
            return Unavailable()
        except ValueError, OverflowError, RecursionError:
            raise HTTPException(500, "Invalid execution check report.") from None
        return Available(**dict(report), attribution=attribution("real"))

    return router
