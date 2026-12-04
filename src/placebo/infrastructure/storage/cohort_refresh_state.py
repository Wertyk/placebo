"""Volume-wide refresh lock and durable quota checkpoints."""

import json
import logging
import os
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import TypeAdapter

from placebo.application.use_cases.refresh_cohort import RefreshBudget, RefreshState, RefreshStatus

_LOG = logging.getLogger(__name__)
_BUDGET = TypeAdapter(RefreshBudget)
_STATE = TypeAdapter(RefreshState)


class CohortRefreshStorage:
    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._budget = directory / "cohort-refresh-budget.json"
        self._state = directory / "cohort-refresh-status.json"

    @contextmanager
    def lock(self) -> Generator[None]:
        from fcntl import LOCK_EX, flock  # noqa: PLC0415

        self._directory.mkdir(parents=True, exist_ok=True)
        with (self._directory / ".cohort-refresh.lock").open("ab") as stream:
            flock(stream.fileno(), LOCK_EX)
            yield

    def read_budget(self) -> RefreshBudget | None:
        try:
            budget = _BUDGET.validate_json(self._budget.read_bytes(), strict=True)
        except FileNotFoundError:
            return None
        if budget.allowance < 1 or not isfinite(budget.next_eligible_at):
            raise ValueError("Invalid cohort refresh budget checkpoint")
        return budget

    def save_budget(self, budget: RefreshBudget) -> None:
        self._write(self._budget, asdict(budget))

    def reset_budget(self) -> None:
        self._budget.unlink(missing_ok=True)
        self._sync_directory()

    def read_state(self) -> RefreshState | None:
        try:
            return _STATE.validate_json(self._state.read_bytes(), strict=True)
        except OSError, ValueError:
            return None

    def set_state(self, status: RefreshStatus, now: float, reason: str | None = None) -> None:
        state = RefreshState(status, now, reason)
        if state.status != "building":
            prior = self.read_state()
            if prior is not None and (prior.status, prior.reason) == (state.status, state.reason):
                return
        try:
            self._write(self._state, asdict(state))
        except OSError as error:
            _LOG.warning("Could not save cohort refresh status (%s)", type(error).__name__)

    def _write(self, path: Path, payload: dict[str, object]) -> None:
        with NamedTemporaryFile(dir=self._directory, encoding="utf-8", mode="w", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(payload, handle, allow_nan=False, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
                temporary.replace(path)
                self._sync_directory()
            finally:
                temporary.unlink(missing_ok=True)

    def _sync_directory(self) -> None:
        directory = os.open(self._directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
