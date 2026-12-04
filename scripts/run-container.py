"""Supervise the single web process and its independently restarted refresher."""

import os
import signal
import subprocess
import time
from types import FrameType

SHUTDOWN_SECONDS = 25
MAX_BACKOFF_SECONDS = 60


def check_registration() -> None:
    status = subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=all"],
        capture_output=True,
        check=False,
        text=True,
    )
    if status.stdout:
        disable_registration("Wallet registration requires a clean Git checkout.")
        print(f"Dirty Git paths:\n{status.stdout}", end="", flush=True)
        return
    if os.environ.get("PLACEBO_WALLET_REGISTRATION", "").lower() != "true":
        return
    head = subprocess.run(["git", "rev-parse", "--verify", "HEAD^{commit}"], capture_output=True, check=False)
    if head.returncode or status.returncode:
        disable_registration("Wallet registration requires a Git checkout with a valid HEAD.")
        return
    manifest = subprocess.run(
        ["python", "-c", "from placebo.interfaces.http.registry_input import registration_build; registration_build()"],
        capture_output=True,
        check=False,
    )
    if manifest.returncode:
        disable_registration("Wallet registration requires a checkout matching the frozen v1 manifest.")


def disable_registration(reason: str) -> None:
    print(f"WARNING: {reason}", flush=True)
    os.environ["PLACEBO_WALLET_REGISTRATION"] = "false"
    os.environ["PLACEBO_WALLET_REGISTRATION_DISABLED_REASON"] = reason


def stop(children: tuple[subprocess.Popen[bytes], ...]) -> None:
    deadline = time.monotonic() + SHUTDOWN_SECONDS
    for child in children:
        child.terminate()
    for child in children:
        try:
            child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def main() -> int:
    stopping = False

    def request_shutdown(_signum: int, _frame: FrameType | None) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)
    check_registration()
    if stopping:
        return 0

    web = subprocess.Popen(["placebo", "serve", "--host", "0.0.0.0", "--port", "8080"])
    refresher = None
    retry_at = 0.0
    started = 0.0
    backoff = 1
    try:
        while not stopping and web.poll() is None:
            now = time.monotonic()
            if refresher is not None and (code := refresher.poll()) is not None:
                refresher = None
                if now - started >= MAX_BACKOFF_SECONDS:
                    backoff = 1
                print(f"Cohort refresher exited (status {code}). Restarting in {backoff}s.")
                retry_at = now + backoff
                backoff = min(backoff * 2, MAX_BACKOFF_SECONDS)
            if refresher is None and now >= retry_at:
                try:
                    refresher = subprocess.Popen(["placebo", "cohort", "refresh"])
                    started = now
                except OSError:
                    print(f"Cohort refresher could not start. Retrying in {backoff}s.")
                    retry_at = now + backoff
                    backoff = min(backoff * 2, MAX_BACKOFF_SECONDS)
            time.sleep(0.2)
    finally:
        stop((web,) if refresher is None else (web, refresher))
    return 0 if stopping else web.returncode or 1


if __name__ == "__main__":
    raise SystemExit(main())
