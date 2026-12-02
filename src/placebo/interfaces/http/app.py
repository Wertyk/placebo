"""Same-origin web assets and Solana registry endpoints."""

import json
from base64 import b64encode
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from placebo import bootstrap
from placebo.application.ports_onchain import OnchainReadError
from placebo.application.use_cases.read_registry import RegistrationAlreadyFinalizedError, registration_record
from placebo.domain.registry.payload import InvalidRegistrationWindowError, RegistrationPayload
from placebo.interfaces import strict_json
from placebo.interfaces.registry_provenance import verify_provenance

MAX_REQUEST_BYTES = 16 * 1024
_WEB = Path(__file__).resolve().parents[4] / "web"
_DEMO_PAYLOAD = _WEB / "spike" / "demo-payload.json"
_CHAIN_METADATA = {"provenance": {"chain": "solana:mainnet", "commitment": "finalized"}, "attribution": []}

app = FastAPI(title="Placebo", docs_url=None, redoc_url=None)


@app.exception_handler(OnchainReadError)
def _rpc_error(_request: Request, _error: OnchainReadError) -> JSONResponse:
    return JSONResponse(
        {"detail": "Solana mainnet RPC is unavailable or returned invalid data."},
        status_code=status.HTTP_502_BAD_GATEWAY,
    )


def _too_large() -> HTTPException:
    return HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "Registration request exceeds 16 KiB.")


async def _registration_request(request: Request) -> tuple[str, RegistrationPayload]:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            length = int(content_length)
        except ValueError:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid Content-Length.") from None
        if length > MAX_REQUEST_BYTES:
            raise _too_large()

    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Expected application/json.")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_REQUEST_BYTES:
            raise _too_large()
        body.extend(chunk)

    try:
        data = strict_json.loads(bytes(body))
        if not isinstance(data, dict) or data.keys() != {"payer", "payload"} or not isinstance(data["payer"], str):
            raise ValueError
        return data["payer"], RegistrationPayload.from_json(json.dumps(data["payload"]).encode("ascii"))
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid registration payload or request.") from None


def _verify_wallet_provenance(payload: RegistrationPayload) -> bool:
    demo = payload.canonical_bytes() == _DEMO_PAYLOAD.read_bytes()
    if not demo:
        verify_provenance(payload)
    return demo


@app.post("/api/registry/unsigned")
async def unsigned_registration(request: Request, response: Response) -> dict[str, object]:
    payer, payload = await _registration_request(request)
    try:
        demo = await run_in_threadpool(_verify_wallet_provenance, payload)
    except OSError, ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Unverified registration provenance.") from None
    try:
        prepared = await run_in_threadpool(
            bootstrap.prepare_wallet_registration, payload, payer, reject_duplicates=not demo
        )
    except RegistrationAlreadyFinalizedError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from None
    except InvalidRegistrationWindowError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from None
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid Solana fee payer.") from None
    response.headers["Cache-Control"] = "no-store"
    return {
        "demo": demo,
        "canonical_payload": prepared.canonical_payload.decode("ascii"),
        "payload_sha256": prepared.payload_sha256,
        "memo": prepared.memo,
        "registry": prepared.registry_address,
        "transaction_base64": b64encode(prepared.unsigned_transaction).decode("ascii"),
        "last_valid_block_height": prepared.last_valid_block_height,
        **_CHAIN_METADATA,
    }


@app.get("/api/registry/{signature}/status")
def registration_status(signature: str, response: Response) -> dict[str, object]:
    try:
        transaction = bootstrap.read_solana_registration_transaction(signature)
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid Solana transaction signature.") from None

    try:
        digest = registration_record(transaction).memo_hash if transaction is not None else None
    except ValueError:
        digest = None  # The finalized body is available, but does not meet the registry rules.

    response.headers["Cache-Control"] = "no-store"
    return {
        "finalized": transaction is not None,
        "block_time": transaction.block_time if transaction is not None else None,
        "slot": transaction.slot if transaction is not None else None,
        "failed": transaction.failed if transaction is not None else None,
        "registration": digest is not None,
        "payload_sha256": digest,
        **_CHAIN_METADATA,
    }


app.mount("/", StaticFiles(directory=_WEB, html=True), name="web")
