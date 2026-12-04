"""Solana wallet preparation and finalized registration status."""

import json
from base64 import b64encode
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool

from placebo import bootstrap
from placebo.application.ports_onchain import OnchainReadError
from placebo.application.ports_registry import REGISTRATION_BLOCKHASH_COMMITMENT
from placebo.application.use_cases.read_registry import RegistrationAlreadyFinalizedError, registration_record
from placebo.domain.registry.payload import InvalidRegistrationWindowError, RegistrationPayload
from placebo.interfaces.http.envelope import api_provenance
from placebo.interfaces.http.limits import MAX_REGISTRY_BYTES
from placebo.interfaces.http.rate_limit import rate_limit
from placebo.interfaces.http.request_body import read_json
from placebo.interfaces.published_registry import load_published_payloads
from placebo.interfaces.registry_provenance import verify_provenance

router = APIRouter()
_CHECKOUT = Path(__file__).resolve().parents[5]
_DEMO_PAYLOAD = _CHECKOUT / "web" / "spike" / "demo-payload.json"
_PUBLISHED_PAYLOADS = _CHECKOUT / "registry"


def registry_envelope(request: Request, *, preparing: bool = False) -> dict[str, object]:
    commitment = (
        {"blockhash_commitment": REGISTRATION_BLOCKHASH_COMMITMENT} if preparing else {"commitment": "finalized"}
    )
    return {
        "provenance": {**api_provenance(request).model_dump(), "chain": "solana:mainnet", **commitment},
        "attribution": [],
    }


async def _registration_request(request: Request) -> tuple[str, RegistrationPayload]:
    try:
        data = await read_json(request, limit=MAX_REGISTRY_BYTES, too_large="Registration request exceeds 16 KiB.")
        if not isinstance(data, dict) or data.keys() != {"payer", "payload"} or not isinstance(data["payer"], str):
            raise ValueError
        return data["payer"], RegistrationPayload.from_json(json.dumps(data["payload"]).encode("ascii"))
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid registration payload or request.") from None


def _verify_wallet_provenance(payload: RegistrationPayload) -> bool | None:
    canonical = payload.canonical_bytes()
    if canonical == _DEMO_PAYLOAD.read_bytes():
        return True
    publications, _ = load_published_payloads(_PUBLISHED_PAYLOADS)
    published = publications.get(payload.sha256())
    if published is None or canonical != published.canonical_bytes():
        return None
    verify_provenance(payload, cwd=_PUBLISHED_PAYLOADS.parent)
    return False


@router.post("/registry/unsigned", dependencies=[Depends(rate_limit("registry_unsigned"))])
async def unsigned_registration(request: Request) -> dict[str, object]:
    payer, payload = await _registration_request(request)
    try:
        demo = await run_in_threadpool(_verify_wallet_provenance, payload)
    except OSError, ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Unverified registration provenance.") from None
    if demo is None:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "This route accepts only the DEMO or an exact published registration. "
            "Use /api/registry/payload for custom registrations.",
        )
    try:
        prepared = await run_in_threadpool(
            bootstrap.prepare_wallet_registration, payload, payer, reject_duplicates=not demo
        )
    except RegistrationAlreadyFinalizedError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from None
    except OnchainReadError:
        if demo:
            raise
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "The finalized registry check is unavailable."
        ) from None
    except InvalidRegistrationWindowError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from None
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid Solana fee payer.") from None
    return {
        "demo": demo,
        "canonical_payload": prepared.canonical_payload.decode("ascii"),
        "payload_sha256": prepared.payload_sha256,
        "memo": prepared.memo,
        "registry": prepared.registry_address,
        "transaction_base64": b64encode(prepared.unsigned_transaction).decode("ascii"),
        "last_valid_block_height": prepared.last_valid_block_height,
        **registry_envelope(request, preparing=True),
    }


@router.get("/registry/{signature}/status", dependencies=[Depends(rate_limit("registry_status"))])
def registration_status(request: Request, signature: str) -> dict[str, object]:
    try:
        transaction = bootstrap.read_solana_registration_transaction(signature)
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid Solana transaction signature.") from None

    try:
        digest = registration_record(transaction).memo_hash if transaction is not None else None
    except ValueError:
        digest = None  # The finalized body is available, but does not meet the registry rules.

    if digest is not None:
        request.app.state.registry_cache.note_finalized(digest)
    return {
        "finalized": transaction is not None,
        "block_time": transaction.block_time if transaction is not None else None,
        "slot": transaction.slot if transaction is not None else None,
        "fee_lamports": transaction.fee_lamports if transaction is not None else None,
        "payer": transaction.payer if transaction is not None else None,
        "failed": transaction.failed if transaction is not None else None,
        "registration": digest is not None,
        "payload_sha256": digest,
        **registry_envelope(request),
    }
