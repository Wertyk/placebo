"""Prepare and submit registrations, or inspect the finalized registry."""

import json
from base64 import b64encode
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, cast

import typer

from placebo import bootstrap
from placebo.application.ports_onchain import OnchainReadError
from placebo.application.use_cases.read_registry import read_registry
from placebo.domain.journal.chain import TrialEntry
from placebo.domain.registry.payload import (
    REGISTRY_ACTIVATION_SLOT,
    InvalidRegistrationWindowError,
    RegistrationPayload,
    report_cutoff,
)
from placebo.domain.registry.record import RegistrationRecord, verify_registration_commitment
from placebo.domain.spec.canonical import spec_sha256
from placebo.interfaces.registry_provenance import (
    frozen_manifest,
    journal_commitment,
    read_trial_journal,
    require_publishable_path,
    verify_provenance,
)
from placebo.interfaces.spec_input import parse_spec_json
from placebo.interfaces.strict_json import loads

app = typer.Typer(help="Inspect finalized Solana registrations.")


def _semantics_manifest(path: Path) -> dict[str, str]:
    value = loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("semantics manifest must be a JSON object")
    return cast("dict[str, str]", value)


def _parse_payload(raw: bytes) -> RegistrationPayload:
    try:
        return RegistrationPayload.from_json(raw)
    except UnicodeDecodeError, json.JSONDecodeError, RecursionError:
        raise ValueError("expected a UTF-8 registration JSON object") from None


def _spec_hash(path: Path) -> str:
    return spec_sha256(parse_spec_json(path.read_bytes()))


def _publication_path(batch: str) -> Path:
    if batch in {".", ".."} or "/" in batch or "\\" in batch:
        raise ValueError("batch must be a single filename component for publication")
    return Path("registry") / f"{batch}.json"


def _publish_payload(path: Path, canonical: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as staged:
        staged.write(canonical)
        staged.flush()
        try:
            path.hardlink_to(staged.name)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != canonical:
                raise ValueError("this batch already has a different published payload") from None


def _build_payload(  # noqa: PLR0913, PLR0917
    batch: str,
    specs: list[Path],
    report_at: int,
    semantics_manifest: Path | None,
    n_trials: int | None,
    journal_entries: tuple[TrialEntry, ...] | None,
    *,
    revision: str,
) -> RegistrationPayload:
    hashes = tuple(sorted({_spec_hash(path) for path in specs}))
    commit, manifest = frozen_manifest(revision)
    if semantics_manifest is not None and _semantics_manifest(semantics_manifest) != manifest:
        raise ValueError(f"supplied semantics manifest does not match Git commit {commit}")
    trial_count, journal_head = len(hashes) if n_trials is None else n_trials, None
    if journal_entries is not None:
        trial_count, journal_head = journal_commitment(journal_entries, hashes)
        if n_trials is not None and n_trials != trial_count:
            raise ValueError("--n-trials contradicts the verified journal trial count")
    payload = RegistrationPayload(
        batch, hashes, manifest, commit, report_at, report_cutoff(report_at), trial_count, journal_head
    )
    verify_provenance(payload, manifest)
    return payload


def register(  # noqa: PLR0913, PLR0917
    payload_file: Annotated[Path | None, typer.Option("--payload")] = None,
    batch: Annotated[str | None, typer.Option()] = None,
    specs: Annotated[
        list[Path] | None, typer.Option("--spec", help="Strategy JSON file. Repeat for each spec.")
    ] = None,
    report_at: Annotated[int | None, typer.Option(help="Report time in Unix seconds.")] = None,
    git_commit: Annotated[str | None, typer.Option(help="Git revision for --batch. Defaults to HEAD.")] = None,
    semantics_manifest: Annotated[Path | None, typer.Option(help="JSON output of placebo semantics manifest.")] = None,
    n_trials: Annotated[
        int | None, typer.Option(help="If supplied, must equal the verified distinct trial count.")
    ] = None,
    journal: Annotated[Path | None, typer.Option(help="JSON array of trial journal entries.")] = None,
    payer: Annotated[str | None, typer.Option(help="Fee payer public key for browser-wallet signing.")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print unsigned bytes without sending (default).")] = False,
    send: Annotated[bool, typer.Option("--send", help="Sign and submit to mainnet.")] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Confirm submission and the Solana transaction fee.")] = False,
) -> None:
    """Prepare a batch registration or explicitly submit it to Solana mainnet."""
    if send and (dry_run or not yes):
        raise typer.BadParameter("--send requires --yes and conflicts with --dry-run")
    if yes and not send:
        raise typer.BadParameter("--yes requires --send")
    if payload_file is not None and any(
        field is not None for field in (batch, specs, report_at, semantics_manifest, n_trials, git_commit)
    ):
        raise typer.BadParameter("--payload conflicts with payload-building options")

    try:
        journal_entries = read_trial_journal(journal.read_bytes()) if journal is not None else None
        if payload_file is not None:
            payload = _parse_payload(payload_file.read_bytes())
            verify_provenance(payload)
            if journal_entries is not None and journal_commitment(journal_entries, payload.specs) != (
                payload.n_trials,
                payload.journal_head,
            ):
                raise ValueError("--journal must match the payload journal head and trial count")
        else:
            if batch is None or not specs or report_at is None:
                raise typer.BadParameter("provide --payload or --batch, --spec and --report-at")
            revision = "HEAD" if git_commit is None else git_commit
            payload = _build_payload(
                batch, specs, report_at, semantics_manifest, n_trials, journal_entries, revision=revision
            )

        path = _publication_path(payload.batch)
        require_publishable_path(path)
        signer = None
        if send or payer is None:
            signer = bootstrap.solana_registration_signer()
            if payer is not None and payer != signer.payer:
                raise ValueError("--payer must match the configured local keypair when sending")
            payer = signer.payer
        with bootstrap.solana_registry_chain() as chain:
            prepared = bootstrap.prepare_solana_registration(payload, payer, chain, reject_duplicates=True)
            typer.echo(prepared.canonical_payload.decode("ascii"))
            typer.echo(f"sha256={prepared.payload_sha256}")
            typer.echo(f"memo={prepared.memo}")
            typer.echo(f"registry={prepared.registry_address}")
            if send and signer is not None:
                signed = signer.sign(prepared.unsigned_transaction)
                _publish_payload(path, prepared.canonical_payload)
                typer.echo(f"payload_path={path}")
                typer.echo(f"signature={chain.send_raw_transaction(signed)}")
            else:
                typer.echo(f"unsigned_transaction_base64={b64encode(prepared.unsigned_transaction).decode('ascii')}")
    except (OnchainReadError, OSError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None


def _verify_record(
    record: RegistrationRecord, payloads: dict[str, RegistrationPayload], *, has_activation_history: bool
) -> dict[str, object]:
    result = {**asdict(record), "memo_hash": record.memo_hash}
    if record.authority_unverified:
        reason = (
            "RPC ledger history is unverified back to the v1 activation slot"
            if not has_activation_history
            else "registry evidence at or before the earliest known slot is incomplete or contradictory"
        )
        return {**result, "verification": "authority-unverified", "reason": reason}
    if record.duplicate_of is not None:
        return {**result, "verification": "duplicate"}
    payload = payloads.get(record.memo_hash)
    if payload is None:
        return {**result, "verification": "payload-missing"}
    result["batch"] = payload.batch
    try:
        verify_registration_commitment(record, payload)
        verify_provenance(payload)
    except InvalidRegistrationWindowError as error:
        return {**result, "verification": "invalid-window", "reason": str(error)}
    except (OSError, ValueError) as error:
        return {**result, "verification": "provenance-unverified", "reason": str(error)}
    return {**result, "verification": "verified"}


@app.command("list")
def list_registrations(
    limit: Annotated[int | None, typer.Option(min=1, help="Maximum number of indexed signatures to display.")] = None,
    payload_dir: Annotated[Path, typer.Option(help="Directory of published payload JSON files.")] = Path("registry"),
) -> None:
    """Report finalized chain records, local verification and any read gaps as JSON."""
    try:
        with bootstrap.solana_registry_chain() as chain:
            registry = read_registry(chain, limit=limit)
    except OnchainReadError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None

    local_errors: list[dict[str, str]] = []
    payloads: dict[str, RegistrationPayload] = {}
    for path in sorted(payload_dir.glob("*.json")):
        try:
            raw = path.read_bytes()
            payload = _parse_payload(raw)
            if raw != payload.canonical_bytes():
                raise ValueError("publication file must contain the exact canonical payload bytes")
            payloads[sha256(raw).hexdigest()] = payload
        except (OSError, ValueError) as error:
            local_errors.append({"path": str(path), "reason": str(error)})
    typer.echo(
        json.dumps(
            {
                "records": [
                    _verify_record(record, payloads, has_activation_history=registry.has_activation_history)
                    for record in registry.records
                ],
                "activation_slot": REGISTRY_ACTIVATION_SLOT,
                "first_available_block": registry.first_available_block,
                "scanned": registry.scanned,
                "failed": registry.failed,
                "unparseable": registry.unparseable,
                "issues": [asdict(issue) for issue in registry.issues],
                "local_errors": local_errors,
            },
            sort_keys=True,
        )
    )
