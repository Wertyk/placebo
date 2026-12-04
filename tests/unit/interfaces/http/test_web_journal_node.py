"""Run the browser module tests in Node so they execute with the Python suite."""

import json
import shutil
import subprocess
from base64 import b64encode
from dataclasses import asdict, replace
from os import environ
from pathlib import Path

import pytest
from solders.hash import Hash
from solders.keypair import Keypair

from placebo import bootstrap
from placebo.domain.journal.chain import append_entry
from placebo.domain.registry.payload import REGISTRY_ADDRESS, RegistrationPayload
from placebo.domain.spec.canonical import canonical_bytes, spec_sha256
from placebo.interfaces.spec_input import parse_spec_json

ROOT = Path(__file__).resolve().parents[4]

NODE_TESTS = (
    "test_web_journal.cjs",
    "test_web_registry_core.cjs",
    "test_web_design.cjs",
    "test_web_forward.cjs",
    "test_web_wallet_audit.cjs",
)


@pytest.fixture
def registration_fixture(tmp_path: Path) -> Path:
    raw_spec = (ROOT / "specs/examples/spike.json").read_bytes()
    spec = parse_spec_json(raw_spec)
    digest = spec_sha256(spec)
    entry = append_entry(None, spec_sha256=digest, status="ok", cohort_fingerprint="a" * 64, semantics_hash="b" * 64)
    template = RegistrationPayload.from_json((ROOT / "registry/batch-1.json").read_bytes())
    payload = replace(template, batch="Café 🚀", specs=(digest,), n_trials=1, journal_head=entry.entry_hash)
    payer = str(Keypair.from_seed(bytes(range(32))).pubkey())

    def prepared(payload: RegistrationPayload) -> dict[str, object]:
        wire = bootstrap.build_unsigned_registration(payer, str(Hash.new_unique()), payload.memo())
        return {
            "canonical_payload": payload.canonical_bytes().decode("ascii"),
            "payload_sha256": payload.sha256(),
            "memo": payload.memo(),
            "spec_preimages": {digest: canonical_bytes(spec).decode("ascii")},
            "journal": {"entries": [asdict(entry)], "specs": {digest: json.loads(raw_spec)}},
            "registry": REGISTRY_ADDRESS,
            "transaction_base64": b64encode(wire).decode("ascii"),
            "last_valid_block_height": 10,
        }

    lab_payload = replace(payload, batch="browser-test")
    demo_payload = RegistrationPayload.from_json((ROOT / "web/spike/demo-payload.json").read_bytes())
    fixture = {
        "prepared": prepared(payload),
        "lab_prepared": prepared(lab_payload),
        "lab_retry": prepared(lab_payload),
        "spike_prepared": prepared(demo_payload),
        "payer": payer,
        "report_at": payload.report_at,
        "label": payload.batch,
    }
    path = tmp_path / "registration.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")
    return path


@pytest.mark.parametrize("filename", NODE_TESTS)
def test_browser_modules_under_node(filename: str, registration_fixture: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    completed = subprocess.run(  # noqa: S603
        [node, "--experimental-vm-modules", "--test", str(Path(__file__).with_name(filename))],
        env={**environ, "PLACEBO_REGISTRATION_FIXTURE": str(registration_fixture)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
