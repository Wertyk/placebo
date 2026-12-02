"""Read-only mainnet check for a finalized zero-lamport registration."""

import argparse
from dataclasses import asdict

from placebo import bootstrap
from placebo.application.ports_onchain import OnchainReadError
from placebo.application.use_cases.read_registry import registration_record, registry_signatures, verify_registry_index
from placebo.domain.registry.payload import REGISTRY_ADDRESS


def check(signature: str) -> None:
    with bootstrap.solana_registry_chain() as chain:
        tx = chain.get_transaction(signature)
        if tx is None:
            raise ValueError("transaction is unavailable at finalized commitment")
        record = registration_record(tx)
        hit = next((hit for hit in registry_signatures(chain) if hit.signature == signature), None)
        if hit is None:
            raise ValueError("signature is absent from the finalized REGISTRY index")
        if hit.failed:
            raise ValueError("transaction failed in the finalized signature index")
        verify_registry_index(hit, tx)

    for key, value in {
        "registry": REGISTRY_ADDRESS,
        **asdict(record),
        "memo_hash": record.memo_hash,
        "transfer_lamports": 0,
    }.items():
        print(f"{key}={value}")
    print("Finalized zero-lamport registration is indexed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("signature", help="Public transaction signature from placebo register")
    args = parser.parse_args()
    try:
        check(args.signature)
    except (OnchainReadError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
