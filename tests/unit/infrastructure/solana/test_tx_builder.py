import pytest
from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.message import Message
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.system_program import ID, decode_transfer
from solders.transaction import Transaction

from placebo.domain.registry.payload import REGISTRY_ADDRESS, memo_text
from placebo.infrastructure.solana.tx_builder import (
    MEMO_PROGRAM_ID,
    REGISTRY,
    build_unsigned_registration,
    sign_registration,
)


def test_registry_pda_is_fixed_and_off_curve() -> None:
    assert str(MEMO_PROGRAM_ID) == "MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr"
    assert Pubkey.find_program_address([b"placebo-registry"], MEMO_PROGRAM_ID)[0] == REGISTRY
    assert str(REGISTRY) == REGISTRY_ADDRESS
    assert str(REGISTRY) == "D1RrJyUDXTFwdd933qSifhQSvbDmEXutq1TUC7zMSVau"
    assert not REGISTRY.is_on_curve()


def _account_meta(message: Message, index: int) -> AccountMeta:
    header = message.header
    signer = index < header.num_required_signatures
    if signer:
        writable = index < header.num_required_signatures - header.num_readonly_signed_accounts
    else:
        writable = index < len(message.account_keys) - header.num_readonly_unsigned_accounts
    return AccountMeta(message.account_keys[index], signer, writable)


def test_low_unsigned_transaction_per_account_flags_and_local_signature() -> None:
    payer = Keypair()
    blockhash = Hash.new_unique()
    memo = memo_text("a" * 64)
    wire = build_unsigned_registration(str(payer.pubkey()), str(blockhash), memo)
    tx = Transaction.from_bytes(wire)
    message = tx.message
    assert message.recent_blockhash == blockhash
    assert tx.signatures == [Signature.default()]
    assert message.account_keys[0] == payer.pubkey()
    assert message.header.num_required_signatures == 1
    assert message.header.num_readonly_signed_accounts == 0
    assert message.header.num_readonly_unsigned_accounts == len(message.program_ids())

    memo_ix, transfer_ix = message.instructions
    assert _account_meta(message, memo_ix.program_id_index) == AccountMeta(MEMO_PROGRAM_ID, False, False)
    assert memo_ix.accounts == b""
    assert memo_ix.data == memo.encode("ascii")
    assert _account_meta(message, transfer_ix.program_id_index) == AccountMeta(ID, False, False)
    accounts = [_account_meta(message, index) for index in transfer_ix.accounts]
    assert accounts == [AccountMeta(payer.pubkey(), True, True), AccountMeta(REGISTRY, False, True)]
    decoded = decode_transfer(Instruction(ID, transfer_ix.data, accounts))
    assert decoded["lamports"] == 0

    signed = Transaction.from_bytes(sign_registration(wire, payer))
    assert signed.message == message
    signed.verify()


def test_h2_builder_has_no_lamports_override() -> None:
    with pytest.raises(TypeError, match="lamports"):
        build_unsigned_registration(
            str(Keypair().pubkey()),
            str(Hash.new_unique()),
            memo_text("a" * 64),
            lamports=1_000_000_000,  # ty: ignore[unknown-argument]
        )
