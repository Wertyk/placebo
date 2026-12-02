"""Build and sign legacy Solana registration transactions."""

from pathlib import Path

from solders.hash import Hash
from solders.instruction import Instruction
from solders.keypair import Keypair
from solders.message import Message
from solders.pubkey import Pubkey
from solders.system_program import ID, TransferParams, transfer
from solders.transaction import SanitizeError, Transaction

from placebo.domain.registry.payload import MEMO_PROGRAM_ADDRESS, memo_hash

MEMO_PROGRAM_ID = Pubkey.from_string(MEMO_PROGRAM_ADDRESS)
REGISTRY = Pubkey.find_program_address([b"placebo-registry"], MEMO_PROGRAM_ID)[0]


def registration_payer(payer: str) -> Pubkey:
    try:
        payer_key = Pubkey.from_string(payer)
    except ValueError:
        raise ValueError("invalid Solana payer public key") from None
    if not payer_key.is_on_curve() or payer_key in (MEMO_PROGRAM_ID, ID):
        raise ValueError("the Solana fee payer must be a signable public key")
    return payer_key


def build_unsigned_registration(payer: str, blockhash: str, memo: str) -> bytes:
    memo_hash(memo)
    payer_key = registration_payer(payer)
    recent_blockhash = Hash.from_string(blockhash)
    instructions = [
        Instruction(MEMO_PROGRAM_ID, memo.encode("ascii"), []),
        transfer(TransferParams(from_pubkey=payer_key, to_pubkey=REGISTRY, lamports=0)),
    ]
    message = Message.new_with_blockhash(instructions, payer_key, recent_blockhash)
    tx = Transaction.new_unsigned(message)
    try:
        tx.sanitize()
    except SanitizeError:
        raise ValueError(
            "the Solana fee payer must be a signable wallet public key (instruction program IDs are invalid)"
        ) from None
    return bytes(tx)


def sign_registration(unsigned_transaction: bytes, signer: Keypair) -> bytes:
    tx = Transaction.from_bytes(unsigned_transaction)
    tx.sign([signer], tx.message.recent_blockhash)
    return bytes(tx)


class LocalRegistrationSigner:
    def __init__(self, keypair: Keypair) -> None:
        self._keypair = keypair

    @classmethod
    def from_file(cls, path: Path) -> LocalRegistrationSigner:
        try:
            return cls(Keypair.from_json(path.expanduser().read_text(encoding="utf-8")))
        except OSError, ValueError, RuntimeError:
            raise ValueError("unable to read a valid Solana keypair from SOLANA_KEYPAIR_PATH") from None

    @property
    def payer(self) -> str:
        return str(self._keypair.pubkey())

    def sign(self, unsigned_transaction: bytes) -> bytes:
        return sign_registration(unsigned_transaction, self._keypair)
