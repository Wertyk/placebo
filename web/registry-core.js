export const REGISTRY = "D1RrJyUDXTFwdd933qSifhQSvbDmEXutq1TUC7zMSVau";
export const BUNDLE_KEY = "placebo.registrations.v1";
export const BUNDLE_LIMIT = 50;
export const BUNDLE_FULL = "50 registration bundles are saved. Download and remove one on the registry page first.";
export const HEX = /^[0-9a-f]{64}$/;
export const LABEL = /^[a-z0-9][a-z0-9-]{0,47}$/;
const MEMO_V2 = "MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr";
const SYSTEM_PROGRAM = "11111111111111111111111111111111";
const KIND = "placebo/registration-bundle";
const BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const BASE58_RE = /^[1-9A-HJ-NP-Za-km-z]+$/;

export const isObject = value => Boolean(value) && typeof value === "object" && !Array.isArray(value);
const keysMatch = (value, keys) => isObject(value) && Object.keys(value).length === keys.length &&
  keys.every(key => Object.hasOwn(value, key));

function compareKeys(a, b) {
  const left = Array.from(a);
  const right = Array.from(b);
  for (let i = 0; i < Math.min(left.length, right.length); i++) {
    const difference = left[i].codePointAt(0) - right[i].codePointAt(0);
    if (difference) return difference;
  }
  return left.length - right.length;
}

// Python's v1 JSON uses Unicode code point ordering, ASCII escapes and compact separators.
function canonicalJson(value) {
  if (typeof value === "string") {
    return JSON.stringify(value).replace(/[\x7f-\uffff]/g, char =>
      "\\u" + char.charCodeAt(0).toString(16).padStart(4, "0"));
  }
  if (value === null || typeof value === "boolean" || Number.isSafeInteger(value)) return JSON.stringify(value);
  if (Array.isArray(value)) return "[" + value.map(canonicalJson).join(",") + "]";
  if (isObject(value)) {
    const fields = Object.keys(value).sort(compareKeys).map(key =>
      canonicalJson(key) + ":" + canonicalJson(value[key]));
    return "{" + fields.join(",") + "}";
  }
  throw new Error("Canonical registration JSON requires safe integers.");
}

function hasCanonicalSerialization(raw, parsed = JSON.parse(raw)) {
  try {
    return canonicalJson(parsed) === raw;
  } catch {
    return false;
  }
}

function sameJson(left, right) {
  try {
    return canonicalJson(left) === canonicalJson(right);
  } catch {
    return false;
  }
}

export async function sha256Hex(text) {
  if (!globalThis.crypto?.subtle) throw new Error("Browser hashing requires HTTPS or localhost.");
  const bytes = new TextEncoder().encode(text);
  const digest = new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, byte => byte.toString(16).padStart(2, "0")).join("");
}

function decodeBase58(value, size) {
  if (typeof value !== "string" || value.length < size || value.length > Math.ceil(size * 1.37) ||
      !BASE58_RE.test(value)) return null;
  let number = 0n;
  for (const char of value) number = number * 58n + BigInt(BASE58.indexOf(char));
  const leading = value.match(/^1*/)[0].length;
  const bytes = number === 0n ? 0 : Math.ceil(number.toString(16).length / 2);
  return leading + bytes === size ? number : null;
}

export const validSignature = value => {
  const number = decodeBase58(value, 64);
  return number !== null && number !== 0n;
};
export const validAccount = value => decodeBase58(value, 32) !== null;

export function mapWalletError(error, registerLabel = "Register") {
  try {
    if (error?.code === 4001) return "Wallet approval cancelled.";
  } catch {
    // The wallet's code getter can throw even when its message is readable.
  }
  let detail = "";
  try {
    const message = typeof error === "string" ? error : error?.message;
    if (typeof message === "string") detail = message;
  } catch {
    // Use the generic approval message when the wallet's message is unreadable.
  }
  const rejection = /\buser (?:has )?(?:reject(?:ed|ion)|declined|denied|cancell?ed)\b|\b(?:rejected|declined|denied|cancell?ed) by (?:the )?user\b/i;
  if (rejection.test(detail)) return "Wallet approval cancelled.";
  if (/\binsufficient(?:\b|funds|lamports|balance)|\b(?:balance\s+too\s+low|not\s+enough\s+(?:lamports|sol))\b/i.test(detail)) {
    return `The wallet could not pay the network fee. Add a little SOL to this account and press ${registerLabel} again.`;
  }
  if (/simulation\s+(?:failed|failure)|block[\s-]*hash|\bexpired\b|block[\s-]*height\s*exceeded/i.test(detail)) {
    return "The wallet could not submit the transaction — the blockhash probably expired. " +
      `Press ${registerLabel} again and approve within a minute.`;
  }
  const fallback = "Wallet did not return a usable signature. Check its recent activity before retrying. " +
    `Press ${registerLabel} again to prepare a fresh transaction.`;
  const excerpt = detail.replace(/[\p{Cc}\p{Cf}<>]/gu, " ").replace(/\s+/g, " ").trim();
  const bounded = excerpt.length > 120 ? `${excerpt.slice(0, 119).replace(/[\uD800-\uDBFF]$/u, "").trimEnd()}…` : excerpt;
  return bounded ? `${fallback} ${bounded}` : fallback;
}

export function signatureToBase58(signature) {
  if (!(signature instanceof Uint8Array) || signature.length !== 64 || !signature.some(Boolean)) {
    throw new Error("Invalid Wallet Standard signature.");
  }
  return encodeBase58(signature);
}

function encodeBase58(bytes) {
  let value = 0n;
  for (const byte of bytes) value = value * 256n + BigInt(byte);
  let result = "";
  while (value > 0n) {
    result = BASE58[Number(value % 58n)] + result;
    value /= 58n;
  }
  const first = bytes.findIndex(Boolean);
  return "1".repeat(first === -1 ? bytes.length : first) + result;
}

export function checkUnsignedTransaction(prepared, payer) {
  let wire;
  try {
    if (typeof prepared.transaction_base64 !== "string") throw new Error();
    wire = Uint8Array.from(atob(prepared.transaction_base64), char => char.charCodeAt(0));
  } catch {
    throw new Error("Unsigned transaction is missing or is not valid base64.");
  }
  let offset = 0;
  function take(length) {
    if (offset + length > wire.length) throw new Error("Unsigned transaction is truncated.");
    const bytes = wire.subarray(offset, offset + length);
    offset += length;
    return bytes;
  }
  function compactU16() {
    let value = 0;
    for (let i = 0; i < 3; i++) {
      const byte = take(1)[0];
      if ((i === 2 && byte > 3) || (i > 0 && byte === 0)) throw new Error("Invalid compact-u16 transaction length.");
      value |= (byte & 127) << (7 * i);
      if (byte < 128) return value;
    }
  }
  function instruction() {
    return { program: take(1)[0], accounts: take(compactU16()), data: take(compactU16()) };
  }

  if (compactU16() !== 1 || take(64).some(Boolean)) {
    throw new Error("Transaction must have exactly one empty signature slot.");
  }
  const [signers, readonlySigners, readonlyUnsigned] = take(3);
  if (signers & 128) throw new Error("Transaction must use the legacy Solana message format.");
  if (signers !== 1 || readonlySigners !== 0) throw new Error("Fee payer must be the sole writable signer.");

  const keyCount = compactU16();
  if (keyCount !== 4) throw new Error("Transaction must contain exactly four account keys.");
  const keys = Array.from({ length: keyCount }, () => encodeBase58(take(32)));
  if (keys[0] !== payer) throw new Error("Transaction fee payer differs from the connected account.");
  if (keys[1] !== REGISTRY || readonlyUnsigned !== 2) {
    throw new Error("Transaction must make REGISTRY writable without a signature and both programs read-only.");
  }
  if (new Set(keys).size !== keyCount || !keys.includes(MEMO_V2) || !keys.includes(SYSTEM_PROGRAM)) {
    throw new Error("Transaction contains unexpected account keys.");
  }
  take(32); // Recent blockhash.
  if (compactU16() !== 2) throw new Error("Transaction must contain exactly two instructions.");
  const memo = instruction();
  const transfer = instruction();
  if (offset !== wire.length) throw new Error("Unsigned transaction has trailing bytes.");

  if (keys[memo.program] !== MEMO_V2 || memo.accounts.length !== 0) {
    throw new Error("First instruction must use Memo v2 with no accounts.");
  }
  const expectedMemo = new TextEncoder().encode(prepared.memo);
  if (memo.data.length !== expectedMemo.length || memo.data.some((byte, i) => byte !== expectedMemo[i])) {
    throw new Error("Transaction memo differs from the checked payload memo.");
  }
  if (keys[transfer.program] !== SYSTEM_PROGRAM || transfer.accounts.length !== 2 ||
      transfer.accounts[0] !== 0 || transfer.accounts[1] !== 1) {
    throw new Error("Second instruction must transfer from the fee payer to REGISTRY using the System Program.");
  }
  if (transfer.data.length !== 12 || transfer.data[0] !== 2 || transfer.data.subarray(1).some(Boolean)) {
    throw new Error("System Program instruction must be a 0-lamport transfer.");
  }
  return wire;
}

const ENTRY_HASHES = ["prev_hash", "spec_sha256", "cohort_fingerprint", "semantics_hash", "entry_hash"];
const PAYLOAD_FIELDS = ["kind", "version", "batch", "specs", "semantics", "git_commit", "report_at",
  "t_end", "n_trials", "journal_head"];
const MANIFEST_DIGESTS = ["semantics_sha256", "reference_sha256", "version_sha256", "spec_schema_sha256",
  "canonicalizer_sha256"];

function validPayload(value) {
  return keysMatch(value, PAYLOAD_FIELDS) && value.kind === "placebo/registration" && value.version === 1 &&
    typeof value.batch === "string" && value.batch.length > 0 && value.batch.trim() === value.batch &&
    Array.isArray(value.specs) && value.specs.length >= 1 && value.specs.length <= 16 &&
    value.specs.every((hash, index, hashes) => typeof hash === "string" && HEX.test(hash) &&
      (index === 0 || hashes[index - 1] < hash)) &&
    isObject(value.semantics) && typeof value.semantics.semantics_version === "string" &&
    MANIFEST_DIGESTS.every(key => typeof value.semantics[key] === "string" && HEX.test(value.semantics[key])) &&
    typeof value.git_commit === "string" && /^[0-9a-f]{40}$/.test(value.git_commit) &&
    Number.isSafeInteger(value.report_at) && Number.isSafeInteger(value.t_end) &&
    Math.floor(value.report_at / 300) * 300 === value.t_end &&
    Number.isSafeInteger(value.n_trials) && value.n_trials >= value.specs.length &&
    (value.journal_head === null ? value.n_trials === value.specs.length :
      typeof value.journal_head === "string" && HEX.test(value.journal_head));
}

function validJournal(journal) {
  return keysMatch(journal, ["entries", "specs"]) && Array.isArray(journal.entries) &&
    journal.entries.length <= 512 && journal.entries.every(entry =>
      keysMatch(entry, ["seq", "status", ...ENTRY_HASHES]) && Number.isSafeInteger(entry.seq) && entry.seq >= 0 &&
      ["ok", "failed", "no_trades"].includes(entry.status) &&
      ENTRY_HASHES.every(key => typeof entry[key] === "string" && HEX.test(entry[key]))) &&
    isObject(journal.specs) && Object.keys(journal.specs).length <= 512 &&
    Object.entries(journal.specs).every(([hash, spec]) => HEX.test(hash) && isObject(spec));
}

function matchingPreimageKeys(payload, preimages) {
  return isObject(preimages) && Object.keys(preimages).length === payload.specs.length &&
    payload.specs.every(hash => Object.hasOwn(preimages, hash) && typeof preimages[hash] === "string");
}

export function validBundle(bundle) {
  if (!keysMatch(bundle, ["kind", "version", "payload", "spec_preimages", "journal", "signature"]) ||
      bundle.kind !== KIND || bundle.version !== 1 || typeof bundle.payload !== "string" ||
      !(bundle.signature === null || validSignature(bundle.signature)) || !validJournal(bundle.journal)) return false;
  try {
    const payload = JSON.parse(bundle.payload);
    return validPayload(payload) && matchingPreimageKeys(payload, bundle.spec_preimages) &&
      Object.values(bundle.spec_preimages).every(raw => isObject(JSON.parse(raw)));
  } catch {
    return false;
  }
}

export function createBundle(prepared, journal) {
  return { kind: KIND, version: 1, payload: prepared.canonical_payload,
    spec_preimages: prepared.spec_preimages, journal, signature: null };
}

export function revealBundle(bundle) {
  if (!validBundle(bundle)) throw new Error("Invalid registration bundle.");
  return { payload: JSON.parse(bundle.payload), specs: Object.values(bundle.spec_preimages).map(raw => JSON.parse(raw)),
    journal: bundle.journal };
}

async function specHashesMatch(payload, preimages) {
  if (!matchingPreimageKeys(payload, preimages)) return false;
  const matches = await Promise.all(payload.specs.map(async hash => await sha256Hex(preimages[hash]) === hash));
  return matches.every(Boolean);
}

export async function checkPrepared(prepared, expected) {
  if (typeof prepared.canonical_payload !== "string") throw new Error("Missing canonical payload.");
  const digest = await sha256Hex(prepared.canonical_payload);
  if (digest !== prepared.payload_sha256) throw new Error("Canonical payload hash does not match the server.");
  if (prepared.memo !== `placebo/v1 ${digest}`) throw new Error("Memo does not match the payload hash.");
  if (prepared.registry !== REGISTRY) throw new Error("Registry address does not match Placebo.");
  const bundle = createBundle(prepared, expected.journal);
  let payload;
  try {
    payload = JSON.parse(bundle.payload);
  } catch {
    throw new Error("Canonical payload is invalid JSON.");
  }
  if (!validPayload(payload)) throw new Error("Canonical payload has invalid fields.");
  if (!hasCanonicalSerialization(bundle.payload, payload)) {
    throw new Error("Payload bytes differ from the v1 canonical serialization.");
  }
  if (payload.batch !== expected.label) throw new Error("Payload label differs from your selection.");
  if (payload.report_at !== expected.report_at) throw new Error("Payload report time differs from your selection.");
  if (payload.specs.join(",") !== expected.specs.slice().sort().join(",")) {
    throw new Error("Payload strategy hashes differ from your selection.");
  }
  if (!await specHashesMatch(payload, bundle.spec_preimages)) {
    throw new Error("Canonical strategy preimages do not match the payload.");
  }
  if (!validBundle(bundle)) throw new Error("Server returned an invalid registration bundle.");
  if (!Object.values(bundle.spec_preimages).every(raw => hasCanonicalSerialization(raw))) {
    throw new Error("Strategy preimage bytes differ from the v1 canonical serialization.");
  }
  if (!sameJson(prepared.journal, expected.journal)) throw new Error("Journal differs from your submission.");
  if (payload.journal_head !== bundle.journal.entries.at(-1)?.entry_hash ||
      payload.n_trials !== new Set(bundle.journal.entries.map(entry => entry.spec_sha256)).size) {
    throw new Error("Payload journal commitment differs from your submission.");
  }
  if (!Number.isSafeInteger(prepared.last_valid_block_height) || prepared.last_valid_block_height < 0) {
    throw new Error("Blockhash expiry height is invalid.");
  }
  return bundle;
}

function hashStep(id, label, match) {
  return { id, label, status: match === null ? "unknown" : match ? "pass" : "fail",
    detail: match === null ? "Browser hashing is unavailable." :
      match ? "Canonical hashes agree." : "Browser hash differs from the server" };
}

async function verifiedPayload(raw, expected) {
  if (typeof raw !== "string" || await sha256Hex(raw) !== expected) return null;
  let payload;
  try {
    payload = JSON.parse(raw);
  } catch {
    return null;
  }
  // Published batches can contain more specs than a wallet reveal.
  return isObject(payload) && typeof payload.batch === "string" && Array.isArray(payload.specs) &&
    payload.specs.length > 0 && payload.specs.every(hash => typeof hash === "string" && HEX.test(hash)) &&
    Number.isSafeInteger(payload.t_end) ? payload : null;
}

export async function checkDetailBytes(detail, expected, bundle = null) {
  const sources = [];
  if (detail.payload != null) sources.push([detail.payload, detail.spec_preimages]);
  if (bundle) sources.push([bundle.payload, bundle.spec_preimages]);
  if (!sources.length) return { payload: null, steps: [] };

  let payload = null;
  let payloadMatch = null;
  let specsMatch = null;
  try {
    const checked = await Promise.all(sources.map(([raw]) => verifiedPayload(raw, expected)));
    const verified = checked.find(Boolean);
    payloadMatch = detail.payload_sha256 === expected && checked.every(Boolean);
    if (payloadMatch) payload = verified;
    specsMatch = Boolean(verified) && (await Promise.all(
      sources.map(([, preimages]) => specHashesMatch(verified, preimages)),
    )).every(Boolean);
  } catch {
    // The registry can still show the server's steps without browser hashing.
  }
  return {
    payload,
    steps: [
      hashStep("browser_payload_hash", "Payload hash computed in your browser", payloadMatch),
      hashStep("browser_spec_hashes", "Spec hashes computed in your browser", specsMatch),
    ],
  };
}

function decodeBundles(raw) {
  const bundles = JSON.parse(raw ?? "[]");
  if (!Array.isArray(bundles)) throw new Error("Expected an array of registration bundles.");
  return bundles;
}

export function readBundles(storage) {
  try {
    return decodeBundles((storage ?? globalThis.localStorage).getItem(BUNDLE_KEY)).filter(validBundle);
  } catch {
    return [];
  }
}

async function updateBundles(storage, update) {
  const mutate = () => {
    let target, raw;
    try {
      target = storage ?? globalThis.localStorage;
      raw = target.getItem(BUNDLE_KEY);
    } catch {
      throw new Error("Registration bundles could not be saved in this browser.");
    }
    let existing;
    try {
      existing = decodeBundles(raw);
      if (!existing.every(validBundle)) throw new Error("Invalid stored entry.");
    } catch {
      throw new Error("Stored registration bundles need recovery before they can be changed.");
    }
    const next = update(existing);
    try {
      target.setItem(BUNDLE_KEY, JSON.stringify(next));
    } catch {
      throw new Error("Registration bundles could not be saved in this browser.");
    }
  };
  if (globalThis.navigator?.locks) return navigator.locks.request("placebo.registrations", mutate);
  return mutate();
}

export async function saveBundle(bundle, storage) {
  if (!validBundle(bundle)) throw new Error("Invalid registration bundle.");
  await updateBundles(storage, existing => {
    const previous = existing.find(row => row.payload === bundle.payload);
    if (!previous && existing.length >= BUNDLE_LIMIT) throw new Error(BUNDLE_FULL);
    const saved = bundle.signature === null && previous?.signature ? { ...bundle, signature: previous.signature } : bundle;
    return [saved, ...existing.filter(row => row.payload !== bundle.payload)];
  });
}

export async function removeBundle(downloaded, storage) {
  await updateBundles(storage, existing => {
    const current = existing.find(row => row.payload === downloaded.payload);
    if (!current || JSON.stringify(current) !== JSON.stringify(downloaded)) {
      throw new Error("The saved bundle changed. Download the current copy before removing it.");
    }
    return existing.filter(row => row.payload !== downloaded.payload);
  });
}

export function downloadBundle(bundle) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(bundle)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "placebo-registration.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
