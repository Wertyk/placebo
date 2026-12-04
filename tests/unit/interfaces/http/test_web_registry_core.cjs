const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const test = require("node:test");

const core = import(pathToFileURL(path.resolve(__dirname, "../../../../web/registry-core.js")));

const fixture = JSON.parse(readFileSync(process.env.PLACEBO_REGISTRATION_FIXTURE, "utf8"));
const prepared = () => structuredClone(fixture.prepared);
const expectation = data => ({ label: fixture.label, report_at: fixture.report_at,
  payer: fixture.payer, specs: Object.keys(data.spec_preimages), journal: structuredClone(data.journal) });

function moduleAt(relativePath) {
  return import(pathToFileURL(path.resolve(__dirname, "../../../../web", relativePath)));
}

function setGlobal(t, name, value) {
  const original = Object.getOwnPropertyDescriptor(globalThis, name);
  Object.defineProperty(globalThis, name, { configurable: true, writable: true, value });
  t.after(() => {
    if (original) Object.defineProperty(globalThis, name, original);
    else delete globalThis[name];
  });
}

const cancelledApproval = "Wallet approval cancelled.";
const expiredApproval = "The wallet could not submit the transaction — the blockhash probably expired. " +
  "Press Register again and approve within a minute.";
const feeApproval = "The wallet could not pay the network fee. Add a little SOL to this account and press Register again.";
const unknownApproval = "Wallet did not return a usable signature. Check its recent activity before retrying. " +
  "Press Register again to prepare a fresh transaction.";

test("wallet approval errors distinguish rejection, expiry and fees", async () => {
  const { mapWalletError } = await core;
  assert.equal(mapWalletError({ code: 4001, message: "Transaction simulation failed" }), cancelledApproval);
  assert.equal(mapWalletError(new Error("User rejected the request")), cancelledApproval);
  assert.equal(mapWalletError("Signature declined by the user"), cancelledApproval);
  for (const message of ["Transaction simulation failed", "Blockhash not found", "Transaction expired",
    "Block height exceeded", "TransactionExpiredBlockheightExceededError"]) {
    assert.equal(mapWalletError(new Error(message)), expiredApproval, message);
  }
  for (const message of ["Insufficient funds", "Transaction simulation failed: insufficient lamports",
    "Insufficient balance", "InsufficientFundsForFee", "Transaction simulation failed: insufficient",
    "Transaction simulation failed: balance too low to pay the transaction fee",
    "Transaction simulation failed: not enough lamports", "Transaction simulation failed: not enough SOL"]) {
    assert.equal(mapWalletError({ message }), feeApproval, message);
  }
  assert.equal(mapWalletError({ message: "Blockhash not found" }, "Sign and send on mainnet"),
    expiredApproval.replace("Press Register", "Press Sign and send on mainnet"));
});

test("wallet approval handles throwing code and message getters independently", async () => {
  const { mapWalletError } = await core;
  let messageReads = 0;
  const unreadableMessage = {
    get message() {
      messageReads += 1;
      throw new Error("unreadable message");
    },
  };
  assert.equal(mapWalletError(Object.create(unreadableMessage, { code: { value: 4001 } })), cancelledApproval);
  assert.equal(messageReads, 0);
  assert.equal(mapWalletError(unreadableMessage), unknownApproval);
  assert.equal(mapWalletError({
    get code() { throw new Error("unreadable code"); },
    message: "Blockhash not found",
  }), expiredApproval);
});

test("unknown wallet approval errors use a bounded plain-text excerpt when available", async () => {
  const { mapWalletError } = await core;
  for (const error of [undefined, null, {}, { message: 42 }, { message: {} }, { message: "\n " }]) {
    assert.equal(mapWalletError(error), unknownApproval);
  }
  assert.equal(mapWalletError(new Error("Unexpected\nwallet\u0000 reply <offline>\u202e")),
    `${unknownApproval} Unexpected wallet reply offline`);
  assert.equal(mapWalletError(new Error("x".repeat(200) + " blockhash")), expiredApproval);
  assert.equal(mapWalletError(new Error("x".repeat(200))), `${unknownApproval} ${"x".repeat(119)}…`);
});

test("lab and spike error paragraphs have styles to wrap unbroken wallet text", () => {
  const webText = file => readFileSync(path.resolve(__dirname, "../../../../web", file), "utf8");
  for (const [page, paragraph, stylesheet, selector] of [
    ["lab.html", /<p class="error"[^>]*x-text="registrationError"/, "app.css", ".error"],
    ["spike/index.html", /<p id="status"/, "spike/app.css", "#status"],
  ]) {
    assert.match(webText(page), paragraph);
    const wraps = webText(stylesheet).split("}").some(rule => {
      const [selectors, declarations] = rule.split("{");
      return selectors.split(",").some(value => value.trim() === selector) &&
        /overflow-wrap:\s*anywhere\b/.test(declarations);
    });
    assert.ok(wraps, `${page} ${selector} should wrap long tokens`);
  }
});

async function rehash(data, raw) {
  const digest = await (await core).sha256Hex(raw);
  return { ...data, canonical_payload: raw, payload_sha256: digest, memo: `placebo/v1 ${digest}` };
}

test("SHA-256 uses UTF-8 bytes and lowercase hex", async () => {
  const { sha256Hex } = await core;
  assert.equal(await sha256Hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  assert.equal(await sha256Hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  assert.equal(await sha256Hex("é"), "4a99557e4033c3539de2eb65472017cad5f9557f7a0625a09f1c3f6e2ba69c4c");
});

test("bundle shape is checked without conflating shape and cryptographic verification", async () => {
  const { createBundle, validBundle, revealBundle } = await core;
  const data = prepared();
  const bundle = createBundle(data, data.journal);
  assert.equal(validBundle(bundle), true);
  assert.equal(revealBundle(bundle).payload.batch, fixture.label);
  assert.deepEqual(revealBundle(bundle).specs, Object.values(data.spec_preimages).map(JSON.parse));
  assert.equal(validBundle({ ...bundle, kind: "other" }), false);
  assert.equal(validBundle({ ...bundle, signature: "not-base58" }), false);
  assert.equal(validBundle({ ...bundle, payload: "[]" }), false);
  assert.equal(validBundle({ ...bundle, journal: [] }), false);
  assert.equal(validBundle({ ...bundle, spec_preimages: {} }), false);
  assert.equal(validBundle({ ...bundle, extra: true }), false);
  assert.equal(validBundle({ ...bundle, journal: { ...bundle.journal, entries: [null] } }), false);
  assert.equal(validBundle({ ...bundle, spec_preimages: { [Object.keys(bundle.spec_preimages)[0]]: "{}" } }), true);
});

test("prepared commitments block mismatches before signing", async () => {
  const { checkPrepared } = await core;
  const data = await prepared();
  const specs = Object.keys(data.spec_preimages);
  const expected = expectation(data);
  assert.equal((await checkPrepared(data, expected)).payload, data.canonical_payload);
  await assert.rejects(checkPrepared({ ...data, payload_sha256: "f".repeat(64) }, expected), /payload SHA|payload hash/i);
  await assert.rejects(checkPrepared({ ...data, memo: "wrong" }, expected), /memo/i);
  await assert.rejects(checkPrepared({ ...data, registry: "wrong" }, expected), /registry/i);
  await assert.rejects(checkPrepared({ ...data, spec_preimages: { [specs[0]]: "{}" } }, expected), /preimages/i);
  await assert.rejects(checkPrepared(data, { ...expected, label: "other" }), /label/i);
  await assert.rejects(checkPrepared(data, { ...expected, report_at: 3300 }), /report time/i);
  await assert.rejects(checkPrepared(data, { ...expected, specs: ["f".repeat(64)] }), /strategy hashes/i);
});

test("noncanonical payload and spec bytes block signing even when rehashed", async () => {
  const { checkPrepared, sha256Hex } = await core;
  const data = prepared();
  const raw = data.canonical_payload;
  const parsed = JSON.parse(raw);
  const reordered = JSON.stringify({ version: parsed.version, ...parsed });
  const expected = expectation(data);
  for (const invalid of [raw + "\n", reordered, raw.replace(',"git_commit"', ', "git_commit"'),
    raw.replace("\\u00e9", "é"), raw.replace("\\u00e9", "\\u00E9")]) {
    assert.notEqual(invalid, raw);
    await assert.rejects(checkPrepared(await rehash(data, invalid), expected), /canonical serialization/i);
  }
  const [specHash, rawSpec] = Object.entries(data.spec_preimages)[0];
  for (const invalid of [rawSpec + "\n", rawSpec.replace('":', '": '),
    JSON.stringify(Object.fromEntries(Object.entries(JSON.parse(rawSpec)).reverse()))]) {
    const changedHash = await sha256Hex(invalid);
    const changed = await rehash(data, raw.replace(specHash, changedHash));
    changed.spec_preimages = { [changedHash]: invalid };
    await assert.rejects(checkPrepared(changed, { ...expected, specs: [changedHash] }), /canonical serialization/i);
  }
});

test("prepared bundles keep the submitted journal and require a deep-equal echo", async () => {
  const { checkPrepared } = await core;
  const data = prepared();
  const expected = expectation(data);
  const [digest, spec] = Object.entries(data.journal.specs)[0];
  const reordered = Object.fromEntries(Object.entries(spec).reverse());
  data.journal.specs[digest] = reordered;
  const bundle = await checkPrepared(data, expected);
  assert.deepEqual(bundle.journal, expected.journal);
  assert.deepEqual(Object.keys(bundle.journal.specs[digest]), Object.keys(spec));
  assert.notStrictEqual(bundle.journal, data.journal);
  data.journal.specs[digest].name = "tampered";
  await assert.rejects(checkPrepared(data, expected), /journal.*differs/i);
  data.journal.specs = {};
  await assert.rejects(checkPrepared(data, expected), /journal.*differs/i);
  data.journal = structuredClone(expected.journal);
  data.journal.entries[0].entry_hash = "f".repeat(64);
  await assert.rejects(checkPrepared(data, expected), /journal.*differs/i);
});

test("only the exact unsigned registration transaction is allowed", async () => {
  const { checkUnsignedTransaction } = await core;
  const data = prepared();
  const wire = Buffer.from(data.transaction_base64, "base64");
  assert.deepEqual(Buffer.from(checkUnsignedTransaction(data, fixture.payer)), wire);
  const checkTampered = (altered, message) => assert.throws(() =>
    checkUnsignedTransaction({ ...data, transaction_base64: altered.toString("base64") }, fixture.payer), message);

  const changedMemo = Buffer.from(wire);
  changedMemo[changedMemo.indexOf(data.memo) + data.memo.length - 1] ^= 1;
  checkTampered(changedMemo, /memo.*differs/i);
  const lamports = Buffer.from(wire);
  lamports[lamports.length - 8] = 1;
  checkTampered(lamports, /0-lamport/i);
  assert.throws(() => checkUnsignedTransaction(data, "1".repeat(32)), /fee payer/i);

  // The fixture uses one signature and four account keys, each 32 bytes.
  const keyCount = 1 + 64 + 3;
  const blockhash = keyCount + 1 + 4 * 32;
  const instructionCount = blockhash + 32;
  const extraInstruction = Buffer.concat([wire, Buffer.from([0, 0, 0])]);
  extraInstruction[instructionCount] = 3;
  checkTampered(extraInstruction, /exactly two instructions/i);
  const extraAccount = Buffer.concat([wire.subarray(0, blockhash), Buffer.alloc(32, 1), wire.subarray(blockhash)]);
  extraAccount[keyCount] = 5;
  checkTampered(extraAccount, /account keys/i);
  const signature = Buffer.from(wire);
  signature[1] = 1;
  checkTampered(signature, /empty signature/i);
  const versioned = Buffer.from(wire);
  versioned[65] = 0x80;
  checkTampered(versioned, /legacy/i);
  checkTampered(Buffer.concat([Buffer.from([0x81, 0]), wire.subarray(1)]), /compact-u16/i);
  checkTampered(wire.subarray(0, -1), /truncated/i);
  checkTampered(Buffer.concat([wire, Buffer.of(0)]), /trailing bytes/i);
});

test("browser hashes both sources and hides unverified payload fields", async () => {
  const { checkDetailBytes, createBundle } = await core;
  const data = prepared();
  const bundle = createBundle(data, data.journal);
  const expected = data.payload_sha256;
  const detail = { payload: data.canonical_payload, payload_sha256: expected, spec_preimages: data.spec_preimages };
  const good = await checkDetailBytes(detail, expected, bundle);
  assert.equal(good.payload.batch, fixture.label);
  assert.deepEqual(good.steps.map(step => step.status), ["pass", "pass"]);

  const tampered = { [Object.keys(data.spec_preimages)[0]]: "{}" };
  for (const check of [
    checkDetailBytes({ ...detail, spec_preimages: tampered }, expected, bundle),
    checkDetailBytes(detail, expected, { ...bundle, spec_preimages: tampered }),
  ]) {
    assert.deepEqual((await check).steps.map(step => step.status), ["pass", "fail"]);
  }
  for (const check of [
    checkDetailBytes({ ...detail, payload: detail.payload + "\n" }, expected, bundle),
    checkDetailBytes(detail, expected, { ...bundle, payload: bundle.payload + "\n" }),
  ]) {
    const result = await check;
    assert.equal(result.steps[0].status, "fail");
    assert.equal(result.payload, null);
  }
});

test("signature encoding preserves leading zeroes and rejects unavailable or invalid bytes", async () => {
  const { signatureToBase58, validSignature, validAccount } = await core;
  const signature = new Uint8Array(64);
  signature[63] = 1;
  assert.equal(signatureToBase58(signature), "1".repeat(63) + "2");
  assert.equal(validSignature(signatureToBase58(signature)), true);
  assert.equal(validSignature(signatureToBase58(signature) + "\n"), false);
  assert.equal(validSignature("1".repeat(64)), false);
  assert.equal(validSignature("2".repeat(64)), false);
  assert.equal(validSignature("0".repeat(88)), false);
  assert.equal(validAccount("1".repeat(32)), true);
  assert.throws(() => signatureToBase58(new Uint8Array(64)));
  assert.throws(() => signatureToBase58(new Uint8Array(63)));
  assert.throws(() => signatureToBase58(null));
});

test("bundle storage refuses to evict, updates signatures, and removes only the downloaded copy", async t => {
  setGlobal(t, "navigator", {});
  const { BUNDLE_KEY, BUNDLE_LIMIT, createBundle, readBundles, removeBundle, saveBundle } = await core;
  let value = null;
  const storage = {
    getItem(key) { assert.equal(key, BUNDLE_KEY); return value; },
    setItem(key, text) { assert.equal(key, BUNDLE_KEY); value = text; },
  };
  assert.deepEqual(readBundles(storage), []);
  const data = prepared();
  const makeBundle = i => createBundle(
    { ...data, canonical_payload: data.canonical_payload.replace(/"batch":"[^"]+"/, `"batch":"batch-${i}"`) },
    data.journal,
  );
  for (let i = 0; i < BUNDLE_LIMIT; i++) await saveBundle(makeBundle(i), storage);
  const full = value;
  await assert.rejects(saveBundle(makeBundle(BUNDLE_LIMIT), storage), /download and remove/i);
  assert.equal(value, full);
  const first = makeBundle(0);
  assert.equal(readBundles(storage).at(-1).payload, first.payload);
  assert.equal(readBundles(storage).at(-1).signature, null);
  const signed = { ...first, signature: "1".repeat(63) + "2" };
  await saveBundle(signed, storage);
  await saveBundle(first, storage);
  assert.equal(readBundles(storage)[0].signature, signed.signature);
  await assert.rejects(removeBundle(first, storage), /changed/i);
  await removeBundle(signed, storage);
  await saveBundle(makeBundle(BUNDLE_LIMIT), storage);
  assert.equal(readBundles(storage).length, BUNDLE_LIMIT);
  value = JSON.stringify([null, signed, { ...first, version: 2 }]);
  assert.deepEqual(readBundles(storage), [signed]);
  const blocked = { get getItem() { throw new Error("storage blocked"); } };
  assert.deepEqual(readBundles(blocked), []);
  await assert.rejects(saveBundle(signed, blocked), /could not be saved/i);
});

test("bundle mutations preserve all stored bytes when a sibling needs recovery", async t => {
  setGlobal(t, "navigator", {});
  const { createBundle, removeBundle, saveBundle } = await core;
  const data = prepared();
  const valid = createBundle(data, data.journal);
  const next = { ...valid, payload: valid.payload.replace(/"batch":"[^"]+"/, '"batch":"next"') };
  const sibling = { ...next, signature: "invalid" };
  for (const original of [JSON.stringify([valid, sibling], null, 2), "invalid JSON"]) {
    let value = original;
    const storage = { getItem: () => value, setItem: (_key, text) => { value = text; } };
    await assert.rejects(saveBundle(next, storage), /recovery/i);
    assert.equal(value, original);
    await assert.rejects(removeBundle(valid, storage), /recovery/i);
    assert.equal(value, original);
  }
});

test("a locally saved digest is only Yours when its signature matches", async () => {
  const { registryPage } = await moduleAt("registry.js");
  const { createBundle } = await core;
  const data = prepared();
  const hash = data.payload_sha256;
  const page = registryPage();
  const signature = "1".repeat(63) + "2";
  page.index = { records: [{ signature, memo_hash: hash, payer: fixture.payer }] };
  for (const [saved, badge] of [[null, "Bundle saved locally"], ["1".repeat(63) + "3", "Bundle saved locally"],
    [signature, "Yours · saved bundle"]]) {
    page.stored = [{ hash, bundle: { ...createBundle(data, data.journal), signature: saved } }];
    assert.equal(page.recordRows[0].badge, badge);
  }
});

test("cross-tab saves and removals serialize with the same Web Lock", async t => {
  const { createBundle, readBundles, removeBundle, saveBundle } = await core;
  let value;
  const storage = { getItem() { return value; }, setItem(_key, text) { value = text; } };
  let queued = Promise.resolve();
  let active = false;
  const names = [];
  setGlobal(t, "navigator", { locks: {
    request(name, mutation) {
      names.push(name);
      const next = queued.then(async () => {
        active = true;
        try { return await mutation(); } finally { active = false; }
      });
      queued = next.catch(() => {});
      return next;
    },
  } });
  const setItem = storage.setItem;
  storage.setItem = (...args) => {
    assert.equal(active, true);
    setItem(...args);
  };
  const data = prepared();
  const first = createBundle(data, data.journal);
  const next = createBundle({ ...data, canonical_payload: data.canonical_payload.replace(/"batch":"[^"]+"/, '"batch":"next"') },
    data.journal);
  await Promise.all([saveBundle(first, storage), saveBundle(next, storage)]);
  assert.deepEqual(readBundles(storage), [next, first]);
  await removeBundle(first, storage);
  assert.deepEqual(readBundles(storage), [next]);
  assert.deepEqual(names, Array(3).fill("placebo.registrations"));
});


test("opening a saved registration is read-only and revealing takes an explicit action", async t => {
  const { registryPage } = await moduleAt("registry.js");
  const { createBundle, revealBundle } = await core;
  const data = prepared();
  const bundle = createBundle(data, data.journal);
  const hash = data.payload_sha256;
  const record = { memo_hash: hash, published: { batch: "batch-1", verification: "verified" } };
  const cutoff = JSON.parse(data.canonical_payload).t_end * 1000;
  let now = cutoff - 1000;
  t.mock.method(Date, "now", () => now);
  const required = ["onchain_memo", "payload_hash", "spec_preimages", "journal", "semantics",
    "canonicalizer", "before_t_end"];
  const steps = [...required.map(id => ({ id, status: "pass" })), { id: "forward", status: "unknown" }];
  const chainDetail = { payload: null, payload_sha256: hash, spec_preimages: {}, records: [record],
    steps, s15_verified: true };
  const calls = [];
  let serverDetail = chainDetail;
  setGlobal(t, "fetch", async (url, options) => {
    calls.push({ url, method: options.method ?? "GET", body: options.body });
    return { ok: true, json: () => url === "/api/registry" ? { records: [record] } : serverDetail };
  });
  setGlobal(t, "window", new EventTarget());
  setGlobal(t, "location", { search: `?hash=${hash}` });
  setGlobal(t, "localStorage", { getItem: () => JSON.stringify([bundle]) });
  setGlobal(t, "document", { getElementById: () => null });
  const page = Object.assign(registryPage(), { $nextTick: callback => callback() });
  await page.init();
  assert.equal(page.hasSavedSelection, true);
  assert.equal(page.detail.batch, fixture.label);
  assert.equal(page.recordRows[0].badge, "batch-1 · verified");
  await page.chooseRecord(hash);
  assert.deepEqual(calls.map(call => call.method), ["GET", "GET", "GET"]);
  assert.ok(calls.every(call => call.body === undefined));

  serverDetail = { ...chainDetail, payload: data.canonical_payload.replace(fixture.label, "tampered") + " ",
    spec_preimages: data.spec_preimages };
  await page.verifySelected();
  assert.deepEqual(calls.at(-1), { url: "/api/registry/verify", method: "POST",
    body: JSON.stringify(revealBundle(bundle)) });
  assert.equal(page.detail.batch, "unverified");
  assert.equal(page.detail.cutoff, "unverified");
  assert.match(page.detail.steps.find(step => step.id === "forward").detail, /^No forward result has been published/);

  serverDetail = { ...chainDetail, payload: data.canonical_payload, spec_preimages: data.spec_preimages };
  await page.importBundle({ target: { files: [new Blob([JSON.stringify(bundle)])] } });
  assert.equal(calls.at(-1).method, "POST");
  assert.equal(page.detail.batch, fixture.label);
  const forward = () => page.detail.steps.find(step => step.id === "forward");
  assert.match(forward().detail, /^No forward result has been published.*cutoff.* UTC/i);
  assert.equal(page.detail.pending, true);

  for (const id of required) {
    serverDetail = { ...serverDetail, records: id === "onchain_memo" ? [] : [record],
      steps: steps.map(step => step.id === id ? { ...step, status: "fail" } : step) };
    await page.verifySelected();
    assert.equal(page.detail.pending, false, id);
    assert.equal(forward().status, "unknown");
    assert.equal(page.detail.forwardStart, "");
    assert.match(forward().detail, /^No forward result has been published/);
  }
  serverDetail = { ...serverDetail, records: [record], steps };
  for (now of [cutoff, cutoff + 1000]) {
    await page.verifySelected();
    assert.equal(page.detail.pending, false);
    assert.equal(forward().status, "unknown");
    assert.match(forward().detail, /^No forward result has been published.*cutoff.* UTC/i);
  }
});

test("saved bundle removal requires download and a separate confirmation", async t => {
  const { registryPage } = await moduleAt("registry.js");
  const { createBundle, readBundles } = await core;
  const data = prepared();
  const bundle = createBundle(data, data.journal);
  let value = JSON.stringify([bundle]);
  let downloads = 0;
  setGlobal(t, "navigator", {});
  setGlobal(t, "localStorage", { getItem: () => value, setItem: (_key, text) => { value = text; } });
  setGlobal(t, "document", { createElement: () => ({ click: () => { downloads += 1; } }) });
  const page = registryPage();
  await page.loadBundles();
  page.startRemoval(data.payload_sha256);
  await page.confirmRemoval();
  assert.deepEqual(readBundles(), [bundle]);
  page.downloadSaved(data.payload_sha256);
  assert.equal(downloads, 1);
  assert.deepEqual(readBundles(), [bundle]);
  await page.confirmRemoval();
  assert.deepEqual(readBundles(), []);
});

test("lab checks before prompting, prepares again after expiry and refuses to prepare at capacity", async t => {
  const { strategyLab } = await moduleAt("app.js");
  const { getWallets } = await moduleAt("vendor/wallet-standard/app/index.js");
  const { BUNDLE_LIMIT, readBundles } = await core;
  const data = structuredClone(fixture.lab_prepared);
  const retry = structuredClone(fixture.lab_retry);
  Object.assign(data, { s15_ready: false, missing_spec_preimages: 1, journal_missing: true, journal_invalid: false });
  Object.assign(retry, { s15_ready: true, missing_spec_preimages: 0, journal_missing: false, journal_invalid: false });
  assert.notEqual(retry.transaction_base64, data.transaction_base64);
  const expectedTransactions = [data, retry].map(response => Buffer.from(response.transaction_base64, "base64"));
  let stored;
  let preparations = 0;
  let prompts = 0;
  let approve = false;
  let finalizedPayer = "1".repeat(32);
  const signature = new Uint8Array(64);
  signature[63] = 2;
  const expectedSignature = "1".repeat(63) + "3";
  setGlobal(t, "fetch", async url => {
    assert.equal(url, `/api/registry/${expectedSignature}/status`);
    return { ok: true, json: async () => ({ finalized: true, failed: false, registration: true,
      payload_sha256: retry.payload_sha256, payer: finalizedPayer,
      slot: 477308917, block_time: 1796373388, fee_lamports: 5000 }) };
  });
  let tick = false;
  let changeJournal = false;
  setGlobal(t, "navigator", {});
  setGlobal(t, "localStorage", { getItem: () => stored, setItem: (_key, text) => { stored = text; } });
  const chain = "solana:mainnet";
  const sign = "solana:signAndSendTransaction";
  const account = { address: fixture.payer, chains: [chain], features: [sign] };
  const unregister = getWallets().register({
    name: "Test wallet", chains: [chain], accounts: [account], features: {
      "standard:connect": { connect: async () => ({ accounts: [account] }) },
      [sign]: {
        supportedTransactionVersions: ["legacy"],
        async signAndSendTransaction({ transaction, options }) {
          prompts += 1;
          assert.equal(tick, true);
          assert.deepEqual(options, { preflightCommitment: "confirmed" });
          assert.deepEqual(Buffer.from(transaction), expectedTransactions[prompts === 1 ? 0 : 1]);
          assert.equal(readBundles()[0].signature, prompts === 4 ? expectedSignature : null);
          if (prompts === 1) throw new Error("Error: Transaction simulation failed");
          if (!approve) throw Object.assign(new Error("cancel"), { code: 4001 });
          return [{ signature }];
        },
      },
    },
  });
  t.after(unregister);
  let server = { ...data, transaction_base64: "AA==" };
  const lab = Object.assign(strategyLab(), {
    journal: data.journal,
    async prepareRegistration(body) {
      preparations += 1;
      assert.deepEqual(body.journal, data.journal);
      return server;
    },
    async $nextTick() {
      tick = true;
      assert.equal(this.registrationMemo, server.memo);
      assert.equal(this.registrationChecks.length, 6);
      if (changeJournal) this.journal = { entries: [], specs: {} };
    },
  });
  lab.configureRegistration({ enabled: true });
  await lab.connectRegistrationWallet();
  lab.registrationLabel = JSON.parse(data.canonical_payload).batch;
  lab.registrationReport = new Date(fixture.report_at * 1000).toISOString().slice(0, 16);
  lab.selectRegistrationSpec(Object.keys(data.spec_preimages)[0]);
  lab.confirmMainnet = true;
  await lab.registerStrategy();
  assert.match(lab.registrationError, /signature slot/i);
  assert.equal(prompts, 0);
  assert.equal(readBundles().length, 0);

  server = data;
  lab.confirmMainnet = true;
  await lab.registerStrategy();
  assert.equal(lab.registrationMemo, data.memo);
  assert.equal(prompts, 0);
  assert.match(lab.registrationS15Notice, /self-reported: 1 strategy preimage and the trial journal are not committed/);
  assert.match(lab.registrationS15Notice, /cannot pass S15 verification/);
  assert.equal(lab.openWalletDisabled, true);
  await lab.approveRegistration();
  assert.equal(prompts, 0);
  assert.equal(readBundles().length, 0);
  lab.confirmSelfReported = true;
  assert.equal(lab.openWalletDisabled, false);
  await lab.approveRegistration();
  assert.equal(lab.registrationError, expiredApproval);
  assert.equal(prompts, 1);

  server = retry;
  tick = false;
  lab.confirmMainnet = true;
  await lab.registerStrategy();
  assert.equal(lab.confirmSelfReported, false);
  assert.match(lab.registrationS15Notice, /committed at [a-f0-9]+.*can pass S15 verification/);
  assert.equal(lab.openWalletDisabled, false);
  await lab.approveRegistration();
  assert.equal(lab.registrationError, cancelledApproval);
  assert.equal(preparations, 3);
  assert.equal(prompts, 2);
  assert.equal(lab.registrationBundle.signature, null);
  const [saved] = readBundles();
  assert.deepEqual(saved.journal, data.journal);
  assert.equal(saved.signature, null);
  assert.equal(lab.registrationReceipt, null);

  approve = true;
  lab.confirmMainnet = true;
  await lab.registerStrategy();
  await lab.approveRegistration();
  assert.match(lab.registrationError, /fee payer.*different/i);
  assert.equal(lab.registrationReceipt, null);
  assert.equal(lab.finalizedRegistration, "");

  finalizedPayer = fixture.payer;
  lab.confirmMainnet = true;
  await lab.registerStrategy();
  await lab.approveRegistration();
  assert.equal(lab.registrationError, "");
  assert.equal(lab.registrationReceipt.memo, retry.memo);
  assert.equal(lab.registrationReceipt.slot, "477,308,917");
  assert.match(lab.registrationReceipt.time, / UTC$/);
  assert.equal(lab.registrationReceipt.fee, "0.000005 SOL");
  assert.equal(lab.finalizedRegistration, `/registry.html?hash=${retry.payload_sha256}`);
  assert.equal(readBundles()[0].signature, expectedSignature);

  lab.confirmMainnet = true;
  await lab.registerStrategy();
  changeJournal = true;
  await lab.approveRegistration();
  assert.match(lab.registrationError, /journal changed/i);
  assert.equal(prompts, 4);
  lab.journal = data.journal;

  stored = JSON.stringify(Array.from({ length: BUNDLE_LIMIT }, (_, i) => ({
    ...saved, payload: saved.payload.replace('"browser-test"', `"batch-${i}"`),
  })));
  lab.confirmMainnet = true;
  await lab.registerStrategy();
  assert.equal(preparations, 6);
  assert.equal(prompts, 4);
  assert.match(lab.registrationError, /Download and remove/);
});

for (const mode of ["wallet error", "wrong payer", "matching payer"]) {
test(`spike verifies the finalized receipt or reports the error (${mode})`, async t => {
  const { getWallets } = await moduleAt("vendor/wallet-standard/app/index.js");
  const elements = new Map();
  const element = id => {
    if (!elements.has(id)) elements.set(id, {
      listeners: {},
      addEventListener(type, handler) { this.listeners[type] = handler; },
      replaceChildren() {},
      add() {},
    });
    return elements.get(id);
  };
  setGlobal(t, "document", { getElementById: element });
  setGlobal(t, "Option", class Option {});
  const demo = readFileSync(path.resolve(__dirname, "../../../../web/spike/demo-payload.json"), "utf8");
  setGlobal(t, "fetch", async url => {
    if (url === "./demo-payload.json") return { ok: true, text: () => demo };
    if (url.endsWith("/status")) return { ok: true, json: () => ({
      finalized: true, registration: true, failed: false, block_time: 1796373388,
      payer: mode === "matching payer" ? fixture.payer : "1".repeat(32),
      payload_sha256: fixture.spike_prepared.payload_sha256,
    }) };
    assert.equal(url, "/api/registry/unsigned");
    return { ok: true, json: () => fixture.spike_prepared };
  });
  const logs = [];
  for (const level of ["info", "warn", "log", "error"]) {
    t.mock.method(console, level, (...args) => logs.push(args));
  }
  const chain = "solana:mainnet";
  const sign = "solana:signAndSendTransaction";
  const account = { address: fixture.payer, chains: [chain], features: [sign] };
  const sentinel = "AUDIT_SENTINEL";
  const unregister = getWallets().register({
    name: "Test wallet", chains: [chain], accounts: [account], features: {
      "standard:connect": { connect: async () => ({ accounts: [account] }) },
      [sign]: {
        supportedTransactionVersions: ["legacy"],
        async signAndSendTransaction() {
          if (mode === "wallet error") throw new Error(`Unexpected wallet reply <https://rpc.example/?api-key=${sentinel}>`);
          return [{ signature: new Uint8Array(64).fill(1) }];
        },
      },
    },
  });
  t.after(unregister);
  const spike = pathToFileURL(path.resolve(__dirname, "../../../../web/spike/app.js"));
  spike.searchParams.set("mode", mode);
  await import(spike);
  await element("connect").listeners.click();
  element("confirm").checked = true;
  element("sign").textContent = "Sign and send on mainnet";
  await element("sign").listeners.click();

  if (mode === "wrong payer") {
    assert.match(element("status").textContent, /different fee payer/i);
  } else if (mode === "matching payer") {
    assert.match(element("status").textContent, /^Finalized and parsed as the DEMO registration/);
  } else {
    assert.match(element("status").textContent, new RegExp(`Unexpected wallet reply https://rpc\\.example/\\?api-key=${sentinel}$`));
    assert.deepEqual(logs.at(-1), ["[Placebo spike] Wallet submission failed."]);
    assert.ok(logs.flat().every(value => !String(value).includes(sentinel)));
  }
});
}
