const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const web = path.resolve(__dirname, "../../../../web");
const journalStorageName = "placebo.journal.v1";
const unsaved = "Not saved in this browser — export the journal";
const conflict = "The journal changed in another tab. Export this tab’s journal or choose the saved version.";

function append(journal, name) {
  const entry = {
    seq: journal.entries.length,
    prev_hash: journal.entries.at(-1)?.entry_hash ?? "genesis",
    spec_sha256: name,
    status: "ok",
    cohort_fingerprint: "cohort",
    semantics_hash: "semantics",
    entry_hash: name,
  };
  return { entries: [...journal.entries, entry], specs: { ...journal.specs, [name]: {} } };
}

async function browser(storage, { locks, evaluate = append } = {}) {
  const submitted = [];
  const listeners = {};
  let exported;
  const context = vm.createContext({
    window: { addEventListener(name, listener) { listeners[name] = listener; } },
    navigator: { locks },
    localStorage: storage,
    AbortSignal,
    Event,
    Blob,
    URL: {
      createObjectURL(blob) { exported = blob.text().then(JSON.parse); return "blob:test"; },
      revokeObjectURL() {},
    },
    setTimeout() {},
    async fetch(url, options) {
      const responses = {
        "/api/demo/recorded": {},
        "/api/status": { cohorts: [], limits: { max_journal_entries: 512, max_journal_bytes: 262144 } },
        "/api/spec/examples": { examples: [] },
        "/api/spec/schema": { schema: {} },
      };
      if (url === "/api/run") {
        const { journal, spec } = JSON.parse(options.body);
        submitted.push(journal.entries.map(row => row.spec_sha256));
        return { ok: true, json: async () => ({ journal_out: await evaluate(journal, spec.name) }) };
      }
      if (url === "/api/journal/validate") return { ok: true, json: async () => ({ journal_out: options.body }) };
      return { ok: true, json: async () => responses[url] };
    },
  });
  const modules = new Map();
  function load(filename) {
    if (!modules.has(filename)) modules.set(filename, new vm.SourceTextModule(fs.readFileSync(filename, "utf8"),
      { context, identifier: filename }));
    return modules.get(filename);
  }
  const main = load(path.join(web, "app.js"));
  await main.link((specifier, from) => load(path.resolve(path.dirname(from.identifier), specifier)));
  await main.evaluate();
  context.document = { createElement: () => ({ click() {} }) };
  const lab = main.namespace.strategyLab();
  lab.display = () => {};
  lab.loadTrades = () => {};
  return {
    lab, submitted,
    notify() { listeners.storage({ key: journalStorageName }); },
    async run(name) {
      lab.specText = JSON.stringify({ name });
      await lab.run();
    },
    export() { lab.exportJournal(); return exported; },
  };
}

function memoryStorage(initial = null) {
  return {
    value: initial,
    getItem() { return this.value; },
    setItem(_key, value) { this.value = value; },
  };
}

test("failed writes preserve the trial count and export until storage recovers", async () => {
  const storage = memoryStorage();
  const write = storage.setItem;
  storage.setItem = () => { throw new Error("quota exceeded"); };
  const tab = await browser(storage);
  await tab.lab.init();
  await tab.run("A");
  assert.match(tab.lab.journalSummary, /N = 1$/);
  await tab.run("B");
  assert.deepEqual(tab.submitted, [[], ["A"]]);
  assert.match(tab.lab.journalSummary, /N = 2$/);
  assert.equal(tab.lab.journalStorageWarning, unsaved);
  assert.deepEqual((await tab.export()).entries.map(row => row.spec_sha256), ["A", "B"]);
  storage.setItem = write;
  await tab.run("C");
  assert.deepEqual(JSON.parse(storage.value).entries.map(row => row.spec_sha256), ["A", "B", "C"]);
  assert.equal(tab.lab.journalStorageWarning, "");
});

test("a conflict preserves an unsaved branch when another tab saved a different trial", async () => {
  const storage = memoryStorage(JSON.stringify(append({ entries: [], specs: {} }, "A")));
  const first = await browser(storage);
  const second = await browser(storage);
  await Promise.all([first.lab.init(), second.lab.init()]);
  const write = storage.setItem;
  storage.setItem = () => { throw new Error("quota exceeded"); };
  await first.run("B");
  storage.setItem = write;
  await second.run("C");
  first.notify();
  await first.run("D");
  assert.deepEqual(JSON.parse(storage.value).entries.map(row => row.spec_sha256), ["A", "C"]);
  assert.deepEqual((await first.export()).entries.map(row => row.spec_sha256), ["A", "B", "D"]);
  assert.equal(first.lab.journalHasUnsavedChanges, true);
  assert.equal(first.lab.journalStorageWarning, unsaved);
  first.lab.resolveJournalConflict();
  assert.deepEqual((await first.export()).entries.map(row => row.spec_sha256), ["A", "C"]);
  assert.equal(first.lab.journalHasUnsavedChanges, false);
});

test("denied reads keep the in-memory journal usable for runs and exports", async () => {
  const tab = await browser({
    getItem() { throw new Error("storage denied"); },
    setItem() { assert.fail("writing without reading the stored head"); },
  });
  await tab.lab.init();
  await tab.run("A");
  await tab.run("B");
  assert.deepEqual(tab.submitted, [[], ["A"]]);
  assert.match(tab.lab.journalSummary, /N = 2$/);
  assert.equal(tab.lab.journalStorageWarning, unsaved);
  assert.deepEqual((await tab.export()).entries.map(row => row.spec_sha256), ["A", "B"]);
});

for (const withLocks of [false, true]) {
  test(`stale journal writes detect a conflict ${withLocks ? "inside Web Locks" : "without Web Locks"}`, async () => {
    const storage = memoryStorage();
    let finishB;
    const pending = new Promise(resolve => { finishB = resolve; });
    let acquired = false;
    const locks = withLocks ? {
      async request(_key, action) {
        acquired = true;
        try { return await action(); } finally { acquired = false; }
      },
    } : undefined;
    const tabB = await browser(storage, {
      locks,
      async evaluate(journal, name) {
        await pending;
        return append(journal, name);
      },
    });
    const tabA = await browser(storage);
    await Promise.all([tabA.lab.init(), tabB.lab.init()]);
    const runB = tabB.run("B");
    await tabA.run("A");
    if (withLocks) {
      const read = storage.getItem;
      storage.getItem = function () {
        assert.equal(acquired, true);
        return read.call(this);
      };
    }
    finishB();
    await runB;
    assert.deepEqual(tabB.submitted, [[]]);
    assert.deepEqual(JSON.parse(storage.value).entries.map(row => row.spec_sha256), ["A"]);
    assert.equal(tabB.lab.runError, conflict);
    assert.equal(tabB.lab.journalHead, "B");
    assert.equal(tabB.lab.journalHasUnsavedChanges, true);
  });
}

test("reading malformed stored rows leaves rendering, import and clear usable", async () => {
  const storage = memoryStorage('{"entries":[{}],"specs":{}}');
  const tab = await browser(storage);
  await tab.lab.init();
  assert.doesNotThrow(() => tab.lab.journalRows);
  assert.match(tab.lab.journalError, /stored journal is invalid/i);
  assert.equal(tab.lab.journalLocked, false);
  assert.deepEqual(await tab.export(), { entries: [], specs: {} });
  const imported = append({ entries: [], specs: {} }, "imported");
  await tab.lab.importJournal({ target: { files: [imported] } });
  if (tab.lab.pendingImport) await tab.lab.confirmImport();
  assert.equal(tab.lab.journalHead, "imported");
  storage.value = JSON.stringify({ ...imported, entries: [{ ...imported.entries[0], seq: "0" }] });
  tab.notify();
  assert.equal(tab.lab.journalHead, "imported");
  assert.match(tab.lab.journalError, /stored journal is invalid/i);
  tab.lab.requestClear();
  await tab.lab.clearJournal();
  assert.equal(tab.lab.journalHead, "none");
  assert.equal(tab.lab.journalError, "");
});

test("the validated seed is displayed as decimal text", async () => {
  const tab = await browser(memoryStorage());
  tab.lab.result = { placebo: { seed: "5427326730394985615", replicates: 10000, t_obs: 0 } };
  assert.match(tab.lab.histogramSummary, /Seed 5427326730394985615/);
});
