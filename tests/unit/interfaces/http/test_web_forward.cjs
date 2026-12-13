const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const { pathToFileURL } = require("node:url");
const vm = require("node:vm");

const web = path.resolve(__dirname, "../../../../web");
const registry = import(pathToFileURL(path.join(web, "registry.js")));
const html = readFileSync(path.join(web, "registry.html"), "utf8");

const fixture = {
  status: "provisional",
  report_at: 1797120000,
  n_trials: 54,
  specs: [{
    spec_sha256: "a".repeat(64), name: "Winner", status: "ok", counts: { attempts: 29 },
    realistic_mean_net_return: -0.105, p_value: 0.24, adjusted_p_value: 0.99999, sidak_fraction_of_notional: 0.28,
    low_trades: true, unreliable: true, verdict: { text: "This must never render provisionally." },
  }, {
    spec_sha256: "b".repeat(64), name: "No entries", status: "no_trades", counts: { attempts: 0 }, low_trades: true,
  }, {
    spec_sha256: "c".repeat(64), name: "Failed spec", status: "failed", reason: "outcome unavailable",
  }],
};

test("provisional rows show all attempts and diagnostics without a verdict", async () => {
  const { forwardResultView } = await registry;
  const view = forwardResultView(fixture, true);
  assert.equal(view.badge, "Provisional");
  assert.match(view.reportDate, /2026.*UTC/);
  assert.equal(view.provisional, true);
  assert.deepEqual(view.rows.map(row => row.name), ["Winner", "No entries", "Failed spec"]);
  assert.match(view.rows[0].mean, /−10\.5%/);
  assert.equal(view.rows[0].attempts, "29");
  assert.match(view.rows[0].adjustedP, /54/);
  assert.match(view.rows[0].mde, /28\.0%/);
  assert.match(view.rows[0].warnings, /fewer than 30.*unreliable/i);
  assert.equal(view.rows[1].attempts, "0");
  assert.match(view.rows[2].warnings, /outcome unavailable/);
  assert.ok(view.rows.every(row => !row.verdict));
});

test("only verified publications render", async () => {
  const { forwardResultView } = await registry;
  const final = { ...fixture, status: "final" };
  assert.equal(forwardResultView(final, false), null);
  assert.equal(forwardResultView(null, true), null);
  assert.equal(forwardResultView(final, true).badge, "Final");
});

test("the list below the forward table renders one verdict per final strategy and none provisionally", async () => {
  const { forwardResultView } = await registry;
  const table = html.match(/<div class="table-scroll"[^>]+aria-label="Forward strategy results">\s*<table>([\s\S]*?)<\/table>/);
  assert.ok(table);
  assert.doesNotMatch(table[1], />\s*Verdict\s*<|x-text="row\.verdict"/i);
  const placement = html.slice(table.index + table[0].length).match(
    /^\s*<\/div>\s*<template x-if="([^"]+)">\s*<ul>([\s\S]*?)<\/ul>\s*<\/template>\s*<p>The evaluator publishes/,
  );
  assert.ok(placement);
  const [, condition, list] = placement;
  const item = list.match(
    /<template x-for="row in ([^"]+)" x-bind:key="row\.key">\s*<li>\s*<p><strong x-text="([^"]+)"><\/strong> — <span x-text="([^"]+)"><\/span><\/p>\s*<\/li>\s*<\/template>/,
  );
  assert.ok(item);
  const [, rows, name, verdict] = item;

  const context = {
    window: {}, queueMicrotask() {}, Element: class {}, HTMLIFrameElement: class {}, HTMLScriptElement: class {},
    MutationObserver: class {}, document: { createElement: () => ({}) }, console, setTimeout,
  };
  Object.assign(context.window, context);
  vm.runInNewContext(readFileSync(path.join(web, "vendor/alpine-csp/alpine.min.js"), "utf8"), context);
  const evaluate = (state, expression) => context.window.Alpine.evaluate({ _x_dataStack: [state] }, expression);
  const verdictItems = result => {
    const state = { detail: { forward: forwardResultView(result, true) } };
    if (!evaluate(state, condition)) return [];
    return evaluate(state, rows).map(row => [evaluate({ row }, name), evaluate({ row }, verdict)]);
  };
  const texts = [
    "The result is indistinguishable from luck at 5% after the Šidák adjustment.",
    "The strategy produced no uncensored attempts.",
    "The strategy could not be evaluated.",
  ];
  const final = {
    ...fixture,
    status: "final",
    specs: fixture.specs.map((row, i) => ({ ...row, verdict: { text: texts[i] } })),
  };
  assert.deepEqual(verdictItems(final), final.specs.map(row => [row.name, row.verdict.text]));
  assert.deepEqual(verdictItems(fixture), []);
});

test("forward results disclose unindexed exclusions with the census size and pool IDs", async () => {
  const { forwardResultView } = await registry;
  assert.equal(forwardResultView(fixture, true).exclusion, "");
  const cohort = {
    pools_with_candles: 194,
    no_trade_pools: 4,
    coingecko_unindexed_pool_count: 2,
    coingecko_unindexed_pool_ids: ["first-address", "second-address"],
  };
  const view = forwardResultView({ ...fixture, cohort }, true);
  assert.equal(view.exclusion, "Excluded 2 of 200 migrations: not indexed by CoinGecko (deviation from SEMANTICS_v1 S2)");
  assert.equal(view.excludedPoolIds, "first-address, second-address");

  const noExclusions = { ...cohort, coingecko_unindexed_pool_count: 0, coingecko_unindexed_pool_ids: [] };
  assert.equal(forwardResultView({ ...fixture, cohort: noExclusions }, true).exclusion, "");
});

test("the exclusion disclosure states the confirmation rule and one percent ceiling", () => {
  const disclosure = html.match(/<details>\s*<summary x-text="detail\.forward\.exclusion">[\s\S]*?<\/details>/)?.[0];
  assert.ok(disclosure);
  const copy = disclosure.replace(/\s+/g, " ");
  assert.match(copy, /fresh post-cutoff HTTP 404 responses from both CoinGecko lookups \(candles and pool\)/);
  assert.match(copy, /no successful candle page or contradicting listing/);
  assert.match(copy, /the build is incomplete if exclusions exceed 1%/);
});

test("published forward results explain what is checked and how to recompute", () => {
  const publication = html.match(/<template x-if="detail\.forward">\s*<figure>[\s\S]*?<\/figure>/)?.[0];
  assert.ok(publication);
  const copy = publication.replace(/\s+/g, " ");
  assert.ok(copy.includes("The evaluator publishes these aggregates, and the page checks the registration, evaluator code and internal consistency of the numbers"));
  assert.ok(copy.includes("<code>uv run placebo forward &lt;batch&gt;</code> requires a CoinGecko API key with Analyst or higher access"));
  assert.ok(copy.includes("pass its observation time to <code>--as-of</code> in ISO 8601 UTC (e.g. <code>2026-12-11T22:20:00Z</code>)"));
});

test("failed browser spec hashes hide the forward publication", async () => {
  const { webcrypto, createHash } = require("node:crypto");
  globalThis.crypto ??= webcrypto;
  const { registryPage } = await registry;
  const payload = readFileSync(path.resolve(__dirname, "../../../../registry/batch-2.json"), "utf8");
  const expected = createHash("sha256").update(payload).digest("hex");
  const detail = {
    payload, payload_sha256: expected, spec_preimages: {}, s15_verified: true, forward: fixture,
    records: [{ signature: "signature", block_time: 1796302800 }],
    steps: ["onchain_memo", "payload_hash", "spec_preimages", "journal", "semantics", "canonicalizer",
      "before_t_end", "forward"].map(id => ({ id, status: "pass" })),
  };
  const page = registryPage();
  await page.showDetail(expected, async () => ({ detail, expected }));
  assert.equal(page.detail.steps.find(step => step.id === "browser_spec_hashes").status, "fail");
  assert.equal(page.detail.forward, null);
});

test("every server step must pass after both browser hashes match", async () => {
  const { webcrypto, createHash } = require("node:crypto");
  globalThis.crypto ??= webcrypto;
  const { registryPage } = await registry;
  const sha = value => createHash("sha256").update(value).digest("hex");
  const spec = "{}";
  const digest = sha(spec);
  const payload = JSON.stringify({ batch: "batch-test", t_end: 1797120000, specs: [digest], n_trials: 1 });
  const expected = sha(payload);
  const detail = {
    payload, payload_sha256: expected, spec_preimages: { [digest]: spec }, s15_verified: true, forward: fixture,
    records: [{ signature: "signature", block_time: 1796302800 }],
    steps: ["onchain_memo", "payload_hash", "spec_preimages", "journal", "semantics", "canonicalizer",
      "before_t_end", "forward"].map(id => ({ id, status: "pass" })),
  };
  const page = registryPage();
  await page.showDetail(expected, async () => ({ detail, expected }));
  assert.ok(page.detail.forward);
  detail.steps.push({ id: "extra_server_check", status: "unknown" });
  await page.showDetail(expected, async () => ({ detail, expected }));
  assert.equal(page.detail.forward, null);
  detail.steps.find(step => step.id === "forward").status = "fail";
  detail.steps.find(step => step.id === "forward").detail = "Evaluator source digest does not match the published digest.";
  detail.forward = null;
  await page.showDetail(expected, async () => ({ detail, expected }));
  assert.equal(page.detail.forward, null);
  assert.match(page.detail.forwardDetail, /digest does not match/);
});

test("forward display shows censored decisions, fallback, and evaluator code", async () => {
  const { forwardResultView } = await registry;
  const sha = "a".repeat(40);
  const result = {
    ...fixture,
    provenance: { git_sha: sha },
    specs: [
      { ...fixture.specs[0], fallback_attempts: 29 },
      { ...fixture.specs[1], status: "censored", counts: { decisions: 286, attempts: 0, censored: 286 } },
    ],
  };
  const view = forwardResultView(result, true, "verified");
  assert.equal(view.evaluator, `Evaluator code: verified at ${sha}`);
  assert.equal(forwardResultView(result, true, "self_reported").evaluator,
    "Evaluator code is self-reported because the evaluator or cohort builder commit is unavailable on this server");
  assert.match(view.rows[0].warnings, /Fallback: 29 attempts/);
  assert.equal(view.rows[1].decisions, "286");
  assert.equal(view.rows[1].censored, "286");
  assert.match(view.rows[1].warnings, /All 286 decisions are still open at the cutoff \(censored\)/);
});
