const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const test = require("node:test");
const vm = require("node:vm");

const web = path.resolve(__dirname, "../../../../web");
const moduleAt = file => import(pathToFileURL(path.join(web, file)));
const readJson = file => JSON.parse(readFileSync(path.resolve(web, "..", file), "utf8"));
const source = file => readFileSync(path.join(web, file), "utf8");

test("signed mean formatting and small p-values stay readable", async () => {
  const { count, deadPools, percent, probability, utc } = await moduleAt("ui.js");
  assert.equal(percent(0.1256055, true), "+12.6%");
  assert.equal(percent(-0.15250, true), "−15.3%");
  assert.equal(percent(0, true), "0.0%");
  assert.equal(percent(null, true), "—");
  assert.equal(percent(0.0000026, true), "+0.00026%");
  assert.equal(probability(0.00279972, 2), "0.0028");
  assert.equal(probability(0.999999, 2), "1.00");
  assert.equal(probability(2.99861e-10), "3.0 × 10⁻¹⁰");
  assert.equal(count(0), "0");
  assert.equal(count(null), "—");
  assert.equal(utc(null), "—");
  assert.equal(deadPools({ pools_with_candles: 100, survivors: 20, unknown_snapshots: 3 }), 77);
  assert.equal(deadPools({ pools_with_candles: 100, survivors: 20, unknown_snapshots: null }), null);
});

test("heat colors distinguish gain, loss, depth and missing data", async () => {
  const { heatmapShade } = await moduleAt("search-data.js");
  assert.equal(heatmapShade(-0.6, 0.6), "heat-negative heat-5");
  assert.equal(heatmapShade(0.05, 0.6), "heat-positive heat-1");
  assert.equal(heatmapShade(3, 0.6), "heat-positive heat-5");
  assert.equal(heatmapShade(0, 0.6), "heat-neutral");
  assert.equal(heatmapShade(null, 0.6), "heat-neutral");
});

test("search grid uses variant identities for both outlines even if rows are reordered", async () => {
  const { searchGrid, searchSummary } = await moduleAt("search-data.js");
  const batch = readJson("registry/search/batch-2.json");
  batch.variants.reverse();
  const summary = searchSummary(batch);
  const grid = searchGrid(batch, summary.best);
  assert.equal(summary.losses, summary.total);
  assert.equal(grid.families.length, 3);
  assert.equal(grid.exits.length, 6);
  const cells = grid.families.flatMap(family => family.rows.flatMap(row => row.cells));
  assert.equal(cells.length, batch.n_trials);
  assert.equal(cells.find(cell => cell.appearance.includes("heat-selected")).id, batch.selected.spec_sha256);
  assert.equal(cells.find(cell => cell.appearance.includes("heat-best")).id, summary.best.spec_sha256);
  assert.equal(grid.discovery.raw, "0.0028");
  assert.equal(grid.discovery.adjusted, "0.14");
  assert.equal(grid.winner.realistic, "−10.5%");
});

test("Batch 2 requires both its checkout payload and a matching finalized index record", async () => {
  const { batchRegistration } = await moduleAt("search-data.js");
  const batch = readJson("registry/search/batch-2.json");
  const digest = "a".repeat(64);
  const batch_2 = { payload_sha256: digest, report_at: 1797120000, journal_head: batch.journal_head,
    n_trials: batch.n_trials, specs: [batch.selected.spec_sha256], index_complete: true };
  const record = {
    memo_hash: digest, signature: "1".repeat(63) + "2", slot: 477308917, block_time: 1796373388,
    published: { batch: "batch-2", verification: "verified" },
  };
  for (const change of [{ journal_head: null }, { n_trials: 4 }, { specs: ["b".repeat(64)] }]) {
    const status = batchRegistration({ batch_2: { ...batch_2, ...change }, records: [record] }, batch);
    assert.match(status.label, /differs/);
    assert.equal(status.signature, "");
  }
  for (const index of [{ stale: true, batch_2 }, { refreshing: true, batch_2 },
    { batch_2: { ...batch_2, index_complete: false } }, { batch_2: null }]) {
    assert.match(batchRegistration({ ...index, records: [] }, batch).label, /unknown/i);
  }
  assert.equal(batchRegistration({ batch_2, records: [] }, batch).label, "Not registered yet");
  const status = batchRegistration({ batch_2, records: [
    { ...record, slot: record.slot + 1, signature: "1".repeat(63) + "3", duplicate_of: record.signature }, record,
  ] }, batch);
  assert.equal(status.signature, record.signature);
  assert.match(status.label, /^Registered · slot 477,308,917 · .* UTC$/);
  assert.match(status.report, /2026-12-13/);
});

test("search headlines follow the verdict and a registry request failure leaves the badge unset", async t => {
  const { searchPage } = await moduleAt("search.js");
  const batch = readJson("registry/search/batch-2.json");
  batch.selected_verdict = { text: "The result is indistinguishable from luck at 5% after the Šidák adjustment." };
  t.mock.method(globalThis, "fetch", async url => url === "/api/registry"
    ? { ok: false, status: 503, headers: new Headers(), json: async () => ({ detail: "unavailable" }) }
    : { ok: true, json: async () => batch });
  const page = searchPage();
  await page.init();
  assert.equal(page.registration, null);
  assert.equal(page.registryStatus, "Registry index unavailable.");
  assert.equal(page.batch.verdict, batch.selected_verdict.text);
  assert.equal(page.batch.verdictStats, "p 0.24 · adjusted 1.00 · N 54");
  assert.match(source("search.html"), /x-text="batch && batch.verdict"/);
  assert.match(source("search.html"), /x-text="batch && batch.verdictStats"/);
  const best = batch.variants.reduce((a, b) => a.p_value < b.p_value ? a : b);
  best.adjusted_p_value = 0.05;
  await page.loadSearch();
  assert.equal(page.batch.discoveryTitle, "Lowest raw p-value");
  best.adjusted_p_value = 0.050001;
  await page.loadSearch();
  assert.equal(page.batch.discoveryTitle, "The discovery that wasn’t");
  assert.match(page.batch.winnerLabel, /6\u00a0h$/);
  assert.equal(page.batch.winner.pComparison, "0.24 → 1.00");
  batch.selected.verdict_status = "edge_survives_placebo";
  await page.loadSearch();
  assert.equal(page.batch.headlineVerdict, "Search complete.");
});

test("unreliable p-values carry their warning into heatmap cells, cards and the landing summary", async t => {
  const { searchGrid, searchSummary } = await moduleAt("search-data.js");
  const { landingPage } = await moduleAt("landing.js");
  const batch = readJson("registry/search/batch-2.json");
  const { best } = searchSummary(batch);
  Object.assign(best, { placebo_status: "unreliable: strata too small", collision_rate: 0.02 });
  batch.selected = best;
  const grid = searchGrid(batch, best);
  const cell = grid.families.flatMap(family => family.rows.flatMap(row => row.cells)).find(row => row.id === best.spec_sha256);
  t.mock.method(globalThis, "fetch", async () => ({ ok: true, json: async () => batch }));
  const landing = landingPage();
  await landing.loadSearch();
  for (const row of [cell, grid.discovery, grid.winner, landing.search]) {
    assert.match(row.reliability, /unreliable: strata too small.*2\.0%/i);
  }
  assert.match(source("search.html"), /x-text="cell.reliability"/);
  assert.match(source("search.html"), /x-text="batch.discovery.reliability"/);
  assert.match(source("search.html"), /x-text="batch.winner && batch.winner.reliability"/);
  assert.match(source("index.html"), /x-text="search.reliability"/);
});

test("replay percentages use the observed count rather than the corrected p-value", async t => {
  const { searchGrid, searchSummary } = await moduleAt("search-data.js");
  const { landingPage } = await moduleAt("landing.js");
  const demo = readJson("demo/recorded-run.json");
  const batch = readJson("registry/search/batch-2.json");
  demo.placebo.p_value = 1 / 10001;
  demo.verdict = { status: "indistinguishable_from_luck" };
  t.mock.method(globalThis, "fetch", async () => ({ ok: true, json: async () => demo }));
  const page = landingPage();
  await page.loadDemo();
  assert.equal(page.demo.tail, "0.00%");
  assert.equal(searchGrid(batch, searchSummary(batch).best).discovery.tail, "99.73%");
});

test("lab selects the newest real cohort and only shows building while a build is active", async t => {
  const { strategyLab } = await moduleAt("app.js");
  t.mock.method(globalThis, "fetch", async url => ({ ok: true, json: async () => responses[url] }));
  const previousWindow = globalThis.window;
  globalThis.window = { addEventListener() {} };
  t.after(() => { globalThis.window = previousWindow; });
  const synthetic = { fingerprint: "archive", label: "synthetic" };
  const status = { cohorts: [synthetic] };
  const responses = {
    "/api/status": status,
    "/api/spec/examples": { examples: [] },
    "/api/spec/schema": { schema: {} },
  };
  const lab = strategyLab();
  lab.loadDemo = async () => {};
  lab.refreshJournal = () => {};
  await lab.init();
  assert.equal(lab.cohortChoice, "seed");
  assert.equal(lab.dailyCohortMessage, "No daily cohort is available yet.");
  assert.match(source("lab.html"), /x-text="dailyCohortMessage"/);
  for (const [phase, reason] of [["disabled", "no key"], ["skipped", "reserve"], ["failed", "incomplete cohort"]]) {
    status.cohort_refresh = { status: phase, reason };
    await lab.init();
    assert.equal(lab.dailyCohortMessage, "No daily cohort is available yet.");
  }
  status.cohort_refresh = { status: "building", updated_at: Date.parse("2026-12-04T08:03:00Z") / 1000 };
  await lab.init();
  assert.equal(lab.dailyCohortMessage, "The daily cohort is being built (started 08:03 UTC).");
  status.wallet_registration = false;
  status.wallet_registration_reason = "Wallet registration requires a clean Git checkout.";
  status.cohorts = [synthetic, { fingerprint: "newest", label: "real" }, { fingerprint: "older", label: "real" }];
  await lab.init();
  assert.equal(lab.cohortChoice, "newest");
  assert.equal(lab.dailyCohortMessage, "");
  assert.equal(lab.registrationReason, status.wallet_registration_reason);
});

test("ledger links use validated Solana pool addresses and a fixed origin", async () => {
  const { strategyLab } = await moduleAt("app.js");
  const { REGISTRY } = await moduleAt("registry-core.js");
  const page = strategyLab();
  page.result = { ...readJson("demo/recorded-run.json"), label: "real" };
  page.ledger = { rows: [
    { pool_id: REGISTRY, geckoterminal_url: "https://example.invalid/" },
    { pool_id: "../other", geckoterminal_url: "https://example.invalid/" },
    { pool_id: "z".repeat(44) },
  ] };
  assert.deepEqual(page.tradeRows.map(row => row.linkPool), [REGISTRY, "", ""]);
  assert.match(source("lab.html"), /x-bind:href="'https:\/\/www\.geckoterminal\.com\/solana\/pools\/' \+ trade\.linkPool"/);
  page.result.label = "synthetic";
  assert.equal(page.tradeRows[0].linkPool, "");
});

test("lab shows the verdict with all p-values and uses the adjusted detectable edge", async () => {
  const { strategyLab } = await moduleAt("app.js");
  const lab = strategyLab();
  lab.result = { verdict: { text: "Text from the API." }, placebo: {
    p_value: 0.24, adjusted_p_value: 0.999999, n_trials: 54,
    mde: { fraction_of_notional: 0.0249, sidak_fraction_of_notional: 0.0395 },
  } };
  assert.equal(lab.verdictStats, "p 0.24 · adjusted 1.00 · N 54");
  assert.equal(lab.detectableEdge, "4.0%");
  assert.match(source("lab.html"), /x-text="result.verdict.text"/);
  assert.match(source("lab.html"), /x-text="verdictStats"/);
  assert.match(source("lab.html"), /Smallest detectable edge[^<]*adjusted for N/i);
});

test("failed and expired ledger requests preserve the run's known fill count", async t => {
  const { strategyLab } = await moduleAt("app.js");
  const lab = strategyLab();
  lab.result = { counts: { filled: 11 }, trades: { url: "/api/run/test/trades" } };
  let fail = true;
  t.mock.method(globalThis, "fetch", async () => fail
    ? { ok: false, status: 404, json: async () => ({ detail: "Ledger expired." }) }
    : { ok: true, json: async () => ({ rows: [{}], offset: 0, total: 11 }) });
  await lab.loadTrades(0);
  assert.equal(lab.tradeRange, "11 filled trades · rows unavailable");
  fail = false;
  await lab.loadTrades(0);
  assert.equal(lab.tradeRange, "1–1 of 11");
  fail = true;
  await lab.loadTrades(0);
  assert.equal(lab.tradeRange, "11 filled trades · rows unavailable");
  assert.deepEqual(lab.tradeRows, []);
});

test("the recorded histogram highlights the bin containing the observed statistic", async () => {
  const { histogramOption } = await moduleAt("lab-charts.js");
  const { placebo } = readJson("demo/recorded-run.json");
  const palette = { signal: "#ff9123", histogram: "#334455", muted: "#8797a8", line: "#dddddd" };
  const option = histogramOption(placebo, palette);
  assert.equal(option.xAxis.axisLabel.color, palette.muted);
  assert.equal(option.yAxis.axisLabel.color, palette.muted);
  const series = option.series[0];
  const highlighted = series.data.map((row, dataIndex) => series.renderItem({ dataIndex }, {
    value: index => row[index], coord: values => values,
  }).style.fill).flatMap((fill, index) => fill === palette.signal ? [index] : []);
  assert.deepEqual(highlighted, [15]);
  assert.deepEqual(series.data[15].slice(0, 2), [-0.15419073505618816, -0.15113778329853134]);
  const upper = histogramOption({ ...placebo, t_obs: placebo.histogram.bin_edges.at(-1) }, palette).series[0];
  assert.equal(upper.renderItem({ dataIndex: upper.data.length - 1 }, {
    value: index => upper.data.at(-1)[index], coord: values => values,
  }).style.fill, palette.signal);

  const echarts = require(path.join(web, "vendor/echarts/echarts.min.js"));
  const chart = echarts.init(null, null, { renderer: "svg", ssr: true, width: 540, height: 280 });
  try {
    chart.setOption({ ...option, animation: false });
    const svg = chart.renderToSVGString();
    assert.match(svg, /fill="#ff9123" ecmeta_series_index="0" ecmeta_data_index="15"/);
    const marker = svg.match(/<path d="M([\d.]+) [^"]+"[^>]*stroke="#ff9123"/);
    assert.ok(marker, "The observed marker is visible");
    const x = value => chart.convertToPixel({ xAxisIndex: 0 }, value);
    assert.ok(Math.abs(Number(marker[1]) - x(placebo.t_obs)) < 1, "The marker uses the unrounded observation");
    assert.ok(x(series.data[15][0]) < Number(marker[1]) && Number(marker[1]) < x(series.data[15][1]));
  } finally {
    chart.dispose();
  }
});

test("lab evidence formats PSR and DSR in scientific notation and Sharpe to two decimals", async () => {
  const { strategyLab } = await moduleAt("app.js");
  const page = strategyLab();
  page.result = readJson("demo/recorded-run.json");
  assert.deepEqual(page.evidenceMetrics.slice(0, 3).map(row => row.value), ["3.0 × 10⁻¹⁰", "3.0 × 10⁻¹⁰", "−1.46"]);
});

test("layout contains the heatmaps and return arrow and keeps winner p-values together", () => {
  const search = source("search.html");
  const css = source("app.css");
  assert.match(search, /class="heat-family"[^>]*>\s*<div class="table-scroll"[^>]*>\s*<table class="heatmap">/);
  assert.match(css, /\.heatmap thead th\s*\{[^}]*white-space:\s*normal/);
  assert.match(css, /\.search-header \.page-title\s*\{[^}]*overflow-wrap:\s*anywhere/);
  assert.match(search, /class="winner-p" x-text="batch.winner.pComparison"/);
  assert.match(css, /\.winner-p\s*\{[^}]*white-space:\s*nowrap/);
  assert.match(css, /\.return-pair > div \+ div\s*\{[^}]*padding-inline-start:/);
  assert.match(css, /\.return-pair > div \+ div::before\s*\{[^}]*inset-inline-start:\s*0/);
});

test("identifier-bearing eyebrows are exempt from the uppercase rule", () => {
  assert.match(source("app.css"), /\.eyebrow:not\(\.identifier\)\s*\{\s*text-transform:\s*uppercase/);
  for (const [file, binding] of [["lab.html", "runHeader"], ["lab.html", "cohortHeader"],
    ["registry.html", "registryAddress"], ["search.html", "batch.cohort"]]) {
    const paragraph = source(file).match(new RegExp(`<p[^>]*>[^]*?x-text="${binding.replace(".", "\\.")}"[^]*?</p>`, "g"))
      ?.at(-1)?.split("<p").at(-1);
    assert.ok(paragraph, binding);
    assert.ok(!paragraph.includes("eyebrow") || paragraph.includes("identifier"), binding);
  }
});

test("navigation targets are centered at 44 px and the checked memo has a visible review field", () => {
  assert.match(source("app.css"), /\.site-links a, \.lab-tabs a\s*\{[^}]*min-width:\s*44px[^}]*justify-content:\s*center/);
  assert.match(source("lab.html"), /<details open x-show="registrationMemo">\s*<summary>Checked memo<\/summary>\s*<p class="mono" x-text="registrationMemo">/);
});

test("waterfalls preserve signed changes, totals and missing steps", async () => {
  const { waterfallRanges } = await moduleAt("lab-charts.js");
  const ranges = means => waterfallRanges(means.map(mean_fraction_of_notional => ({ mean_fraction_of_notional })));
  assert.deepEqual(ranges([0.125, -0.125, -0.375]), [[0, 0, 12.5, 12.5], [1, 12.5, -12.5, -25],
    [2, -12.5, -37.5, -25], [3, 0, -37.5, -37.5]]);
  assert.deepEqual(ranges([-0.125, 0, 0.25]), [[0, 0, -12.5, -12.5], [1, -12.5, 0, 12.5],
    [2, 0, 25, 25], [3, 0, 25, 25]]);
  assert.deepEqual(ranges([null, 0, 0]), [[2, 0, 0, 0], [3, 0, 0, 0]]);
});

test("landing reports each unavailable endpoint independently", async t => {
  const { landingPage } = await moduleAt("landing.js");
  const demo = readJson("demo/recorded-run.json");
  demo.placebo = { ...demo.placebo, p_value: 0.01, adjusted_p_value: 0.42, n_trials: 54 };
  let demoFails = true;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async url => {
    const isDemo = url === "/api/demo/recorded";
    return (isDemo === demoFails)
      ? { ok: false, json: async () => ({ detail: "unavailable" }) }
      : { ok: true, json: async () => isDemo
        ? { ...demo, label: "real", verdict: { status: "indistinguishable_from_luck", text: "Text from the API." } }
        : readJson("registry/search/batch-2.json") };
  };
  t.after(() => { globalThis.fetch = originalFetch; });

  const withSearch = landingPage();
  await withSearch.init();
  assert.equal(withSearch.demo, null);
  assert.equal(withSearch.demoStatus, "Recorded result unavailable.");
  assert.equal(withSearch.search.raw, "0.0028");
  assert.match(source("index.html"), /class="tile-grid search-tiles"[^]*?<\/dl>\s*<p class="credit">[^]*?GeckoTerminal[^]*?Metrics computed by Placebo/);

  demoFails = false;
  const withDemo = landingPage();
  await withDemo.init();
  assert.equal(withDemo.search, null);
  assert.equal(withDemo.searchStatus, "Search results unavailable.");
  assert.equal(withDemo.demo.naive, "+12.6%");
  assert.equal(withDemo.demo.realistic, "−15.3%");
  assert.equal(withDemo.demo.dead, "1,866");
  assert.equal(withDemo.demo.verdict, "Text from the API.");
  assert.equal(withDemo.demo.verdictStats, "p 0.01 · adjusted 0.42 · N 54");
  assert.match(source("index.html"), /x-text="demo.verdictStats"/);
});

test("Alpine CSP evaluates the new conditional and action bindings", () => {
  const context = {
    window: {}, queueMicrotask() {}, Element: class {}, HTMLIFrameElement: class {}, HTMLScriptElement: class {},
    MutationObserver: class {}, document: { createElement: () => ({}) }, console, setTimeout,
  };
  Object.assign(context.window, context);
  vm.runInNewContext(readFileSync(path.join(web, "vendor/alpine-csp/alpine.min.js"), "utf8"), context);
  const evaluate = (state, expression) => context.window.Alpine.evaluate({ _x_dataStack: [state] }, expression);
  const lab = { example: { file: "spike.json" }, selectExample(file) { this.choice = file; }, choice: "" };
  evaluate(lab, "selectExample(example.file)");
  assert.equal(lab.choice, "spike.json");
  assert.equal(evaluate({ result: null }, "result && result.recorded"), null);
  assert.equal(evaluate({ detail: null }, "detail ? detail.batch : 'Verification'"), "Verification");
  assert.equal(evaluate({ registration: { signature: "signature" } },
    "'https://solscan.io/tx/' + registration.signature"), "https://solscan.io/tx/signature");
});

test("the execution rung names the metric, discloses coverage and matches all three digests", async t => {
  const { strategyLab } = await moduleAt("app.js");
  const lab = strategyLab();
  const identity = {
    cohort_fingerprint: "cohort-a", spec_sha256: "spec-a", source_sha256: "source-a", run_id: "checked-run",
  };
  lab.result = { provenance: { ...identity, run_id: "current-run" }, ladder: { steps: [
    { label: "with_dead_pools", assumptions: [] },
    { label: "realistic_execution", assumptions: [{ key: "latency_bars", value: 1, source: "spec" }] },
  ] } };
  const lastAssumption = () => lab.ladderSteps[1].assumptions.at(-1);
  const metric = "Bar-open prediction error against the first in-bar buy, amounts verified on-chain";
  const unverified = `${metric}. No samples verified on-chain for this window`;
  assert.equal(lastAssumption(), unverified);
  let response = { available: false };
  t.mock.method(globalThis, "fetch", async url => {
    assert.equal(url, "/api/execution-check");
    return { ok: true, json: async () => response };
  });
  await lab.loadExecutionCheck();
  assert.equal(lastAssumption(), unverified);
  response = {
    available: true, provenance: identity,
    summary: {
      n_verified: 44, n_no_tape: 0, n_ambiguous: 1, n_incomplete: 2,
      n_unreadable: 1, n_undecodable: 1, n_token_mismatch: 1, n_rpc_budget_exhausted: 0,
      denominator: "44 verified on-chain of 50 sampled model-accepted entries (49 entries rejected by the slippage limit were not sampled)",
      gross_price_error_bp: { median_abs_bp: 42, p90_abs_bp: 90, bias_bp: -5 },
      curve_price_error_bp: { median_abs_bp: 12, p90_abs_bp: 30, bias_bp: 2 },
    },
  };
  await lab.loadExecutionCheck();
  assert.ok(lastAssumption().startsWith(`Run checked-run. ${metric}. Gross basis median |error| 42 bp, P90 90 bp, bias −5 bp`));
  assert.match(lastAssumption(), /Curve basis median \|error\| 12 bp, P90 30 bp, bias \+2 bp/);
  assert.match(lastAssumption(), /44 verified on-chain of 50 sampled model-accepted entries \(49 entries rejected by the slippage limit were not sampled\)/);
  assert.match(lastAssumption(), /1 ambiguous, 2 incomplete tape reads/);
  assert.match(lastAssumption(), /1 unreadable, 1 undecodable, 1 tape token mismatch/);
  assert.match(lastAssumption(), /without replacement/);
  assert.match(lastAssumption(), /Trades between the bar open and the first buy, including sells, contribute/);
  assert.equal(lab.showExecutionAttribution, true);
  assert.deepEqual(lab.ladderSteps[0].assumptions, []);
  for (const field of ["cohort_fingerprint", "spec_sha256", "source_sha256"]) {
    lab.result.provenance[field] = "different";
    assert.match(lastAssumption(), /^Measured on run checked-run.*not verified for this window/);
    lab.result.provenance[field] = identity[field];
  }
  lab.executionCheck.summary.n_verified = 0;
  lab.executionCheck.summary.gross_price_error_bp = null;
  lab.executionCheck.summary.curve_price_error_bp = null;
  assert.match(lastAssumption(), /No samples verified on-chain for this window/);
  assert.doesNotMatch(lastAssumption(), /P90/);
  assert.match(source("lab.html"), /<li x-text="assumption"><\/li>/);
});
