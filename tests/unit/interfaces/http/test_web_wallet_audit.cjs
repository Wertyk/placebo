const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const web = path.resolve(__dirname, "../../../../web");

async function walletModule(fetch) {
  const modules = new Map();
  const context = vm.createContext({ Promise, setTimeout, fetch });
  function load(filename) {
    if (!modules.has(filename)) modules.set(filename, new vm.SourceTextModule(
      fs.readFileSync(path.join(web, filename), "utf8"), { context, identifier: filename }
    ));
    return modules.get(filename);
  }
  const module = load("wallet-audit.js");
  await module.link(name => load(name.replace(/^\.\//, "")));
  await module.evaluate();
  return module.namespace.walletAudit;
}

const address = "1".repeat(32);
const report = {
  statistics: { k: 3, p_value: 0.01, adjusted_p_value: 0.029701, verdict: { text: "The edge survives." } },
  evidence: {
    t_obs: 0.04, used: 12, excluded: 1, slippage_rejected: 2, unfilled: 0, percentile: 0.99,
    small_groups: 0, histogram: { counts: [10000], bin_edges: [0, 0.04] }, execution_samples: 12,
    execution_quality: { median_abs_bp: 47, p90_abs_bp: 90, bias_bp: -17 },
  },
  settled_evidence: { t_obs: 0.02, used: 14 },
  settled_statistics: { k: 3, p_value: 0.015, adjusted_p_value: 0.044, verdict: { reason: null } },
  censored: 2, unmatched_sells: 3, coverage: { share: 0.42, cohort_swaps: 20, total_swaps: 35 },
  cohort_start_unix: 0, cohort_end_unix: 600, method: ["Test method."], incomplete_reasons: [],
};

test("submit, show queued and running, then render the audit metrics", async () => {
  const factory = await walletModule();
  const states = ["queued", "running", "done"];
  const seen = [];
  let charts = 0;
  let component;
  component = factory({
    request: async (url, opts) => {
      if (opts) {
        assert.equal(url, "/api/wallet-audit");
        assert.deepEqual(JSON.parse(opts.body), { address, k: 3 });
        return { id: "job-id" };
      }
      assert.equal(url, "/api/wallet-audit/job-id");
      const status = states.shift();
      return { status, result: status === "done" ? report : null };
    },
    wait: async () => { seen.push(component.status); },
    draw: () => { charts++; },
  });
  component.$nextTick = fn => fn();
  component.address = address;
  component.k = "3";
  await component.runAudit();
  assert.ok(seen.includes("queued"));
  assert.ok(seen.includes("running"));
  assert.equal(component.status, "done");
  assert.equal(component.result.statistics.verdict.text, "The edge survives.");
  assert.match(component.probabilities, /0\.01.*0\.03.*3/);
  assert.match(component.cutoffSummary, /2\.0%.*0\.044.*14 lots/);
  assert.match(component.coverageText, /42\.0%.*20.*35/);
  assert.match(component.executionText, /47 bp.*90 bp/);
  assert.match(component.percentileText, /99\.0%/);
  assert.equal(charts, 1);
});

test("show server jobs that failed and POST requests that were refused", async () => {
  const factory = await walletModule();
  for (const [status, message] of [
    ["failed", "Wallet audit failed safely."], ["refused", "No daily cohort is available yet"],
  ]) {
    const component = factory({
      request: async (_, opts) => {
        if (opts && status === "refused") throw new Error(message);
        return opts ? { id: "job-id" } : { status, detail: message };
      },
      wait: async () => {},
    });
    component.address = address;
    await component.runAudit();
    assert.equal(component.status, status);
    assert.equal(component.error, message);
    assert.equal(component.busy, false);
  }
});

test("wallet section renders submitted and returned text without HTML injection", () => {
  const html = fs.readFileSync(path.join(web, "lab.html"), "utf8");
  const section = html.match(/<section id="wallet-audit"[\s\S]*?<\/section>/)?.[0];
  assert.ok(section);
  assert.match(html, /href="#wallet-audit"/);
  assert.match(section, /x-text="result.statistics.verdict.text"/);
  assert.doesNotMatch(section, /x-html|innerHTML|<script/);
});

test("retries transient GET errors with backoff and Retry-After using the accepted job", async () => {
  const factory = await walletModule();
  const waits = [];
  let reads = 0;
  let submissions = 0;
  const component = factory({
    request: async (url, opts) => {
      if (opts) { submissions++; return { id: "original-job" }; }
      assert.equal(url, "/api/wallet-audit/original-job");
      reads++;
      if (reads === 1) throw Object.assign(new Error("network error"), { transient: true });
      if (reads === 2) throw Object.assign(new Error("Busy"), { status: 503, retryAfterMs: 12000 });
      return { status: "done", result: report };
    },
    wait: async delay => { waits.push(delay); },
    draw: () => {},
  });
  component.$nextTick = fn => fn();
  component.address = address;
  await component.runAudit();
  assert.equal(submissions, 1);
  assert.equal(component.jobId, "original-job");
  assert.deepEqual(waits, [1500, 3000, 12000]);
  assert.equal(component.status, "done");
  assert.equal(component.error, "");
});

test("wallet and strategy histograms share linked logo attribution", () => {
  const html = fs.readFileSync(path.join(web, "lab.html"), "utf8");
  function attribution(chart) {
    const source = html.slice(html.indexOf(`id="${chart}"`));
    const credit = source.match(/^[\s\S]*?<figcaption class="credit">([\s\S]*?)<\/figcaption>/)[1];
    return credit.match(/<a [^>]+><img [^>]+><\/a>|Metrics computed by Placebo/g);
  }
  const wallet = attribution("wallet-placebo-chart");
  assert.equal(wallet.length, 3);
  assert.deepEqual(wallet, attribution("placebo-chart"));
});

test("polling parses Retry-After even when a proxy returns a non-JSON error", async () => {
  const calls = [];
  const waits = [];
  const factory = await walletModule(async (url, opts) => {
    calls.push(url);
    if (opts.method === "POST") return { ok: true, json: async () => ({ id: "job-id" }) };
    if (calls.length === 2) {
      return {
        ok: false, status: 503, headers: new Map([["Retry-After", "15"]]),
        json: async () => { throw new SyntaxError("HTML proxy error"); },
      };
    }
    return { ok: true, json: async () => ({ status: "done", result: report }) };
  });
  const component = factory({ wait: async delay => { waits.push(delay); }, draw: () => {} });
  component.$nextTick = fn => fn();
  component.address = address;
  await component.runAudit();
  assert.deepEqual(calls, ["/api/wallet-audit", "/api/wallet-audit/job-id", "/api/wallet-audit/job-id"]);
  assert.deepEqual(waits, [1500, 15000]);
  assert.equal(component.status, "done");
});
