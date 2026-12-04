"use strict";

const JOURNAL_KEY = "placebo.journal.v1";
const JOURNAL_UNSAVED = "Not saved in this browser — export the journal";
const JOURNAL_INVALID = "The stored journal is invalid. Import a valid journal or clear it.";
const JOURNAL_CONFLICT = "The journal changed in another tab. Reload it, then run again.";
const JOURNAL_ENTRY_STRINGS = ["prev_hash", "spec_sha256", "status", "cohort_fingerprint", "semantics_hash", "entry_hash"];
const PAGE_SIZE = 50;
const CHECK_DELAY_MS = 450;
const DEFAULT_LIMITS = { max_journal_entries: 512, max_journal_bytes: 256 * 1024 };
const LABELS = {
  naive_survivors: "Naive survivors",
  with_dead_pools: "Add dead pools",
  realistic_execution: "Realistic execution",
};

function finite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function number(value) {
  return finite(value) ? Number(value.toPrecision(6)).toString() : "—";
}

function signed(value) {
  return finite(value) && value > 0 ? "+" + number(value) : number(value);
}

function percent(value, withSign = false) {
  if (!finite(value)) return "—";
  const scaled = value * 100;
  // Two decimals for headline percentages; keep tiny rates (e.g. collisions) visible.
  const text = scaled === 0 || Math.abs(scaled) >= 0.01 ? scaled.toFixed(2) : scaled.toPrecision(2);
  return (withSign && scaled > 0 ? "+" : "") + text + "%";
}

function tone(value) {
  return value > 0 ? "positive" : value < 0 ? "negative" : "";
}

function words(value) {
  return typeof value === "string" ? value.replaceAll("_", " ") : "—";
}

function utc(value) {
  if (value == null) return "—";
  const date = new Date(typeof value === "number" ? value * 1000 : value);
  return Number.isNaN(date.valueOf()) ? "—" : date.toISOString().replace("T", " ").replace(/(?:\.000)?Z$/, " UTC");
}

function short(value) {
  return value.length > 15 ? value.slice(0, 8) + "…" + value.slice(-5) : value;
}

function compact(value) {
  // Byte-for-byte ASCII escaping for the journal size limit applied by the server.
  return JSON.stringify(value).replace(/[^\x00-\x7f]/g, character =>
    "\\u" + character.charCodeAt(0).toString(16).padStart(4, "0"));
}

async function api(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) {
    const { detail } = await response.json();
    if (response.status === 429 || response.status === 503) {
      const wait = response.headers.get("Retry-After");
      throw new Error(wait ? `${detail} Try again in ${wait} seconds.` : detail);
    }
    throw new Error(typeof detail === "string" ? detail : `${detail.path}: ${detail.message}`);
  }
  return response.json();
}

function post(url, body, signal) {
  return api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body, signal });
}

function schemaRows(schema) {
  const rows = [];
  function visit(node, path, refs = []) {
    if (node.$ref?.startsWith("#/") && !refs.includes(node.$ref)) {
      const resolved = node.$ref.slice(2).split("/").reduce(
        (value, key) => value?.[key.replaceAll("~1", "/").replaceAll("~0", "~")], schema);
      if (resolved) {
        visit({ ...resolved, ...node, $ref: undefined }, path, [...refs, node.$ref]);
        return;
      }
    }
    const constraints = [];
    if (node.type) constraints.push([node.type].flat().join(" / "));
    if (node.enum) constraints.push("one of " + node.enum.map(value => JSON.stringify(value)).join(", "));
    if ("const" in node) constraints.push("constant " + JSON.stringify(node.const));
    for (const [key, label] of Object.entries({
      minimum: "min", maximum: "max", exclusiveMinimum: "greater than", exclusiveMaximum: "less than",
      minLength: "min length", maxLength: "max length", minItems: "min items", maxItems: "max items",
    })) {
      if (key in node) constraints.push(`${label} ${node[key]}`);
    }
    rows.push({ id: rows.length, path, description: node.description, constraints: constraints.join(" · ") });
    for (const [key, property] of Object.entries(node.properties ?? {})) {
      visit(property, path === "$" ? key : `${path}.${key}`, refs);
    }
    if (node.items && !Array.isArray(node.items)) visit(node.items, path + "[]", refs);
    for (const type of ["oneOf", "anyOf", "allOf"]) {
      node[type]?.forEach((variant, index) => visit(variant, `${path} · ${type} ${index + 1}`, refs));
    }
  }
  visit(schema, "$");
  return rows;
}

function emptyJournal() {
  return { entries: [], specs: {} };
}

function journalHead(journal) {
  return journal.entries.at(-1)?.entry_hash ?? "none";
}

function validJournalShape(journal) {
  return Array.isArray(journal?.entries) && journal.specs !== null &&
    typeof journal.specs === "object" && !Array.isArray(journal.specs) &&
    journal.entries.every(row => row && Object.keys(row).length === JOURNAL_ENTRY_STRINGS.length + 1 &&
      Number.isSafeInteger(row.seq) && row.seq >= 0 &&
      JOURNAL_ENTRY_STRINGS.every(field => typeof row[field] === "string"));
}

function readStoredJournal() {
  let stored;
  try {
    stored = localStorage.getItem(JOURNAL_KEY);
  } catch {
    return { status: "unavailable" };
  }
  try {
    const journal = stored === null ? emptyJournal() : JSON.parse(stored);
    if (validJournalShape(journal)) return { status: "ok", journal };
  } catch {
    // A non-JSON value in localStorage is also an invalid journal.
  }
  return { status: "invalid" };
}

function withJournalLock(action) {
  return navigator.locks ? navigator.locks.request(JOURNAL_KEY, action) : action();
}

function tradeRow(row) {
  const pool = row.pool_id;
  const entryTotal = row.entry_fee_sol + row.entry_base_fee_sol + row.entry_priority_fee_sol;
  const exitTotal = row.exit_fee_sol + row.exit_base_fee_sol + row.exit_priority_fee_sol;
  return {
    key: pool + "/" + row.entry_fill_time,
    pool,
    shortPool: short(pool),
    link: row.geckoterminal_url,
    synthetic: !row.geckoterminal_url,
    entry: utc(row.entry_fill_time),
    exit: utc(row.exit_fill_time),
    outcome: words(row.outcome),
    prices: `${number(row.entry_price)} → ${number(row.exit_price)} SOL/token`,
    tokens: number(row.tokens),
    feeTotal: number(entryTotal + exitTotal),
    fees: `Entry ${number(entryTotal)} (pool ${number(row.entry_fee_sol)}, base ${number(row.entry_base_fee_sol)}, priority ${number(row.entry_priority_fee_sol)}); exit ${number(exitTotal)} (pool ${number(row.exit_fee_sol)}, base ${number(row.exit_base_fee_sol)}, priority ${number(row.exit_priority_fee_sol)}).`,
    tone: tone(row.net_pnl_sol),
    pnl: signed(row.net_pnl_sol),
  };
}

function waterfallOption(steps) {
  const names = ["Naive\nsurvivors", "Δ Dead\npools", "Δ Execution", "Realistic"];
  const [naive, withDead, realistic] = steps.map(step => step.mean_pnl_sol);
  const ranges = [[0, naive], [naive, withDead], [withDead, realistic], [0, realistic]];
  const [naiveFraction, deadFraction, realisticFraction] = steps.map(step => step.mean_fraction_of_notional);
  const fractions = [[0, naiveFraction], [naiveFraction, deadFraction], [deadFraction, realisticFraction], [0, realisticFraction]];
  const data = ranges.flatMap(([start, end], index) => {
    const [from, to] = fractions[index];
    return finite(start) && finite(end)
      ? [[index, start, end, end - start, finite(from) && finite(to) ? to - from : null]]
      : [];
  });
  return {
    animation: false,
    grid: { top: 29, right: 10, bottom: 42, left: 66 },
    graphic: data.length ? [] : [{ type: "text", left: "center", top: "middle", style: { text: "No uncensored attempts" } }],
    tooltip: {
      renderMode: "richText",
      formatter: ({ data: [index, , , delta, fraction] }) =>
        `${names[index].replace("\n", " ")}  ${signed(delta)} SOL (${percent(fraction, true)} of notional)`,
    },
    xAxis: { type: "category", data: names, axisLabel: { interval: 0 }, axisLine: { onZero: false } },
    yAxis: { type: "value", name: "SOL / attempt", axisLabel: { formatter: number } },
    series: [{
      type: "custom",
      encode: { x: 0, y: [1, 2] },
      data,
      renderItem: (_params, item) => {
        const [index, start, end, delta] = [0, 1, 2, 3].map(dimension => item.value(dimension));
        const [center, y0] = item.coord([index, start]);
        const y1 = item.coord([index, end])[1];
        const width = Math.min(60, item.size([1, 0])[0] * 0.57);
        const fill = index === 0 || index === 3 ? "#244caa" : delta < 0 ? "#a13d19" : "#146067";
        return {
          type: "group",
          children: [
            { type: "rect", shape: { x: center - width / 2, y: Math.min(y0, y1), width, height: Math.max(2, Math.abs(y0 - y1)) }, style: { fill } },
            { type: "text", style: { x: center, y: Math.min(y0, y1) - 6, text: signed(delta), align: "center", verticalAlign: "bottom", fill: "#152034" } },
          ],
        };
      },
    }],
  };
}

function histogramOption(placebo) {
  const { counts, bin_edges: edges } = placebo.histogram;
  const observed = placebo.t_obs;
  const marker = finite(observed);
  const data = counts.flatMap((count, index) =>
    finite(edges[index]) && finite(edges[index + 1]) ? [[edges[index], edges[index + 1], count]] : []);
  return {
    animation: false,
    grid: { top: 29, right: 20, bottom: 50, left: 58 },
    graphic: data.length ? [] : [{ type: "text", left: "center", top: "middle", style: { text: "No placebo sample" } }],
    tooltip: { renderMode: "richText", formatter: item => `${number(item.data[0])} to ${number(item.data[1])} SOL: ${item.data[2]} replicates` },
    xAxis: {
      type: "value", name: "Mean SOL / attempt", nameLocation: "center", nameGap: 32, scale: true,
      axisLabel: { formatter: number, hideOverlap: true, showMaxLabel: false },
    },
    yAxis: { type: "value", name: "Replicates", minInterval: 1 },
    series: [{
      type: "custom",
      encode: { x: [0, 1], y: 2 },
      data,
      renderItem: (_params, item) => {
        const [left, top] = item.coord([item.value(0), item.value(2)]);
        const [right, bottom] = item.coord([item.value(1), 0]);
        return {
          type: "rect",
          shape: { x: left, y: top, width: Math.max(0, right - left - 1), height: bottom - top },
          style: { fill: "#5274bd" },
        };
      },
    }, {
      type: "scatter",
      data: marker ? [[observed, 0]] : [],
      symbolSize: 0,
      tooltip: { show: false },
      markLine: {
        symbol: "none",
        lineStyle: { color: "#a13d19", width: 2 },
        label: { formatter: "Strategy mean", position: "insideEndTop", color: "#832d10" },
        tooltip: { show: false },
        data: marker ? [{ xAxis: observed }] : [],
      },
    }],
  };
}

const charts = new Map();
const resizeCharts = new ResizeObserver(entries => {
  for (const { target } of entries) {
    charts.get(target)?.resize({ width: target.clientWidth, height: target.clientHeight });
  }
});

function drawChart(id, option) {
  const canvas = document.getElementById(id);
  const wrapper = canvas?.parentElement;
  if (!wrapper) return;
  if (!charts.has(wrapper)) {
    // A single canvas lets ECharts use the existing CSS layout under the strict style policy.
    charts.set(wrapper, echarts.init(canvas, null, {
      renderer: "canvas", width: wrapper.clientWidth, height: wrapper.clientHeight,
    }));
    resizeCharts.observe(wrapper);
  }
  charts.get(wrapper).setOption(option, { notMerge: true });
}

document.addEventListener("alpine:init", () => {
  Alpine.data("strategyLab", () => (window.placeboRegistration ?? (lab => lab))({
    cohorts: [],
    examples: [],
    limits: DEFAULT_LIMITS,
    schemaFields: [],
    cohortChoice: "seed",
    seed: 123,
    exampleChoice: "",
    specText: "",
    canonical: "",
    specHash: "",
    checkSequence: 0,
    checkTimer: null,
    checkController: null,
    checking: false,
    checkError: "",
    startupError: "",
    busy: false,
    loadingDemo: false,
    demoError: "",
    runError: "",
    result: null,
    ledger: null,
    tradeSequence: 0,
    tradeLoading: false,
    tradeError: "",
    journal: emptyJournal(),
    clearPending: false,
    importing: false,
    pendingImport: null,
    journalError: "",
    journalNotice: "",
    journalStorageWarning: "",
    journalHasUnsavedChanges: false,
    storedJournalHead: "none",

    async init() {
      this.refreshJournal();
      window.addEventListener("storage", event => {
        if (event.key === JOURNAL_KEY || event.key === null) this.refreshJournal();
      });
      const calls = await Promise.allSettled([api("/api/status"), api("/api/spec/examples"), api("/api/spec/schema")]);
      const [status, examples, schema] = calls;
      if (status.status === "fulfilled") {
        this.limits = status.value.limits;
        this.configureRegistration?.(status.value.wallet_registration);
        this.cohorts = status.value.cohorts.map(row => ({
          ...row,
          option: `${row.label === "real" ? "Real" : "Synthetic archive"} · ${row.pools_with_candles} pools · ${row.survivors} survivors / ${row.dead} dead · ${row.expires_at ? "expires " + utc(row.expires_at) : "no expiry"}`,
        }));
        this.cohortChoice = this.cohorts.find(row => row.label === "real")?.fingerprint ?? "seed";
      }
      if (examples.status === "fulfilled") {
        this.examples = examples.value.examples;
        if (!this.specText) {
          this.exampleChoice = (this.examples.find(row => row.file === "spike.json") ?? this.examples[0])?.file ?? "";
          this.chooseExample();
        }
      }
      if (schema.status === "fulfilled") this.schemaFields = schemaRows(schema.value.schema);
      if (calls.some(call => call.status === "rejected")) {
        this.startupError = "Some lab data could not be loaded. Reload to try again.";
      }
    },

    get usingSeed() { return this.cohortChoice === "seed"; },
    get cohortDetail() {
      if (this.usingSeed) return "Generated candles for repeatable experiments.";
      const row = this.cohorts.find(item => item.fingerprint === this.cohortChoice);
      return row ? `${utc(row.window_start)} → ${utc(row.window_end)} · ${row.no_trade_pools} no-trade pools` : "";
    },
    get cannotRun() { return this.journalLocked || !this.specText.trim(); },
    get cannotCheck() { return this.busy || this.checking || !this.specText.trim(); },
    get runButton() { return this.busy && !this.loadingDemo ? "Running…" : "Run strategy"; },
    get demoButton() { return this.loadingDemo ? "Loading demo…" : "Load recorded demo"; },
    get checkButton() { return this.checking ? "Checking…" : "Check"; },
    get checkNotice() { return this.specHash ? "Valid spec · " + short(this.specHash) : ""; },

    chooseExample() {
      const example = this.examples.find(row => row.file === this.exampleChoice);
      if (example) {
        this.specText = JSON.stringify(example.spec, null, 2);
        this.scheduleCheck();
      }
    },
    editSpec() {
      this.exampleChoice = "";
      this.scheduleCheck();
    },
    scheduleCheck() {
      clearTimeout(this.checkTimer);
      this.checkController?.abort();
      this.checkSequence += 1;
      this.checking = false;
      this.canonical = "";
      this.specHash = "";
      this.checkError = "";
      if (this.specText.trim()) this.checkTimer = setTimeout(() => this.check(), CHECK_DELAY_MS);
    },
    async check() {
      clearTimeout(this.checkTimer);
      this.checkController?.abort();
      const controller = new AbortController();
      this.checkController = controller;
      const sequence = ++this.checkSequence;
      this.checking = true;
      this.checkError = "";
      try {
        const data = await post("/api/spec/normalize", this.specText, controller.signal);
        if (sequence !== this.checkSequence) return;
        this.canonical = data.canonical_bytes;
        this.specHash = data.spec_sha256;
      } catch (error) {
        if (sequence === this.checkSequence && error.name !== "AbortError") {
          this.canonical = "";
          this.specHash = "";
          this.checkError = error.message;
        }
      } finally {
        if (sequence === this.checkSequence) this.checking = false;
      }
    },

    async run() {
      if (this.cannotRun) return;
      this.busy = true;
      this.runError = "";
      try {
        const seed = Number(this.seed);
        if (this.usingSeed && (this.seed === "" || !Number.isInteger(seed) || seed < 0 || seed >= 2 ** 32)) {
          throw new Error("Enter an integer synthetic seed between 0 and 4294967295.");
        }
        const cohort = this.usingSeed ? { synthetic_seed: seed } : { fingerprint: this.cohortChoice };
        const specText = this.specText;
        const data = await withJournalLock(async () => {
          const journal = this.journal;
          const storedHead = this.storedJournalHead;
          // Embed the untouched editor text so the server can detect duplicate keys.
          const body = `{"cohort":${compact(cohort)},"journal":${compact(journal)},"spec":${specText}}`;
          const evaluated = await post("/api/run", body);
          this.saveJournal(evaluated.journal_out, storedHead);
          return evaluated;
        });
        this.display(data);
        this.selectRegistrationSpec?.(data.spec_sha256);
        await this.loadTrades(0);
      } catch (error) {
        this.runError = error.message;
      } finally {
        this.busy = false;
      }
    },
    async loadDemo() {
      this.busy = true;
      this.loadingDemo = true;
      this.demoError = "";
      try {
        const data = await api("/api/demo/recorded");
        this.display(data);
      } catch (error) {
        this.demoError = error.message;
      } finally {
        this.loadingDemo = false;
        this.busy = false;
      }
    },
    display(data) {
      this.tradeSequence += 1;
      this.tradeLoading = false;
      this.tradeError = "";
      this.ledger = null;
      this.result = data;
      this.$nextTick(() => {
        drawChart("ladder-chart", waterfallOption(data.ladder.steps));
        drawChart("placebo-chart", histogramOption(data.placebo));
        document.getElementById("results")?.scrollIntoView({ block: "start" });
      });
    },

    get liveResult() { return Boolean(this.result?.trades && !this.result.recorded); },
    get isSynthetic() { return this.result?.label === "synthetic"; },
    get isReal() { return this.result?.label === "real"; },
    get credits() { return this.result?.attribution ?? []; },
    get resultClass() {
      return [this.isSynthetic && "synthetic-watermark", this.result?.recorded && "recorded-watermark"]
        .filter(Boolean).join(" ");
    },
    get resultLabel() { return this.isReal ? "Real cohort" : "Synthetic cohort"; },
    get resultName() { return this.result?.spec_name ?? "Unnamed strategy"; },
    get recordedStamp() { return "RECORDED DEMO · " + (this.result?.recorded_at ?? "date unavailable"); },
    get naivePercent() { return percent(this.result.ladder.steps[0].mean_fraction_of_notional, true); },
    get realisticPercent() { return percent(this.result.ladder.steps[2].mean_fraction_of_notional, true); },
    get naiveTone() { return tone(this.result.ladder.steps[0].mean_pnl_sol); },
    get realisticTone() { return tone(this.result.ladder.steps[2].mean_pnl_sol); },
    get rawP() { return number(this.result.placebo.p_value); },
    get adjustedP() { return number(this.result.placebo.adjusted_p_value); },
    get anchor() {
      const { journal_anchor, journal_anchor_reason } = this.result.provenance;
      return journal_anchor_reason ? `${journal_anchor} (${words(journal_anchor_reason)})` : journal_anchor;
    },
    get anchorNote() { return "Journal anchor: " + this.anchor; },
    get ladderSteps() {
      return this.result.ladder.steps.map((step, index, steps) => {
        const value = step.mean_pnl_sol;
        const fraction = step.mean_fraction_of_notional;
        const prior = steps[index - 1];
        const delta = index && finite(value) && finite(prior.mean_pnl_sol)
          ? ` · Δ ${signed(value - prior.mean_pnl_sol)} SOL (${finite(fraction) && finite(prior.mean_fraction_of_notional) ? percent(fraction - prior.mean_fraction_of_notional, true) : "—"})`
          : "";
        return {
          label: step.label,
          title: LABELS[step.label] ?? words(step.label),
          tone: tone(value),
          mean: `${signed(value)} SOL (${percent(fraction, true)})${delta}`,
          counts: `${step.attempts} attempts · ${step.filled} filled · ${step.censored} censored`,
          assumptions: (step.assumptions ?? []).map(item => `${item.key} = ${item.value} [${item.source}]`),
        };
      });
    },
    get runCounts() {
      const c = this.result.counts;
      return `${c.pools_with_candles} candle pools · ${c.survivors} survivors · ${c.pools_with_candles - c.survivors} dead · ${c.no_trade_pools} no-trade pools · ${c.unknown_snapshots ?? "unavailable"} unknown snapshots. ${c.decisions} decisions · ${c.attempts} attempts · ${c.filled} filled · ${c.unfilled} unfilled · ${c.slippage_rejected} slippage rejected · ${c.written_off} written off · ${c.censored} censored.`;
    },
    get costSensitivity() {
      const costs = this.result.ladder.cost_sensitivity;
      return `0× ${signed(costs.mean_at_zero)} · 1× ${signed(costs.mean_at_one)} · 2× ${signed(costs.mean_at_two)} SOL per attempt`;
    },
    get breakEven() {
      const costs = this.result.ladder.cost_sensitivity;
      const multiple = finite(costs.break_even_multiple) ? number(costs.break_even_multiple) + "×" : "—";
      return `Break-even cost multiple ${multiple} (${costs.break_even_status})`;
    },
    get histogramSummary() {
      const p = this.result.placebo;
      return `${p.replicates.toLocaleString("en-US")} replicates · Seed ${p.seed} · Strategy mean ${signed(p.t_obs)} SOL per attempt`;
    },
    get mde() {
      const p = this.result.placebo;
      if (!p.mde) return p.degenerate_null ? "Degenerate null" : "Undefined";
      const mde = p.mde;
      return `${number(mde.sol_per_attempt)} SOL (${percent(mde.fraction_of_notional)}) · Šidák ${number(mde.sidak_sol_per_attempt)} SOL (${percent(mde.sidak_fraction_of_notional)})`;
    },
    get placeboFlags() {
      const p = this.result.placebo;
      const fallback = Array.isArray(p.strata) ? p.strata.filter(row => row.used_fallback).length : p.strata.fallback_count;
      const strata = Array.isArray(p.strata) ? p.strata.length : p.strata.count;
      const flags = [
        `Collisions ${p.collisions} (${percent(p.collision_rate)})${p.collision_rate > 0.01 ? " · unreliable" : ""}`,
        `S17 later matching windows ${p.later_matching_attempts}/${p.n_attempts} attempts (${percent(p.later_matching_share)})`,
        `Full-population fallback in ${fallback} of ${strata} strata`,
      ];
      if (p.status && p.status !== "ok") flags.push(p.status);
      if (p.degenerate_null) flags.push("Degenerate null");
      if (p.adjusted_significance_unattainable) flags.push("Adjusted 5% significance unattainable at this Monte Carlo resolution");
      if (p.raw_significance_unattainable) flags.push("Raw 5% significance unattainable at this Monte Carlo resolution");
      return flags;
    },
    get fallbackStrata() {
      const strata = this.result.placebo.strata;
      const fallback = Array.isArray(strata) ? strata.filter(row => row.used_fallback) : strata.fallback_strata;
      const rows = fallback.slice(0, 50).map(row =>
        `Bucket ${row.launch_bucket}, age ${row.age} · ${row.population_size} pools · terciles ${row.tercile_sizes.join("/")} · later windows in ${row.later_matching_attempts}/${row.attempts} attempts`);
      if (strata.truncated || fallback.length > rows.length) rows.push("Showing the first 50 fallback strata.");
      return rows;
    },
    get hasFallbackStrata() { return this.fallbackStrata.length > 0; },
    get evidenceMetrics() {
      const e = this.result.evidence;
      const metric = (title, value, note = "") => ({ title, value, note });
      const sharpeNote = row => words(row.status) + (row.moments_unstable ? " · unstable moments" : "");
      return [
        metric("Placebo p", this.rawP),
        metric("Šidák-adjusted p", this.adjustedP, this.anchorNote),
        metric("Minimum detectable effect", this.mde),
        metric("PSR", number(e.psr.probability), sharpeNote(e.psr)),
        metric("DSR", number(e.dsr.probability), sharpeNote(e.dsr)),
        metric("PBO", e.n_trials >= 10 ? number(e.pbo.probability) : "—", words(e.pbo.status)),
        metric("Trials (N)", e.n_trials, e.n_recomputed + " recomputed"),
        metric("Effective trials (N_eff)", number(e.n_eff), words(e.n_eff_status)),
      ];
    },
    get evidenceNotes() {
      const e = this.result.evidence;
      const notes = [
        this.anchorNote,
        `Final partial bucket excluded from statistics: ${e.excluded_partial_bars} bars`,
      ];
      if (e.subset_estimate) notes.push(`N_eff and PBO are subset estimates (${e.covered_digests} covered digests, ${e.missing_digests} missing).`);
      if (e.pbo.qualification) notes.push(e.pbo.qualification);
      for (const path of Object.keys(this.result.non_finite ?? {})) notes.push(`${path}: undefined (non-finite)`);
      return notes;
    },

    async loadTrades(offset) {
      const url = this.result?.trades?.url;
      if (!url) return;
      const sequence = ++this.tradeSequence;
      this.tradeLoading = true;
      this.tradeError = "";
      try {
        const data = await api(`${url}?offset=${offset}&limit=${PAGE_SIZE}`);
        if (sequence === this.tradeSequence) this.ledger = data;
      } catch (error) {
        if (sequence === this.tradeSequence) this.tradeError = error.message;
      } finally {
        if (sequence === this.tradeSequence) this.tradeLoading = false;
      }
    },
    previousTrades() { return this.loadTrades(Math.max(0, this.ledger.offset - PAGE_SIZE)); },
    nextTrades() { return this.loadTrades(this.ledger.offset + PAGE_SIZE); },
    get noPrevious() { return this.tradeLoading || !this.ledger?.offset; },
    get noNext() { return this.tradeLoading || !this.ledger || this.ledger.offset + PAGE_SIZE >= this.ledger.total; },
    get tradeRange() {
      if (this.tradeLoading) return "Loading trades…";
      if (!this.ledger || !this.ledger.total) return "0 filled trades";
      const { offset, total, rows } = this.ledger;
      return `${offset + 1}–${offset + rows.length} of ${total}`;
    },
    get tradeRows() { return (this.ledger?.rows ?? []).map(tradeRow); },

    refreshJournal() {
      const stored = readStoredJournal();
      if (stored.status === "unavailable") {
        this.journalStorageWarning = JOURNAL_UNSAVED;
      } else if (stored.status === "invalid") {
        this.journalError = JOURNAL_INVALID;
      } else if (!this.journalHasUnsavedChanges || compact(stored.journal) === compact(this.journal)) {
        this.useStoredJournal(stored.journal);
      }
    },
    useStoredJournal(journal) {
      this.journal = journal;
      this.storedJournalHead = journalHead(journal);
      this.journalError = "";
      this.journalStorageWarning = "";
      this.journalHasUnsavedChanges = false;
    },
    saveJournal(journal, expectedStoredHead, repairInvalid = false) {
      // Compare against the last persisted head. After a failed write the submitted journal
      // can also contain newer entries that only exist in this tab.
      const stored = readStoredJournal();
      if (stored.status === "ok" && journalHead(stored.journal) !== expectedStoredHead) {
        this.useStoredJournal(stored.journal);
        throw new Error(JOURNAL_CONFLICT);
      }
      this.journal = journal;
      this.journalHasUnsavedChanges = true;
      if (stored.status === "unavailable" || (stored.status === "invalid" && !repairInvalid)) {
        if (stored.status === "invalid") this.journalError = JOURNAL_INVALID;
        this.journalStorageWarning = JOURNAL_UNSAVED;
        return;
      }
      try {
        localStorage.setItem(JOURNAL_KEY, compact(journal));
      } catch {
        this.journalStorageWarning = JOURNAL_UNSAVED;
        return;
      }
      this.useStoredJournal(journal);
    },
    chooseJournal() { document.getElementById("journal-file").click(); },
    async importJournal(event) {
      const file = event.target.files[0];
      event.target.value = "";
      if (!file) return;
      this.importing = true;
      this.journalError = "";
      this.journalNotice = "";
      try {
        if (file.size > this.limits.max_journal_bytes) throw new Error("Journal file exceeds 256 KiB.");
        const data = await post("/api/journal/validate", file);
        const storedHead = this.storedJournalHead;
        if (this.hasJournal) {
          this.pendingImport = { journal: data.journal_out, storedHead };
          this.journalNotice = "Replace the current journal with the imported file?";
        } else {
          await withJournalLock(() => this.applyImport(data.journal_out, storedHead));
        }
      } catch (error) {
        this.journalError = error.message;
      } finally {
        this.importing = false;
      }
    },
    applyImport(journal, storedHead) {
      this.saveJournal(journal, storedHead, true);
      this.journalNotice = "Journal imported.";
    },
    async confirmImport() {
      const pending = this.pendingImport;
      if (!pending || this.importing || this.busy) return;
      this.importing = true;
      this.journalNotice = "";
      try {
        await withJournalLock(() => this.applyImport(pending.journal, pending.storedHead));
      } catch (error) {
        this.journalError = error.message;
      } finally {
        this.pendingImport = null;
        this.importing = false;
      }
    },
    cancelImport() {
      this.pendingImport = null;
      this.journalNotice = "";
    },
    exportJournal() {
      const url = URL.createObjectURL(new Blob([compact(this.journal)], { type: "application/json" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = "placebo-journal.json";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    },
    requestClear() { this.clearPending = true; },
    cancelClear() { this.clearPending = false; },
    async clearJournal() {
      const storedHead = this.storedJournalHead;
      this.importing = true;
      this.journalNotice = "";
      try {
        await withJournalLock(() => this.saveJournal(emptyJournal(), storedHead, true));
        this.journalNotice = "Journal cleared.";
      } catch (error) {
        this.journalError = error.message;
      } finally {
        this.clearPending = false;
        this.importing = false;
      }
    },
    get showClear() { return !this.clearPending; },
    prepareRegistration(body) {
      return post("/api/registry/payload", compact(body), AbortSignal.timeout(45_000));
    },
    get journalLocked() { return this.busy || this.importing || this.registrationBusy || Boolean(this.pendingImport); },
    get hasJournal() { return this.journal.entries.length > 0; },
    get journalHead() { return journalHead(this.journal); },
    get journalSummary() {
      const entries = this.journal.entries;
      const noun = entries.length === 1 ? "entry" : "entries";
      return `${entries.length} ${noun} · N = ${new Set(entries.map(row => row.spec_sha256)).size}`;
    },
    get journalRows() {
      return this.journal.entries.map(row => ({
        seq: row.seq, spec: short(row.spec_sha256), status: words(row.status),
        cohort: short(row.cohort_fingerprint), hash: short(row.entry_hash),
      }));
    },
    get journalWarning() {
      const { max_journal_entries: entries, max_journal_bytes: bytes } = this.limits;
      const length = compact(this.journal).length;
      return this.journal.entries.length >= entries * 0.9 || length >= bytes * 0.9
        ? `Journal nearing its limits: ${this.journal.entries.length}/${entries} entries and ${length.toLocaleString("en-US")}/${bytes.toLocaleString("en-US")} bytes. Export a copy before clearing.`
        : "";
    },

    get provenanceRows() {
      if (!this.result) return [];
      const p = this.result.provenance;
      const rows = [
        ["Run ID", p.run_id],
        ["Spec SHA-256", p.spec_sha256],
        ["Cohort fingerprint", p.cohort_fingerprint],
        ["Evaluation fingerprint", p.evaluation_fingerprint],
        ["Git SHA", `${p.git_sha} (${p.dirty ? "dirty" : "clean"} worktree)`],
        ["Source SHA-256", p.source_sha256],
        ["Fetched at", utc(p.fetched_at)],
        ["Expires at", utc(p.expires_at)],
        ["CoinGecko calls this run", p.coingecko_calls],
        ["CoinGecko endpoints", p.coingecko_endpoints.join(", ") || "none recorded"],
        ["Endpoint history", p.coingecko_endpoints_complete ? "complete" : "incomplete"],
        ["CoinGecko dispatched endpoints", p.coingecko_dispatched_endpoints.join(", ") || "none recorded"],
        ["Journal anchor", this.anchor],
        ["Submitted head", p.submitted_journal_head?.entry_hash ?? "none"],
        ["Resulting head", p.journal_head?.entry_hash ?? "none"],
        ...Object.entries(p.semantics),
      ];
      return rows.map(([label, value]) => ({ label, value }));
    },
  }));
});
