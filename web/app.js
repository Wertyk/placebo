import { drawLabCharts } from "./lab-charts.js";
import { registrationFields } from "./registration.js";
import { walletAudit } from "./wallet-audit.js";
import { validAccount } from "./registry-core.js";
import { api, count, deadPools, finite, number, percent, probability, short, signed, tone, utc, verdictStats } from "./ui.js";

const JOURNAL_KEY = "placebo.journal.v1";
const JOURNAL_UNSAVED = "Not saved in this browser — export the journal";
const JOURNAL_INVALID = "The stored journal is invalid. Import a valid journal or clear it.";
const JOURNAL_CONFLICT = "The journal changed in another tab. Export this tab’s journal or choose the saved version.";
const JOURNAL_ENTRY_STRINGS = ["prev_hash", "spec_sha256", "status", "cohort_fingerprint", "semantics_hash", "entry_hash"];
const PAGE_SIZE = 50;
const CHECK_DELAY_MS = 450;
const DEFAULT_LIMITS = { max_journal_entries: 512, max_journal_bytes: 256 * 1024 };
const LABELS = {
  naive_survivors: "Naive survivors",
  with_dead_pools: "Add dead pools",
  realistic_execution: "Real execution",
};

function executionCheckAssumption(report, run) {
  const metric = "Bar-open prediction error against the first in-bar buy, amounts verified on-chain";
  const unverified = "No samples verified on-chain for this window";
  if (!report?.available) {
    return `${metric}. ${unverified}`;
  }
  const { provenance, summary } = report;
  const runId = short(provenance.run_id);
  const matchingRun = run?.cohort_fingerprint === provenance.cohort_fingerprint &&
    run?.spec_sha256 === provenance.spec_sha256 && run?.source_sha256 === provenance.source_sha256;
  const source = matchingRun
    ? `Run ${runId}`
    : `Measured on run ${runId} (cohort ${short(provenance.cohort_fingerprint)}). Metric not verified for this window`;
  const bases = [
    ["Gross basis", summary.gross_price_error_bp],
    ["Curve basis", summary.curve_price_error_bp],
  ];
  const results = summary.n_verified
    ? bases.map(([basis, stats]) =>
      `${basis} median |error| ${number(stats.median_abs_bp)} bp, P90 ${number(stats.p90_abs_bp)} bp, bias ${signed(stats.bias_bp)} bp`)
    : [summary.message ?? unverified];
  return [
    source,
    metric,
    ...results,
    summary.denominator,
    `${count(summary.n_no_tape)} without a buy, ${count(summary.n_ambiguous)} ambiguous, ${count(summary.n_incomplete)} incomplete tape reads`,
    `${count(summary.n_unreadable)} unreadable, ${count(summary.n_undecodable)} undecodable, ${count(summary.n_token_mismatch)} tape token mismatches, ${count(summary.n_rpc_budget_exhausted)} skipped at the RPC limit`,
    "Model-accepted fills, including entries later written off, are sorted by pool and fill bar and sampled without replacement using the seed",
    "Gross basis includes modeled versus actual pool fees. Curve basis matches the actual curve input",
    "Trades between the bar open and the first buy, including sells, contribute to the error",
  ].join(". ");
}

function words(value) {
  return typeof value === "string" ? value.replaceAll("_", " ") : "—";
}

function compact(value) {
  // Byte-for-byte ASCII escaping for the journal size limit applied by the server.
  return JSON.stringify(value).replace(/[^\x00-\x7f]/g, character =>
    "\\u" + character.charCodeAt(0).toString(16).padStart(4, "0"));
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

function tradeRow(row, notional, real) {
  const pool = row.pool_id;
  const entryTotal = row.entry_fee_sol + row.entry_base_fee_sol + row.entry_priority_fee_sol;
  const exitTotal = row.exit_fee_sol + row.exit_base_fee_sol + row.exit_priority_fee_sol;
  return {
    key: pool + "/" + row.entry_fill_time,
    pool,
    shortPool: short(pool),
    linkPool: real && validAccount(pool) ? pool : "",
    entry: utc(row.entry_fill_time),
    exit: utc(row.exit_fill_time),
    outcome: row.outcome === "time" ? "time exit" : words(row.outcome),
    outcomeTone: row.outcome === "take_profit" ? "step-pass" :
      row.outcome === "time" ? "step-unknown" : "step-fail",
    netReturn: percent(notional ? row.net_pnl_sol / notional : null, true),
    prices: `${number(row.entry_price)} → ${number(row.exit_price)} SOL/token`,
    tokens: number(row.tokens),
    feeTotal: number(entryTotal + exitTotal),
    fees: `Entry ${number(entryTotal)} (pool ${number(row.entry_fee_sol)}, base ${number(row.entry_base_fee_sol)}, priority ${number(row.entry_priority_fee_sol)}); exit ${number(exitTotal)} (pool ${number(row.exit_fee_sol)}, base ${number(row.exit_base_fee_sol)}, priority ${number(row.exit_priority_fee_sol)}).`,
    tone: tone(row.net_pnl_sol),
    pnl: signed(row.net_pnl_sol),
  };
}

export function strategyLab() {
  const lab = {
    cohorts: [],
    examples: [],
    limits: DEFAULT_LIMITS,
    schemaFields: [],
    cohortChoice: "seed",
    cohortStatusLoaded: false,
    cohortRefresh: null,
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
    executionCheck: null,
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
    journalConflict: false,
    storedJournalHead: "none",

    async init() {
      void this.loadDemo(false);
      void this.loadExecutionCheck();
      this.refreshJournal();
      window.addEventListener("storage", event => {
        if (event.key === JOURNAL_KEY || event.key === null) this.refreshJournal();
      });
      const calls = await Promise.allSettled([api("/api/status"), api("/api/spec/examples"), api("/api/spec/schema")]);
      const [status, examples, schema] = calls;
      if (status.status === "fulfilled") {
        this.limits = status.value.limits;
        const walletStatus = status.value.wallet_registration === false
          ? { enabled: false, reason: status.value.wallet_registration_reason }
          : status.value.wallet_registration;
        this.configureRegistration?.(walletStatus);
        this.cohorts = status.value.cohorts.map(row => {
          const dead = row.dead == null ? "dead count unknown" : `${count(row.dead)} dead`;
          const expiry = row.expires_at ? `expires ${utc(row.expires_at)}` : "no expiry";
          return { ...row,
            option: `${row.label === "real" ? "Real" : "Synthetic archive"} · ${count(row.pools_with_candles)} pools · ${count(row.survivors)} survivors / ${dead} · ${expiry}`,
          };
        });
        this.cohortChoice = this.cohorts.find(row => row.label === "real")?.fingerprint ?? "seed";
        this.cohortRefresh = status.value.cohort_refresh;
        this.cohortStatusLoaded = true;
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

    async loadExecutionCheck() {
      this.executionCheck = await api("/api/execution-check", { signal: AbortSignal.timeout(10_000) }).catch(() => null);
    },

    get usingSeed() { return this.cohortChoice === "seed"; },
    get dailyCohortMessage() {
      if (!this.cohortStatusLoaded || this.cohorts.some(row => row.label === "real")) return "";
      if (this.cohortRefresh?.status === "building") {
        const started = new Date(this.cohortRefresh.updated_at * 1000).toISOString().slice(11, 16);
        return `The daily cohort is being built (started ${started} UTC).`;
      }
      return "No daily cohort is available yet.";
    },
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
    get checkNotice() { return this.specHash ? "Schema v1 valid · " + short(this.specHash) : ""; },

    get examplePills() {
      return this.examples.map(example => ({ ...example, selected: example.file === this.exampleChoice }));
    },
    selectExample(file) {
      this.exampleChoice = file;
      this.chooseExample();
    },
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
    async loadDemo(scroll = true) {
      if (this.busy) return;
      this.busy = true;
      this.loadingDemo = true;
      this.demoError = "";
      try {
        const data = await api("/api/demo/recorded", { signal: AbortSignal.timeout(10_000) });
        this.display(data, scroll);
      } catch (error) {
        this.demoError = error.message;
      } finally {
        this.loadingDemo = false;
        this.busy = false;
      }
    },
    display(data, scroll = true) {
      this.tradeSequence += 1;
      this.tradeLoading = false;
      this.tradeError = "";
      this.ledger = null;
      this.result = data;
      this.$nextTick(() => {
        drawLabCharts(data);
        if (scroll) document.getElementById("results")?.scrollIntoView({ block: "start" });
        document.fonts.ready.then(() => {
          if (this.result?.provenance.run_id === data.provenance.run_id) drawLabCharts(data);
        });
      });
    },

    get showRecordedTradeNotice() { return Boolean(this.result?.recorded); },
    get liveResult() { return Boolean(this.result?.trades && !this.result.recorded); },
    get isSynthetic() { return this.result?.label === "synthetic"; },
    get isReal() { return this.result?.label === "real"; },
    get resultClass() {
      return [this.isSynthetic && "synthetic-watermark", this.result?.recorded && "recorded-watermark"]
        .filter(Boolean).join(" ");
    },
    get resultLabel() { return this.isReal ? "Real cohort" : "Synthetic cohort"; },
    get resultName() { return this.result?.spec_name ?? "Unnamed strategy"; },
    get verdictStats() {
      const { p_value, adjusted_p_value, n_trials } = this.result.placebo;
      return verdictStats(p_value, adjusted_p_value, n_trials);
    },
    get runHeader() {
      const p = this.result.provenance;
      return `SPEC ${short(this.result.spec_sha256)} · RUN ${short(p.run_id)} · B = ${count(this.result.placebo.replicates)}`;
    },
    get cohortHeader() {
      return `${this.resultLabel} ${short(this.result.provenance.cohort_fingerprint)} · ${count(this.result.counts.pools_with_candles)} candle pools`;
    },
    get detectableEdge() {
      return percent(this.result.placebo.mde?.sidak_fraction_of_notional);
    },
    get markerLabel() {
      const observed = this.result.placebo.t_obs;
      return finite(observed) ? `Strategy mean ${signed(observed)} SOL / attempt` : "";
    },
    get notionalSol() {
      const lamports = this.result?.ladder.steps[2].assumptions.find(row => row.key === "notional_lamports")?.value;
      return finite(lamports) && lamports > 0 ? lamports / 1e9 : null;
    },
    get ladderUnits() {
      return this.notionalSol ? `Mean net return per attempt · % of a ${number(this.notionalSol)} SOL stake`
        : "Mean net return per attempt · % of stake";
    },
    get recordedStamp() { return "RECORDED DEMO · " + utc(this.result?.recorded_at); },
    get realisticPercent() { return percent(this.result.ladder.steps[2].mean_fraction_of_notional, true); },
    get realisticTone() { return tone(this.result.ladder.steps[2].mean_pnl_sol); },
    get anchor() {
      const { journal_anchor, journal_anchor_reason } = this.result.provenance;
      return journal_anchor_reason ? `${journal_anchor} (${words(journal_anchor_reason)})` : journal_anchor;
    },
    get anchorNote() { return "Journal anchor: " + this.anchor; },
    get showExecutionAttribution() { return this.isReal || Boolean(this.executionCheck?.summary?.n_verified); },
    get ladderSteps() {
      return this.result.ladder.steps.map((step, index, steps) => {
        const value = step.mean_pnl_sol;
        const fraction = step.mean_fraction_of_notional;
        const prior = steps[index - 1];
        const delta = index && finite(value) && finite(prior.mean_pnl_sol)
          ? ` · Δ ${signed(value - prior.mean_pnl_sol)} SOL (${finite(fraction) && finite(prior.mean_fraction_of_notional) ? percent(fraction - prior.mean_fraction_of_notional, true) : "—"})`
          : "";
        const assumptions = step.assumptions ?? [];
        const execution = Object.fromEntries(assumptions.map(item => [item.key, item.value]));
        const assumptionLines = assumptions.map(item => `${item.key} = ${item.value} [${item.source}]`);
        if (step.label === "realistic_execution") {
          assumptionLines.push(executionCheckAssumption(this.executionCheck, this.result.provenance));
        }
        const notes = {
          naive_survivors: "Survivor snapshot only. Free fills at decision and exit closes.",
          with_dead_pools: "Includes dead pools and keeps the free-fill model.",
          realistic_execution: [
            `${count(execution.latency_bars)}-bar latency`,
            `${percent(finite(execution.pool_fee_bp) ? execution.pool_fee_bp / 10_000 : null, false, 2)} pool fee`,
            `${percent(finite(execution.max_entry_slippage_bp) ? execution.max_entry_slippage_bp / 10_000 : null)} entry slippage cap`,
          ].join(" · "),
        };
        return {
          label: step.label,
          title: LABELS[step.label] ?? words(step.label),
          tone: tone(value),
          mean: `${signed(value)} SOL (${percent(fraction, true)})${delta}`,
          counts: `${count(step.attempts)} attempts · ${count(step.filled)} filled · ${count(step.censored)} censored`,
          note: notes[step.label],
          assumptions: assumptionLines,
        };
      });
    },
    get runCounts() {
      const c = this.result.counts;
      return `${count(c.pools_with_candles)} candle pools · ${count(c.survivors)} survivors · ${count(deadPools(c))} dead · ${count(c.no_trade_pools)} no-trade pools · ${count(c.unknown_snapshots)} unknown snapshots.`;
    },
    get executionFunnel() {
      const c = this.result.counts;
      return [
        ["Decisions", c.decisions], ["Attempts", c.attempts], ["Filled", c.filled],
        ["Slippage rejected", c.slippage_rejected], ["Unfilled", c.unfilled],
        ["Written off (of filled)", c.written_off], ["Censored", c.censored],
      ].map(([label, total]) => ({ label, total: count(total) }));
    },
    get costBars() {
      const costs = this.result.ladder.cost_sensitivity;
      const means = [costs.mean_at_zero, costs.mean_at_one, costs.mean_at_two];
      const maximum = Math.max(0, ...means.filter(finite).map(Math.abs)) || 1;
      return means.map((mean, index) => {
        const label = `${index}× cost`;
        const value = this.notionalSol && finite(mean) ? percent(mean / this.notionalSol, true) : `${signed(mean)} SOL`;
        return { label, value, magnitude: finite(mean) ? Math.abs(mean) / maximum : null, tone: tone(mean) };
      });
    },
    get breakEven() {
      const costs = this.result.ladder.cost_sensitivity;
      const multiple = finite(costs.break_even_multiple) ? number(costs.break_even_multiple) + "×" : "—";
      return `Break-even cost multiple ${multiple} (${costs.break_even_status})`;
    },
    get histogramSummary() {
      const p = this.result.placebo;
      return `${count(p.replicates)} replays · Seed ${p.seed}`;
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
        metric("Probabilistic Sharpe (PSR)", probability(e.psr.probability, 6), sharpeNote(e.psr)),
        metric(`Deflated Sharpe (DSR) · N = ${count(e.n_trials)}`, probability(e.dsr.probability, 6), sharpeNote(e.dsr)),
        { ...metric(`Sharpe · ${count(e.moments.n_periods)} periods`, signed(e.moments.sharpe, 2)), tone: tone(e.moments.sharpe) },
        metric("Overfitting (PBO)", e.n_trials >= 10 ? number(e.pbo.probability) : "—", words(e.pbo.status)),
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
        if (sequence === this.tradeSequence) {
          this.ledger = null;
          this.tradeError = error.message;
        }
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
      if (!this.ledger) {
        const filled = this.result?.counts?.filled;
        return filled == null ? "Trade rows unavailable" : `${count(filled)} filled trades · rows unavailable`;
      }
      if (!this.ledger.total) return "0 filled trades";
      const { offset, total, rows } = this.ledger;
      return `${offset + 1}–${offset + rows.length} of ${total}`;
    },
    get tradeRows() { return (this.ledger?.rows ?? []).map(row => tradeRow(row, this.notionalSol, this.isReal)); },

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
      this.journalConflict = false;
    },
    saveJournal(journal, expectedStoredHead, repairInvalid = false) {
      // Compare against the last persisted head. After a failed write the submitted journal
      // can also contain newer entries that only exist in this tab.
      const stored = readStoredJournal();
      if (stored.status === "ok" && journalHead(stored.journal) !== expectedStoredHead) {
        if (!repairInvalid) this.journal = journal;
        this.journalHasUnsavedChanges = true;
        this.journalConflict = true;
        this.journalStorageWarning = JOURNAL_UNSAVED;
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
    resolveJournalConflict() {
      if (!this.journalConflict || this.journalLocked) return;
      const stored = readStoredJournal();
      if (stored.status !== "ok") {
        this.journalError = "The saved journal is unavailable. Export this tab’s journal to keep it.";
        return;
      }
      this.useStoredJournal(stored.journal);
      this.runError = "";
      this.journalNotice = "Using the saved journal.";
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
    get journalOperationBusy() { return this.busy || this.importing || Boolean(this.pendingImport); },
    get journalLocked() { return this.journalOperationBusy || this.registrationBusy; },
    journalChangedSince(journal) {
      if (journal !== this.journal) return true;
      const stored = readStoredJournal();
      return stored.status === "ok" && journalHead(stored.journal) !== this.storedJournalHead;
    },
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
  };
  return Object.defineProperties(lab, Object.getOwnPropertyDescriptors(registrationFields()));
}

if (typeof document !== "undefined") {
  document.addEventListener("alpine:init", () => {
    Alpine.data("strategyLab", strategyLab);
    Alpine.data("walletAudit", walletAudit);
  });
  await import("./vendor/alpine-csp/alpine.min.js");
}
