import { searchSummary } from "./search-data.js";
import { api, count, deadPools, observedTail, percent, placeboReliability, probability, short, tone, verdictStats } from "./ui.js";

export function landingPage() {
  return {
    demo: null,
    search: null,
    demoStatus: "Loading recorded result…",
    searchStatus: "Loading search results…",

    get searchTitle() {
      return this.search ? `We searched ${this.search.total} variants of our own strategies.` : "We searched our own strategies.";
    },

    async init() {
      await Promise.all([this.loadDemo(), this.loadSearch()]);
    },

    async loadDemo() {
      try {
        const run = await api("/api/demo/recorded");
        const { counts, provenance, placebo } = run;
        const [naive, withDead, realistic] = run.ladder.steps.map(step => step.mean_fraction_of_notional);
        this.demo = {
          naive: percent(naive, true), withDead: percent(withDead, true), realistic: percent(realistic, true),
          realisticTone: tone(realistic),
          pValue: placebo.p_value,
          tail: percent(observedTail(placebo.p_value, placebo.replicates), false, 2), replicates: count(placebo.replicates),
          reliability: placeboReliability(placebo.status, placebo.collision_rate),
          attempts: count(counts.attempts), pools: count(counts.pools_with_candles), dead: count(deadPools(counts)),
          name: run.spec_name ?? "Unnamed strategy", runId: short(provenance.run_id), cohort: short(provenance.cohort_fingerprint),
          verdict: run.verdict.text, synthetic: run.label === "synthetic",
          verdictStats: verdictStats(placebo.p_value, placebo.adjusted_p_value, placebo.n_trials),
        };
      } catch {
        this.demoStatus = "Recorded result unavailable.";
      }
    },

    async loadSearch() {
      try {
        const summary = searchSummary(await api("/api/search/batch-2"));
        this.search = { ...summary, raw: probability(summary.best?.p_value, 2),
          adjusted: probability(summary.best?.adjusted_p_value, 2) };
      } catch {
        this.searchStatus = "Search results unavailable.";
      }
    },
  };
}

if (typeof document !== "undefined") {
  document.addEventListener("alpine:init", () => Alpine.data("landingPage", landingPage));
  await import("./vendor/alpine-csp/alpine.min.js");
}
