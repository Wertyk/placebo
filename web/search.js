import { batchRegistration, searchGrid, searchSummary } from "./search-data.js";
import { api, count, short, utc, verdictStats } from "./ui.js";

export function searchPage() {
  return {
    batch: null,
    searchStatus: "Loading search results…",
    registryStatus: "Checking the registry…",
    registration: null,

    async init() {
      const search = this.loadSearch();
      await Promise.all([search, this.loadRegistration(search)]);
    },

    async loadSearch() {
      try {
        const batch = await api("/api/search/batch-2");
        const summary = searchSummary(batch);
        const { families, exits, winner, discovery } = searchGrid(batch, summary.best);
        const stillLuck = batch.selected?.verdict_status === "indistinguishable_from_luck";
        this.batch = {
          ...summary, families, exits, winner, discovery, selectionRule: batch.selection_rule,
          cohort: short(batch.cohort_fingerprint), replicates: count(batch.replicates), journal: short(batch.journal_head),
          winnerLabel: winner?.label ?? "No eligible winner",
          headlineVerdict: winner ? "Search complete." : "No eligible winner.",
          verdict: batch.selected_verdict?.text ?? "",
          verdictStats: winner ? verdictStats(batch.selected.p_value, batch.selected.adjusted_p_value, batch.n_trials) : "",
          headlineTone: stillLuck ? "signal" : "",
          discoveryTitle: !summary.reliability && summary.best?.p_value <= 0.05 && summary.best?.adjusted_p_value > 0.05
            ? "The discovery that wasn’t" : "Lowest raw p-value",
          migrationWindow: `${utc(batch.cohort_window.migration_start_unix)} → ${utc(batch.cohort_window.migration_end_unix)}`,
        };
        return batch;
      } catch {
        this.searchStatus = "Search results unavailable.";
        return null;
      }
    },

    async loadRegistration(search) {
      try {
        const index = await api("/api/registry");
        this.registration = batchRegistration(index, await search);
        this.registryStatus = "";
      } catch {
        this.registration = null;
        this.registryStatus = "Registry index unavailable.";
      }
    },
  };
}

if (typeof document !== "undefined") {
  document.addEventListener("alpine:init", () => Alpine.data("searchPage", searchPage));
  await import("./vendor/alpine-csp/alpine.min.js");
}
