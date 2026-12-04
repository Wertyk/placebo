import { drawWalletHistogram } from "./lab-charts.js";
import { api, count, number, percent, probability, utc } from "./ui.js";

const endpoint = "/api/wallet-audit";
const pollInterval = 1500;
const maxBackoff = 30000;
const jobLifetime = 3600000;
const isTransient = error => error?.transient || [408, 429].includes(error?.status) ||
  error?.status >= 500 || ["TypeError", "SyntaxError"].includes(error?.name);

function probabilities({ p_value, adjusted_p_value, k }) {
  return `p ${probability(p_value)} · pₖ ${probability(adjusted_p_value)} · K ${count(k)}`;
}
const labels = {
  submitting: "Submitting wallet audit…",
  queued: "Queued for a wallet audit.",
  running: "Reading wallet trades and running the placebo…",
  done: "Wallet audit complete.",
  failed: "Wallet audit failed.",
  refused: "Wallet audit refused.",
};

export function walletAudit({
  request = api, wait = delay => new Promise(resolve => setTimeout(resolve, delay)), draw = drawWalletHistogram,
} = {}) {
  return {
    address: "",
    k: "1",
    busy: false,
    status: "",
    error: "",
    result: null,
    jobId: null,
    get statusText() { return labels[this.status] ?? ""; },
    get probabilities() {
      return probabilities(this.result.statistics);
    },
    get cutoffSummary() {
      const evidence = this.result.settled_evidence;
      return `${percent(evidence.t_obs, true)} mean · ${probabilities(this.result.settled_statistics)} · ` +
        `${count(evidence.used)} lots used`;
    },
    get coverageText() {
      const c = this.result.coverage;
      return `${percent(c.share)} of SOL volume · ${count(c.cohort_swaps)} of ${count(c.total_swaps)} WSOL swaps`;
    },
    get coverageVolume() {
      const { cohort_sol, total_sol } = this.result.coverage;
      return `${number(cohort_sol)} of ${number(total_sol)} SOL in cohort pools`;
    },
    get roundCounts() {
      const e = this.result.evidence;
      return `${count(e.used)} used · ${count(this.result.censored)} censored · ${count(e.excluded)} excluded`;
    },
    get attemptDetails() {
      const e = this.result.evidence;
      return `${count(e.slippage_rejected)} rejected and ${count(e.unfilled)} unfilled at zero return · ` +
        `${count(this.result.unmatched_sells)} sells with unmatched tokens · ` +
        `${count(this.result.ambiguous_matches)} order-dependent lots excluded · ` +
        `${count(this.result.swaps_without_bars)} cohort swaps without bars`;
    },
    get observedReturn() { return percent(this.result.evidence.t_obs, true); },
    get percentileText() {
      return `${percent(this.result.evidence.percentile)} of placebo means were below the wallet’s mean.`;
    },
    get reliability() {
      const e = this.result.evidence;
      return e.status ? `${e.status} · ${percent(e.small_group_share)} of used buy lots` : "";
    },
    get executionText() {
      const e = this.result.evidence;
      const stats = e.execution_quality;
      return stats ? `Median ${number(stats.median_abs_bp)} bp · P90 ${number(stats.p90_abs_bp)} bp · ` +
        `${count(e.execution_samples)} buy lots` : e.execution_status;
    },
    get cohortWindow() {
      return `${utc(this.result.cohort_start_unix)} to ${utc(this.result.cohort_end_unix)}`;
    },
    get incompleteText() { return this.result.incomplete_reasons.join(" "); },
    async runAudit() {
      if (this.busy) return;
      this.error = "";
      this.result = null;
      const address = this.address.trim();
      const k = Number(this.k);
      if (!/^[1-9A-HJ-NP-Za-km-z]{32,44}$/.test(address) || !Number.isSafeInteger(k) || k < 1) {
        this.status = "refused";
        this.error = "Enter a Solana address and a whole number for K of at least 1.";
        return;
      }
      this.busy = true;
      this.status = "submitting";
      this.jobId = null;
      try {
        const { id } = await request(endpoint, {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ address, k }),
        });
        this.jobId = id;
        this.status = "queued";
        const jobUrl = `${endpoint}/${encodeURIComponent(this.jobId)}`;
        const deadline = Date.now() + jobLifetime;
        let backoff = pollInterval;
        let delay = pollInterval;
        while (this.status === "queued" || this.status === "running") {
          const left = deadline - Date.now();
          if (left <= 0) throw new Error("Wallet audit job expired.");
          await wait(Math.min(delay, left));
          if (Date.now() >= deadline) throw new Error("Wallet audit job expired.");
          let job;
          try {
            job = await request(jobUrl);
          } catch (error) {
            if (!isTransient(error)) throw error;
            backoff = Math.min(2 * backoff, maxBackoff);
            delay = Math.max(backoff, error.retryAfterMs ?? 0);
            continue;
          }
          backoff = delay = pollInterval;
          this.status = job.status;
          if (job.status === "done") {
            this.result = job.result;
            this.$nextTick(() => draw(job.result.evidence));
          } else if (job.status === "failed" || job.status === "refused") {
            this.error = job.detail;
          }
        }
      } catch (error) {
        this.status = this.jobId ? "failed" : "refused";
        this.error = error instanceof Error ? error.message : String(error?.message ?? error);
      } finally {
        this.busy = false;
      }
    },
  };
}
