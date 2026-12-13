import { BUNDLE_KEY, HEX, REGISTRY, checkDetailBytes, downloadBundle, readBundles, removeBundle, revealBundle, sha256Hex,
  validAccount, validSignature } from "./registry-core.js";
import { count, percent, placeboReliability, probability, short, utc } from "./ui.js";

const API = "/api/registry";
const MAX_BUNDLE_BYTES = 2 * 1024 * 1024;
const S15_STEPS = ["onchain_memo", "payload_hash", "spec_preimages", "journal", "semantics", "canonicalizer", "before_t_end"];
async function request(path, data) {
  const options = { cache: "no-store", signal: AbortSignal.timeout(45_000) };
  if (data !== undefined) {
    Object.assign(options, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
    });
  }
  const response = await fetch(API + path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Registry request failed.");
  return result;
}

function badge(record, stored) {
  if (record.authority_unverified) return "Authority unverified";
  if (record.duplicate_of) return "Duplicate";
  if (record.published?.verification === "verified") return `${record.published.batch} · verified`;
  if (record.published) return "Official verification failed";
  if (!stored) return "Payload not published";
  return validSignature(record.signature) && stored.bundle.signature === record.signature
    ? "Yours · saved bundle" : "Bundle saved locally";
}

export function forwardResultView(result, verified, evaluatorCode) {
  if (!verified || !result) return null;
  const provisional = result.status === "provisional";
  const trials = count(result.n_trials);
  const excluded = result.cohort?.coingecko_unindexed_pool_count ?? 0;
  const census = excluded ? result.cohort.pools_with_candles + result.cohort.no_trade_pools + excluded : 0;
  return {
    badge: provisional ? "Provisional" : "Final",
    provisional,
    reportDate: utc(result.report_at),
    exclusion: excluded
      ? `Excluded ${count(excluded)} of ${count(census)} migrations: not indexed by CoinGecko (deviation from SEMANTICS_v1 S2)`
      : "",
    excludedPoolIds: excluded ? result.cohort.coingecko_unindexed_pool_ids.join(", ") : "",
    evaluator: evaluatorCode === "verified"
      ? `Evaluator code: verified at ${result.provenance.git_sha}`
      : "Evaluator code is self-reported because the evaluator or cohort builder commit is unavailable on this server",
    rows: result.specs.map(row => {
      const warnings = [];
      const counts = row.counts;
      if (counts?.attempts === 0 && counts.decisions > 0) {
        warnings.push(`All ${count(counts.decisions)} decisions are still open at the cutoff (censored)`);
      }
      if (row.fallback_attempts) warnings.push(`Fallback: ${count(row.fallback_attempts)} attempts`);
      if (row.low_trades) warnings.push("Fewer than 30 uncensored attempts");
      if (row.unreliable) warnings.push(placeboReliability("unreliable: strata too small", row.collision_rate));
      if (row.status === "no_trades") warnings.push("No trades");
      if (row.status === "no_signal") warnings.push("No signal");
      if (row.status === "failed") warnings.push(row.reason ? `Failed · ${row.reason}` : "Failed");
      return {
        key: row.spec_sha256,
        name: row.name || short(row.spec_sha256),
        decisions: count(counts?.decisions),
        attempts: count(counts?.attempts),
        censored: count(counts?.censored),
        mean: percent(row.realistic_mean_net_return, true),
        p: probability(row.p_value, 5),
        adjustedP: `${probability(row.adjusted_p_value, 5)} · ${trials}`,
        mde: percent(row.sidak_fraction_of_notional),
        warnings: warnings.join(" · ") || "—",
        verdict: provisional ? "" : row.verdict?.text ?? "",
      };
    }),
  };
}

export function registryPage() {
  let selection = 0;
  let bundleRead = 0;
  let downloaded;
  return {
    registryAddress: REGISTRY,
    index: null,
    loading: false,
    indexError: "",
    detail: null,
    detailLoading: false,
    detailError: "",
    selectedHash: "",
    stored: [],
    removalHash: "",
    removalDownloaded: false,
    removalBusy: false,
    importError: "",

    async init() {
      window.addEventListener("storage", event => {
        if (event.key === BUNDLE_KEY || event.key === null) void this.loadBundles();
      });
      await Promise.all([this.loadBundles(), this.refresh()]);
      const hash = new URLSearchParams(location.search).get("hash");
      if (hash && !this.selectedHash) await this.openRecord(hash);
    },

    async refresh() {
      if (this.loading) return;
      this.loading = true;
      this.indexError = "";
      try {
        this.index = await request("");
      } catch (error) {
        this.index = null;
        this.indexError = error.message || "Registry is unavailable.";
      } finally {
        this.loading = false;
      }
    },

    async loadBundles() {
      const version = ++bundleRead;
      try {
        const stored = await Promise.all(readBundles().map(async bundle => {
          const hash = await sha256Hex(bundle.payload);
          const { batch } = JSON.parse(bundle.payload);
          const status = bundle.signature ? "Signed" : "Unsigned";
          return { bundle, hash, label: `${batch} · ${short(hash)} · ${status}` };
        }));
        if (version === bundleRead) this.stored = stored;
      } catch {
        if (version === bundleRead) this.importError = "Stored bundles require browser hashing over HTTPS or localhost.";
      }
    },

    get indexSummary() {
      if (!this.index) return "";
      return `Fetched ${utc(this.index.fetched_at)}`;
    },

    get indexTiles() {
      if (!this.index) return [];
      return [["Scanned", this.index.scanned], ["Failed", this.index.failed], ["Unparseable", this.index.unparseable]]
        .map(([label, total]) => ({ label, total: count(total) }));
    },

    get recordRows() {
      return (this.index?.records ?? []).map(record => {
        const signature = validSignature(record.signature) ? record.signature : "";
        const payer = validAccount(record.payer) ? record.payer : "";
        const hash = typeof record.memo_hash === "string" && HEX.test(record.memo_hash) ? record.memo_hash : "";
        const stored = this.stored.find(row => row.hash === hash);
        const tone = record.authority_unverified ? "step-unknown" : record.duplicate_of ? "step-pending" :
          record.published?.verification === "verified" ? "step-pass" :
          record.published ? "step-fail" : "step-unknown";
        return { signature, payer, hash, key: record.signature, slot: count(record.slot), time: utc(record.block_time), tone,
          shortSignature: short(signature), shortPayer: short(payer), shortHash: short(hash),
          badge: badge(record, stored) };
      });
    },

    async chooseRecord(hash) {
      const opening = this.openRecord(hash);
      this.$nextTick(() => document.getElementById("registry-verification")?.scrollIntoView({ block: "start" }));
      await opening;
    },

    async openRecord(hash) {
      if (!HEX.test(hash)) {
        this.detailError = "Invalid registry memo hash.";
        return;
      }
      await this.showDetail(hash, async () => {
        const detail = await request("/" + hash);
        const bundle = this.stored.find(row => row.hash === hash)?.bundle;
        return { detail, bundle, expected: hash };
      });
    },

    async reveal(bundle) {
      const body = revealBundle(bundle);
      const expected = await sha256Hex(bundle.payload);
      const detail = await request("/verify", body);
      return { detail, bundle, expected };
    },

    async showDetail(hash, load) {
      const version = ++selection;
      this.selectedHash = hash;
      this.detail = null;
      this.detailError = "";
      this.detailLoading = true;
      try {
        const { detail, expected, bundle } = await load();
        const { payload, steps: browserSteps } = await checkDetailBytes(detail, expected, bundle);
        const cutoff = payload ? utc(payload.t_end) : "unverified";
        const authority = detail.records.find(row => !row.duplicate_of && !row.authority_unverified);
        const browserVerified = browserSteps.length > 0 && browserSteps.every(step => step.status === "pass");
        const s15Verified = Boolean(payload && authority && detail.s15_verified === true && browserVerified &&
          S15_STEPS.every(id => detail.steps.some(step => step.id === id && step.status === "pass")));
        const pending = s15Verified && payload.t_end > Date.now() / 1000;
        const forwardDetail = payload
          ? `No forward result has been published. Cohort cutoff: ${cutoff}.`
          : "No forward result has been published. The cohort cutoff is unavailable.";
        const publishedStep = detail.steps.find(step => step.id === "forward");
        const forwardVerified = s15Verified && publishedStep?.status === "pass" &&
          detail.steps.every(step => step.status === "pass");
        const forward = forwardResultView(detail.forward, forwardVerified, detail.evaluator_code);
        const steps = [...detail.steps, ...browserSteps].map(step =>
          step.id === "forward" && (!s15Verified || (!forward && step.status !== "fail"))
            ? { ...step, status: "unknown", detail: forwardDetail } : step);
        const forwardStep = steps.find(step => step.id === "forward");
        if (version !== selection) return;
        this.selectedHash = expected;
        this.detail = {
          batch: payload?.batch ?? "unverified",
          cutoff,
          forwardStart: s15Verified && authority.block_time != null ? utc(authority.block_time) : "",
          pending: pending && !forward,
          s15Verified,
          forward,
          forwardDetail: forwardStep?.detail ?? forwardDetail,
          stale: detail.stale,
          refreshing: detail.refreshing,
          metadata: payload ? `${count(payload.specs.length)} strategies · N = ${count(payload.n_trials)}` : "",
          summary: detail.records.length === 1 ? "1 matching finalized record" :
            `${count(detail.records.length)} matching finalized records`,
          steps: steps.map(step => ({ ...step, tone: "step-" + step.status })),
        };
      } catch (error) {
        if (version === selection) this.detailError = error.message || "Verification failed.";
      } finally {
        if (version === selection) this.detailLoading = false;
      }
    },

    get hasSavedSelection() {
      return this.stored.some(row => row.hash === this.selectedHash);
    },

    async verifySelected() {
      await this.verifyStored(this.selectedHash);
    },

    async verifyStored(hash) {
      const stored = this.stored.find(row => row.hash === hash);
      if (!stored) return;
      this.importError = "";
      await this.showDetail(stored.hash, () => this.reveal(stored.bundle));
    },

    downloadSaved(hash) {
      const bundle = this.stored.find(row => row.hash === hash)?.bundle;
      if (!bundle) return;
      downloadBundle(bundle);
      if (this.removalHash === hash) {
        downloaded = JSON.parse(JSON.stringify(bundle));
        this.removalDownloaded = true;
      }
    },

    startRemoval(hash) {
      this.cancelRemoval();
      this.importError = "";
      this.removalHash = hash;
    },

    cancelRemoval() {
      this.removalHash = "";
      this.removalDownloaded = false;
      downloaded = undefined;
    },

    async confirmRemoval() {
      if (!downloaded || this.removalBusy) return;
      this.removalBusy = true;
      this.importError = "";
      try {
        await removeBundle(downloaded);
        await this.loadBundles();
      } catch (error) {
        this.importError = error.message || "Could not remove the saved bundle.";
      } finally {
        this.cancelRemoval();
        this.removalBusy = false;
      }
    },

    async importBundle(event) {
      const file = event.target.files[0];
      event.target.value = "";
      if (!file) return;
      this.importError = "";
      try {
        if (file.size > MAX_BUNDLE_BYTES) throw new Error("Bundle file exceeds 2 MiB.");
        const bundle = JSON.parse(await file.text());
        await this.showDetail("", () => this.reveal(bundle));
      } catch {
        this.importError = "Could not read the registration bundle. Choose a valid JSON bundle under 2 MiB.";
      }
    },
  };
}

if (typeof document !== "undefined") {
  document.addEventListener("alpine:init", () => Alpine.data("registryPage", registryPage));
  await import("./vendor/alpine-csp/alpine.min.js");
}
