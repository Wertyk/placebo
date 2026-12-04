import { BUNDLE_KEY, HEX, checkDetailBytes, downloadBundle, readBundles, removeBundle, revealBundle, sha256Hex,
  validAccount, validSignature } from "./registry-core.js";

const API = "/api/registry";
const MAX_BUNDLE_BYTES = 2 * 1024 * 1024;
const short = value => value ? value.slice(0, 8) + "…" + value.slice(-5) : "—";

function utc(seconds) {
  if (seconds == null) return "—";
  const date = new Date(seconds * 1000);
  return Number.isNaN(date.valueOf()) ? "—" : date.toISOString().replace("T", " ").replace(/(?:\.\d+)?Z$/, " UTC");
}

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
  return stored ? "Yours" : "Payload not published";
}

export function registryPage() {
  let selection = 0;
  let bundleRead = 0;
  let downloaded;
  return {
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
      const { scanned, failed, unparseable, fetched_at } = this.index;
      return `Scanned ${scanned} · Failed ${failed} · Unparseable ${unparseable} · Fetched ${utc(fetched_at)}`;
    },

    get recordRows() {
      return (this.index?.records ?? []).map(record => {
        const signature = validSignature(record.signature) ? record.signature : "";
        const payer = validAccount(record.payer) ? record.payer : "";
        const hash = typeof record.memo_hash === "string" && HEX.test(record.memo_hash) ? record.memo_hash : "";
        return { signature, payer, hash, key: record.signature, slot: record.slot, time: utc(record.block_time),
          shortSignature: short(signature), shortPayer: short(payer), shortHash: short(hash),
          badge: badge(record, this.stored.some(row => row.hash === hash)) };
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
        const steps = [...detail.steps, ...browserSteps].map(step => ({
          ...step,
          detail: step.id === "forward" ? (payload ? `Pending until ${cutoff}` : "unverified") : step.detail,
          tone: step.status === "fail" ? "negative" : step.status === "pass" ? "positive" : "muted",
        }));
        if (version !== selection) return;
        this.selectedHash = expected;
        this.detail = {
          batch: payload?.batch ?? "unverified",
          cutoff,
          stale: detail.stale,
          summary: detail.records.length === 1 ? "1 matching finalized record" :
            `${detail.records.length} matching finalized records`,
          steps,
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
