import { BUNDLE_FULL, BUNDLE_LIMIT, HEX, LABEL, checkPrepared, checkUnsignedTransaction,
  downloadBundle, readBundles, saveBundle } from "./registry-core.js";
import { connectWallet, observeAccount, observeWallets, signAndSend, supportsLegacy } from "./wallet.js";

const DAY = 86_400_000;
const HOUR = 3_600_000;
const POLL_INTERVAL = 3000;
const POLL_TIMEOUT = 120_000;
const NO_WALLET = "No Solana wallet found — install Phantom to register. The registry stays readable.";

function reportInput() {
  return new Date(Math.round((Date.now() + 7 * DAY) / HOUR) * HOUR).toISOString().slice(0, 16);
}

async function poll(lab, digest) {
  const deadline = Date.now() + POLL_TIMEOUT;
  while (Date.now() < deadline) {
    let status;
    try {
      const signature = lab.registrationSignature;
      const response = await fetch(`/api/registry/${signature}/status`, {
        cache: "no-store", signal: AbortSignal.timeout(10_000),
      });
      if (response.ok) status = await response.json();
    } catch {
      lab.registrationMessage = "Status request failed. Retrying…";
    }
    if (status?.finalized) {
      if (status.failed) throw new Error("Transaction finalized with an on-chain error.");
      if (!status.registration) throw new Error("Finalized transaction did not pass the registry parser.");
      if (status.payload_sha256 !== digest) throw new Error("Finalized memo has a different payload hash.");
      lab.finalizedRegistration = `/registry.html?hash=${digest}`;
      lab.registrationMessage = "Registration finalized on Solana mainnet.";
      return;
    }
    await new Promise(resolve => setTimeout(resolve, POLL_INTERVAL));
  }
  throw new Error("Finality has not been verified. Check the existing signature on Solscan before retrying.");
}

export function registrationFields() {
  // Keep extension objects out of Alpine's reactive proxies.
  let wallets = [];
  let connected;
  let unsubscribe;
  let revision = 0;
  let stopDiscovery;

  function disconnect(lab) {
    unsubscribe?.();
    unsubscribe = undefined;
    connected = undefined;
    lab.walletAddress = "";
    lab.confirmMainnet = false;
    revision += 1;
  }

  return {
    registrationAllowed: false,
    registrationReason: "Wallet registration status is unavailable.",
    canShowRegistration: false,
    registrationLabel: "",
    registrationReport: reportInput(),
    registrationSelections: [],
    walletChoices: [],
    walletChoice: "0",
    walletAddress: "",
    walletMessage: "",
    walletConnecting: false,
    registrationBusy: false,
    confirmMainnet: false,
    registrationError: "",
    registrationMessage: "",
    registrationTransactionCheck: "",
    registrationSignature: "",
    registrationBundle: null,
    finalizedRegistration: "",

    configureRegistration(status) {
      this.registrationAllowed = status?.enabled === true;
      this.registrationReason = status?.reason ?? this.registrationReason;
      if (!this.registrationAllowed || stopDiscovery) return;
      stopDiscovery = observeWallets(next => {
        const previous = wallets[Number(this.walletChoice)];
        wallets = next;
        this.walletChoices = next.map((wallet, index) => ({ index: String(index), name: wallet.name }));
        this.walletChoice = String(Math.max(next.indexOf(previous), 0));
        if (connected && connected !== next[Number(this.walletChoice)]) disconnect(this);
        if (!this.walletAddress) this.walletMessage = next.length ? "Connect a Solana mainnet wallet." : NO_WALLET;
      });
    },

    selectRegistrationSpec(hash) {
      this.canShowRegistration = true;
      this.registrationSelections = HEX.test(hash) ? [hash] : [];
      this.confirmMainnet = false;
    },

    get registrationSpecs() {
      const limit = this.limits.max_registration_specs ?? 16;
      const selected = this.registrationSelections;
      const chosenCount = selected.filter(hash => Object.hasOwn(this.journal.specs, hash)).length;
      return Object.entries(this.journal.specs).filter(([hash]) => HEX.test(hash)).map(([hash, spec]) => {
        const checked = selected.includes(hash);
        return {
          hash, checked, disabled: this.registrationBusy || (!checked && chosenCount >= limit),
          label: `${spec.name || "Strategy"} · ${hash.slice(0, 12)}…`,
        };
      });
    },

    toggleRegistrationSpec(event) {
      const hash = event.target.value;
      const selected = this.registrationSpecs.filter(row => row.checked && row.hash !== hash).map(row => row.hash);
      if (event.target.checked) selected.push(hash);
      this.registrationSelections = selected;
      this.confirmMainnet = false;
    },

    resetRegistrationConsent() { this.confirmMainnet = false; },

    get walletPickerDisabled() { return this.registrationBusy || this.walletConnecting || !this.walletChoices.length; },

    changeRegistrationWallet(event) {
      this.walletChoice = event.target.value;
      disconnect(this);
      this.walletMessage = "Connect the selected wallet.";
    },

    async connectRegistrationWallet() {
      const wallet = wallets[Number(this.walletChoice)];
      if (!wallet || this.walletPickerDisabled || !this.registrationAllowed) return;
      disconnect(this);
      this.walletConnecting = true;
      this.walletMessage = "Waiting for wallet connection…";
      try {
        const account = await connectWallet(wallet);
        if (wallets[Number(this.walletChoice)] !== wallet) {
          this.walletMessage = "Wallet selection changed. Connect again.";
          return;
        }
        connected = wallet;
        const apply = account => {
          revision += 1;
          this.confirmMainnet = false;
          this.walletAddress = supportsLegacy(wallet) ? account?.address ?? "" : "";
          this.walletMessage = this.walletAddress ? "Wallet connected. Review the mainnet confirmation." :
            supportsLegacy(wallet) ? "No mainnet signing account." : "This wallet does not support legacy transactions.";
        };
        apply(account);
        unsubscribe = observeAccount(wallet, apply);
      } catch (error) {
        disconnect(this);
        this.walletMessage = error?.code === 4001 ? "Wallet connection cancelled." : "Wallet connection failed.";
      } finally {
        this.walletConnecting = false;
      }
    },

    get registerDisabled() {
      return !this.registrationAllowed || this.registrationBusy || this.journalLocked || !this.walletAddress ||
        !this.confirmMainnet || !this.registrationSpecs.some(row => row.checked);
    },

    async registerStrategy() {
      if (this.registerDisabled || !connected) return;
      this.registrationBusy = true;
      this.confirmMainnet = false;
      this.registrationError = "";
      this.registrationTransactionCheck = "";
      this.registrationMessage = "Preparing the mainnet registration…";
      this.registrationSignature = "";
      this.finalizedRegistration = "";
      const wallet = connected;
      const payer = this.walletAddress;
      const walletRevision = revision;
      let waitingForWallet = false;
      try {
        if (readBundles().length >= BUNDLE_LIMIT) throw new Error(BUNDLE_FULL);
        const label = this.registrationLabel;
        if (!LABEL.test(label) || /^(batch-|demo)/.test(label)) throw new Error("Enter a valid registration label.");
        const report_at = Date.parse(this.registrationReport + "Z") / 1000;
        if (!Number.isSafeInteger(report_at)) throw new Error("Enter a report date and time in UTC.");
        const activeJournal = this.journal;
        const journal = JSON.parse(JSON.stringify(activeJournal));
        const hashes = this.registrationSpecs.filter(row => row.checked).map(row => row.hash);
        const prepared = await this.prepareRegistration({
          label, report_at, payer, specs: hashes.map(hash => journal.specs[hash]), journal,
        });
        const bundle = await checkPrepared(prepared, { label, report_at, specs: hashes, journal });
        const transaction = checkUnsignedTransaction(prepared, payer);
        this.registrationBundle = bundle;
        await saveBundle(bundle);
        this.registrationTransactionCheck =
          `Transaction checked in your browser: memo ${prepared.memo}, 0-lamport transfer to REGISTRY, fee payer ${payer}.`;
        this.registrationMessage = "Review and approve the transaction in your wallet before the blockhash expires.";
        await this.$nextTick();
        if (walletRevision !== revision || wallet !== connected || payer !== this.walletAddress) {
          throw new Error("The active account changed. Connect and confirm again.");
        }
        if (activeJournal !== this.journal) throw new Error("The journal changed. Review your selection and confirm again.");
        waitingForWallet = true;
        const signature = await signAndSend(wallet, payer, transaction);
        waitingForWallet = false;
        this.registrationBundle = { ...bundle, signature };
        this.registrationSignature = signature;
        try {
          await saveBundle(this.registrationBundle);
        } catch {
          this.registrationError = "The signature could not be saved in this browser. Download the updated bundle.";
        }
        this.registrationMessage = "Wallet returned a signature. Waiting for finalized mainnet status…";
        await poll(this, prepared.payload_sha256);
      } catch (error) {
        const message = error?.code === 4001 ? "Wallet approval cancelled." :
          waitingForWallet ? "Wallet did not return a usable signature. Check its recent activity before retrying." :
            error.message || "Registration could not be completed.";
        this.registrationError = this.registrationError ? `${this.registrationError} ${message}` : message;
        this.registrationMessage = "";
      } finally {
        this.registrationBusy = false;
      }
    },

    downloadRegistration() {
      downloadBundle(this.registrationBundle);
    },
  };
}

if (typeof window !== "undefined") {
  window.placeboRegistration = lab => Object.defineProperties(lab, Object.getOwnPropertyDescriptors(registrationFields()));
  await import("./vendor/alpine-csp/alpine.min.js");
}
