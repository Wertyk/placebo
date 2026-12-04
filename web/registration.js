import { BUNDLE_FULL, BUNDLE_LIMIT, HEX, LABEL, checkPrepared, checkUnsignedTransaction,
  downloadBundle, mapWalletError, readBundles, saveBundle } from "./registry-core.js";
import { connectWallet, observeAccount, observeWallets, signAndSend, supportsLegacy } from "./wallet.js";
import { count, short, utc } from "./ui.js";

const DAY = 86_400_000;
const HOUR = 3_600_000;
const POLL_INTERVAL = 3000;
const POLL_TIMEOUT = 120_000;
const NO_WALLET = "No Solana wallet found — install Phantom to register. The registry stays readable.";

function reportInput() {
  return new Date(Math.round((Date.now() + 7 * DAY) / HOUR) * HOUR).toISOString().slice(0, 16);
}

function s15Notice(prepared, commit) {
  const { s15_ready, missing_spec_preimages, journal_missing, journal_invalid } = prepared;
  if (!Number.isSafeInteger(missing_spec_preimages) || missing_spec_preimages < 0 ||
      typeof journal_missing !== "boolean" || typeof journal_invalid !== "boolean" ||
      (journal_missing && journal_invalid) ||
      s15_ready !== (missing_spec_preimages === 0 && !journal_missing && !journal_invalid)) {
    throw new Error("The server did not provide a valid S15 readiness check.");
  }
  const revision = short(commit);
  if (s15_ready) {
    return `These strategies and the journal are committed at ${revision}; this registration can pass S15 verification.`;
  }
  const missing = [];
  if (missing_spec_preimages) {
    const noun = missing_spec_preimages === 1 ? "preimage" : "preimages";
    missing.push(`${count(missing_spec_preimages)} strategy ${noun}`);
  }
  if (journal_missing) missing.push("the trial journal");
  const verb = missing.length > 1 || missing_spec_preimages > 1 ? "are" : "is";
  const reasons = [];
  if (missing.length) reasons.push(`${missing.join(" and ")} ${verb} not committed at ${revision}`);
  if (journal_invalid) reasons.push(`the trial journal committed at ${revision} does not match the payload`);
  return `This registration will be self-reported: ${reasons.join(", and ")}. It still timestamps your commitment on Solana and anyone can check it against your bundle, but it cannot pass S15 verification.`;
}

async function poll(lab, prepared, payer, signature) {
  const deadline = Date.now() + POLL_TIMEOUT;
  while (Date.now() < deadline) {
    let status;
    try {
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
      if (status.payload_sha256 !== prepared.payload_sha256) {
        throw new Error("Finalized memo has a different payload hash.");
      }
      if (status.payer !== payer) {
        throw new Error("Finalized fee payer is different from the account that prepared the transaction.");
      }
      lab.finalizedRegistration = `/registry.html?hash=${prepared.payload_sha256}`;
      lab.registrationReceipt = {
        memo: prepared.memo,
        slot: count(status.slot),
        time: utc(status.block_time),
        fee: Number.isSafeInteger(status.fee_lamports)
          ? `${(status.fee_lamports / 1e9).toLocaleString("en-US", { maximumFractionDigits: 9 })} SOL` : "Unavailable",
      };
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
  let pendingRegistration;

  function disconnect(lab) {
    unsubscribe?.();
    unsubscribe = undefined;
    connected = undefined;
    lab.walletAddress = "";
    lab.resetRegistrationConsent();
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
    confirmSelfReported: false,
    registrationNeedsConfirmation: false,
    registrationS15Notice: "",
    registrationError: "",
    registrationMessage: "",
    registrationMemo: "",
    registrationChecks: [],
    registrationSignature: "",
    registrationBundle: null,
    finalizedRegistration: "",
    registrationReceipt: null,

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
      this.resetRegistrationConsent();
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
      this.resetRegistrationConsent();
    },

    resetRegistrationConsent() {
      this.confirmMainnet = false;
      this.confirmSelfReported = false;
      if (pendingRegistration) {
        pendingRegistration = undefined;
        this.registrationMemo = "";
        this.registrationNeedsConfirmation = false;
        this.registrationS15Notice = "";
        this.registrationChecks = [];
        this.registrationMessage = "";
      }
    },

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
          this.resetRegistrationConsent();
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
      return !this.registrationAllowed || this.registrationBusy || Boolean(this.registrationMemo) ||
        this.journalLocked || !this.walletAddress ||
        !this.confirmMainnet || !this.registrationSpecs.some(row => row.checked);
    },

    async registerStrategy() {
      if (this.registerDisabled || !connected) return;
      this.registrationBusy = true;
      this.confirmMainnet = false;
      this.registrationError = "";
      this.registrationChecks = [];
      this.registrationMessage = "Preparing the mainnet registration…";
      this.registrationSignature = "";
      this.finalizedRegistration = "";
      this.registrationReceipt = null;
      const wallet = connected;
      const payer = this.walletAddress;
      const walletRevision = revision;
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
        const payload = JSON.parse(bundle.payload);
        const notice = s15Notice(prepared, payload.git_commit);
        if (walletRevision !== revision || wallet !== connected || payer !== this.walletAddress) {
          throw new Error("The active account changed. Connect and confirm again.");
        }
        if (activeJournal !== this.journal) throw new Error("The journal changed. Review your selection and confirm again.");
        pendingRegistration = { prepared, transaction, bundle, payer, wallet, walletRevision, activeJournal };
        this.confirmSelfReported = false;
        this.registrationNeedsConfirmation = !prepared.s15_ready;
        this.registrationS15Notice = notice;
        this.registrationMemo = prepared.memo;
        this.registrationChecks = [
          ["Canonical payload hashed", `SHA-256 ${short(prepared.payload_sha256)}`],
          ["Memo matches the payload", "Memo v2 commits to the browser-verified hash"],
          ["Registry address matches", short(prepared.registry)],
          ["Strategy preimages checked", `${count(payload.specs.length)} canonical hashes match`],
          ["Journal commitment checked", `N = ${count(payload.n_trials)} · head ${short(payload.journal_head)}`],
          ["Transaction decoded", `Fee payer ${short(payer)} · 0-lamport transfer`],
        ].map(([label, detail]) => ({ label, detail }));
        this.registrationMessage = "Review the checked memo, then open your wallet and approve within about a minute.";
      } catch (error) {
        this.registrationError = error?.message || "Registration could not be prepared.";
        this.registrationMessage = "";
      } finally {
        this.registrationBusy = false;
      }
    },

    get openWalletDisabled() {
      return this.registrationBusy || (this.registrationNeedsConfirmation && !this.confirmSelfReported);
    },

    async approveRegistration() {
      if (!pendingRegistration || this.registrationBusy ||
          (!pendingRegistration.prepared.s15_ready && !this.confirmSelfReported)) return;
      const { prepared, transaction, bundle, payer, wallet, walletRevision, activeJournal } = pendingRegistration;
      pendingRegistration = undefined;
      this.registrationBusy = true;
      let waitingForWallet = false;
      try {
        await saveBundle(bundle);
        this.registrationBundle = bundle;
        this.registrationMessage = "Review and approve the transaction in your wallet within about a minute.";
        await this.$nextTick();
        if (walletRevision !== revision || wallet !== connected || payer !== this.walletAddress) {
          throw new Error("The active account changed. Connect and confirm again.");
        }
        if (this.journalOperationBusy || this.journalChangedSince(activeJournal)) {
          throw new Error("The journal changed. Review your selection and confirm again.");
        }
        waitingForWallet = true;
        const signature = await signAndSend(wallet, payer, transaction);
        waitingForWallet = false;
        this.registrationBundle = { ...bundle, signature };
        this.registrationSignature = signature;
        try {
          await saveBundle(this.registrationBundle);
        } catch (error) {
          this.registrationError = `${error.message} Download the updated bundle with the signature.`;
        }
        this.registrationMessage = "Wallet returned a signature. Waiting for finalized mainnet status…";
        await poll(this, prepared, payer, signature);
      } catch (error) {
        const message = waitingForWallet ? mapWalletError(error) : error?.message || "Registration could not be completed.";
        this.registrationError = this.registrationError ? `${this.registrationError} ${message}` : message;
        this.registrationMessage = "";
      } finally {
        this.registrationMemo = "";
        this.confirmSelfReported = false;
        this.registrationNeedsConfirmation = false;
        this.registrationS15Notice = "";
        this.registrationBusy = false;
      }
    },

    downloadRegistration() {
      downloadBundle(this.registrationBundle);
    },
  };
}
