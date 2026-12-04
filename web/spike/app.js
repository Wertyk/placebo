import { REGISTRY, checkUnsignedTransaction, mapWalletError, sha256Hex } from "../registry-core.js";
import { connectWallet, mainnetAccount, observeWallets, signAndSend, supportsLegacy } from "../wallet.js";

const API = "/api/registry";
const POLL_INTERVAL_MS = 3000;
const POLL_TIMEOUT_MS = 120_000;

const byId = (id) => document.getElementById(id);
const picker = byId("wallet");
const connectButton = byId("connect");
const confirmBox = byId("confirm");
const signButton = byId("sign");
const walletStatus = byId("wallet-status");
let choices = [];
let connectedWallet;
let account;
let unsubscribe;
let busy = false;

function report(message, level = "info") {
  byId("status").textContent = message;
  console[level](`[Placebo spike] ${message}`);
}

function selectedWallet() {
  return choices[picker.selectedIndex];
}

function updateControls() {
  const canSign = Boolean(account && supportsLegacy(connectedWallet));
  picker.disabled = busy || choices.length === 0;
  connectButton.disabled = busy || !selectedWallet();
  confirmBox.disabled = busy || !canSign;
  signButton.disabled = confirmBox.disabled || !confirmBox.checked;
  byId("account").textContent = account?.address ?? "Disconnected";
}

function clearConnection() {
  connectedWallet = undefined;
  account = undefined;
  confirmBox.checked = false;
  unsubscribe?.();
  unsubscribe = undefined;
}

function refreshWallets(next) {
  const previous = selectedWallet();
  choices = next;
  picker.replaceChildren(...choices.map((wallet) => new Option(wallet.name)));
  if (choices.length) {
    picker.selectedIndex = Math.max(choices.indexOf(previous), 0);
    walletStatus.textContent = `${choices.length} compatible wallet(s) found.`;
  } else {
    picker.add(new Option("No compatible wallet found"));
    walletStatus.textContent = "Enable Phantom or another Solana Wallet Standard extension and reload this page.";
  }
  console.info(`[Placebo spike] Discovered ${choices.length} compatible wallet(s).`);
  if (connectedWallet && connectedWallet !== selectedWallet()) clearConnection();
  updateControls();
}

async function connect() {
  const wallet = selectedWallet();
  if (busy || !wallet) return;
  clearConnection();
  busy = true;
  updateControls();
  report("Waiting for wallet connection…");
  try {
    const current = await connectWallet(wallet);
    if (wallet !== selectedWallet()) {
      report("The wallet selection changed. Connect again.", "warn");
      return;
    }
    connectedWallet = wallet;
    account = current;
    unsubscribe = wallet.features["standard:events"]?.on("change", ({ accounts: changedAccounts }) => {
      if (connectedWallet !== wallet) return;
      if (changedAccounts) account = mainnetAccount(changedAccounts);
      confirmBox.checked = false;
      updateControls();
      walletStatus.textContent = account ? "Wallet updated. Confirm again to sign." : "No mainnet signing account.";
      console.info("[Placebo spike] Wallet state changed.");
    });
    if (!account) report("The wallet returned no account with mainnet signing support.", "warn");
    else if (!supportsLegacy(wallet)) report("This wallet does not advertise legacy transaction support.", "warn");
    else report("Wallet connected. Confirm the DEMO and network fee to sign.");
  } catch (error) {
    clearConnection();
    report(error?.code === 4001 ? "Wallet connection cancelled." : "Wallet connection failed.", "warn");
  } finally {
    busy = false;
    updateControls();
  }
}

async function checkedFetch(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(10_000), ...options });
  if (!response.ok) {
    console.warn(`[Placebo spike] Same-origin request returned HTTP ${response.status}.`);
    throw new Error("Request failed");
  }
  return response;
}

async function prepare(payer) {
  const demo = await (await checkedFetch("./demo-payload.json")).text();
  const response = await checkedFetch(`${API}/unsigned`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ payer, payload: JSON.parse(demo) }),
  });
  const prepared = await response.json();
  if (prepared.canonical_payload !== demo) throw new Error("Canonical payload does not match the DEMO");
  const hex = await sha256Hex(prepared.canonical_payload);
  if (prepared.payload_sha256 !== hex || prepared.memo !== `placebo/v1 ${hex}` || prepared.registry !== REGISTRY
      || !Number.isSafeInteger(prepared.last_valid_block_height) || prepared.last_valid_block_height < 0) {
    console.warn("[Placebo spike] The unsigned response did not match the DEMO commitment.");
    throw new Error("Invalid commitment");
  }
  return prepared;
}

async function pollStatus(signature, digest, payer) {
  const deadline = Date.now() + POLL_TIMEOUT_MS;
  while (Date.now() < deadline) {
    let status;
    try {
      status = await (await checkedFetch(`${API}/${signature}/status`)).json();
    } catch {
      report("Status request failed. Retrying…", "warn");
    }
    if (status?.finalized) {
      const time = status.block_time === null ? "No block time returned." :
        `Block time ${new Date(status.block_time * 1000).toISOString()}.`;
      if (status.failed) report(`Transaction finalized with an on-chain error. ${time}`, "warn");
      else if (!status.registration) report(`Transaction finalized. It did not pass the registry parser. ${time}`, "warn");
      else if (status.payload_sha256 !== digest) report(`Finalized registration has a different payload hash. ${time}`, "warn");
      else if (status.payer !== payer) report(`Finalized registration has a different fee payer. ${time}`, "warn");
      else report(`Finalized and parsed as the DEMO registration. ${time}`);
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));
  }
  report("Finality was not verified before polling stopped. Check the existing signature on Solscan.", "warn");
}

async function sign() {
  const wallet = connectedWallet;
  const payer = account?.address;
  if (busy || !payer || !supportsLegacy(wallet) || !confirmBox.checked) return;
  busy = true;
  confirmBox.checked = false;
  byId("prepared").hidden = true;
  byId("receipt").hidden = true;
  updateControls();
  let stage = "prepare";
  report("Preparing the unsigned DEMO with a fresh mainnet blockhash…");
  try {
    const prepared = await prepare(payer);
    const liveAccount = mainnetAccount(wallet.accounts);
    if (wallet !== connectedWallet || payer !== account?.address || payer !== liveAccount?.address) {
      report("The active account changed. Connect and confirm again.", "warn");
      return;
    }
    const transaction = checkUnsignedTransaction(prepared, payer);
    byId("memo").textContent = prepared.memo;
    byId("registry").textContent = prepared.registry;
    byId("height").textContent = prepared.last_valid_block_height;
    byId("prepared").hidden = false;
    stage = "wallet";
    report("Review and approve the transaction in your wallet within about a minute.");
    const signature = await signAndSend(wallet, payer, transaction);
    byId("signature").textContent = signature;
    byId("solscan").href = `https://solscan.io/tx/${signature}`;
    byId("receipt").hidden = false;
    stage = "poll";
    report("Wallet returned a signature. Waiting for finalized mainnet status…");
    await pollStatus(signature, prepared.payload_sha256, payer);
  } catch (error) {
    if (stage === "wallet") {
      byId("status").textContent = mapWalletError(error, signButton.textContent.trim());
      console.warn("[Placebo spike] Wallet submission failed.");
      return;
    }
    const messages = {
      prepare: "Could not prepare or verify the DEMO transaction. Check the server and mainnet RPC settings.",
      poll: "Could not verify the transaction status. Check the existing signature on Solscan.",
    };
    report(messages[stage], "warn");
  } finally {
    busy = false;
    updateControls();
  }
}

picker.addEventListener("change", () => {
  clearConnection();
  updateControls();
  report("Connect the selected wallet to continue.");
});
connectButton.addEventListener("click", connect);
confirmBox.addEventListener("change", updateControls);
signButton.addEventListener("click", sign);
observeWallets(refreshWallets);
