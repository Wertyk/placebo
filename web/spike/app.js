import { getWallets } from "../vendor/wallet-standard/app/index.js";

const CHAIN = "solana:mainnet";
const CONNECT = "standard:connect";
const SIGN = "solana:signAndSendTransaction";
const REGISTRY = "D1RrJyUDXTFwdd933qSifhQSvbDmEXutq1TUC7zMSVau";
const API = "/api/registry";
const POLL_INTERVAL_MS = 3000;
const POLL_TIMEOUT_MS = 120_000;

const byId = (id) => document.getElementById(id);
const picker = byId("wallet");
const connectButton = byId("connect");
const confirmBox = byId("confirm");
const signButton = byId("sign");
const walletStatus = byId("wallet-status");
const wallets = getWallets();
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

function supportsLegacy(wallet) {
  return wallet?.features[SIGN]?.supportedTransactionVersions?.includes("legacy") ?? false;
}

function mainnetAccount(accounts) {
  return accounts.find((entry) => entry.chains.includes(CHAIN) && entry.features.includes(SIGN));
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

function refreshWallets() {
  const previous = selectedWallet();
  choices = wallets.get().filter((wallet) =>
    wallet.chains.includes(CHAIN) && typeof wallet.features[CONNECT]?.connect === "function"
    && typeof wallet.features[SIGN]?.signAndSendTransaction === "function"
  );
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
    const { accounts } = await wallet.features[CONNECT].connect();
    if (wallet !== selectedWallet()) {
      report("The wallet selection changed. Connect again.", "warn");
      return;
    }
    connectedWallet = wallet;
    account = mainnetAccount(accounts);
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
  const canonicalBytes = new TextEncoder().encode(prepared.canonical_payload);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", canonicalBytes));
  const hex = Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
  if (prepared.payload_sha256 !== hex || prepared.memo !== `placebo/v1 ${hex}` || prepared.registry !== REGISTRY
      || !Number.isSafeInteger(prepared.last_valid_block_height) || prepared.last_valid_block_height < 0) {
    console.warn("[Placebo spike] The unsigned response did not match the DEMO commitment.");
    throw new Error("Invalid commitment");
  }
  return prepared;
}

function signatureToBase58(signature) {
  if (!(signature instanceof Uint8Array) || signature.length !== 64 || !signature.some(Boolean)) {
    throw new Error("Invalid Wallet Standard signature");
  }
  const alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
  let value = 0n;
  for (const byte of signature) value = value * 256n + BigInt(byte);
  let result = "";
  while (value > 0n) {
    result = alphabet[Number(value % 58n)] + result;
    value /= 58n;
  }
  return "1".repeat(signature.findIndex(Boolean)) + result;
}

async function pollStatus(signature, digest) {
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
    const transaction = Uint8Array.from(atob(prepared.transaction_base64), (char) => char.charCodeAt(0));
    if (!transaction.length) throw new Error("Unsigned transaction is empty");
    byId("memo").textContent = prepared.memo;
    byId("registry").textContent = prepared.registry;
    byId("height").textContent = prepared.last_valid_block_height;
    byId("prepared").hidden = false;
    stage = "wallet";
    report("Review and approve the transaction in your wallet before the blockhash expires.");
    const [result] = await wallet.features[SIGN].signAndSendTransaction({ account: liveAccount, transaction, chain: CHAIN });
    const signature = signatureToBase58(result?.signature);
    byId("signature").textContent = signature;
    byId("solscan").href = `https://solscan.io/tx/${signature}`;
    byId("receipt").hidden = false;
    stage = "poll";
    report("Wallet returned a signature. Waiting for finalized mainnet status…");
    await pollStatus(signature, prepared.payload_sha256);
  } catch (error) {
    const messages = {
      prepare: "Could not prepare or verify the DEMO transaction. Check the server and mainnet RPC settings.",
      wallet: error?.code === 4001 ? "Wallet approval cancelled." :
        "The wallet did not return a usable signature. Check its recent activity before retrying.",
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
wallets.on("register", refreshWallets);
wallets.on("unregister", refreshWallets);
refreshWallets();
