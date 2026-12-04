import { getWallets } from "./vendor/wallet-standard/app/index.js";
import { signatureToBase58, validAccount } from "./registry-core.js";

export const CHAIN = "solana:mainnet";
export const CONNECT = "standard:connect";
export const SIGN = "solana:signAndSendTransaction";
export const supportsLegacy = wallet =>
  Boolean(wallet?.features[SIGN]?.supportedTransactionVersions?.includes("legacy"));
export const mainnetAccount = accounts => accounts.find(entry =>
  entry.chains.includes(CHAIN) && entry.features.includes(SIGN));

export function observeWallets(onChange) {
  const wallets = getWallets();
  function refresh() {
    onChange(wallets.get().filter(wallet =>
      wallet.chains.includes(CHAIN) && typeof wallet.features[CONNECT]?.connect === "function" &&
      typeof wallet.features[SIGN]?.signAndSendTransaction === "function"));
  }
  const registered = wallets.on("register", refresh);
  const unregistered = wallets.on("unregister", refresh);
  refresh();
  return () => { registered(); unregistered(); };
}

export async function connectWallet(wallet) {
  const { accounts } = await wallet.features[CONNECT].connect();
  return mainnetAccount(accounts);
}

export function observeAccount(wallet, onChange) {
  return wallet.features["standard:events"]?.on("change", ({ accounts }) => {
    onChange(mainnetAccount(accounts ?? wallet.accounts));
  });
}

export async function signAndSend(wallet, payer, transaction) {
  const account = mainnetAccount(wallet.accounts);
  if (!validAccount(payer) || account?.address !== payer || !supportsLegacy(wallet)) {
    throw new Error("The active account changed. Connect and confirm again.");
  }
  const [result] = await wallet.features[SIGN].signAndSendTransaction({
    account, transaction, chain: CHAIN, options: { preflightCommitment: "confirmed" },
  });
  return signatureToBase58(result?.signature);
}
