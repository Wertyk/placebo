export const finite = value => typeof value === "number" && Number.isFinite(value);

export function number(value) {
  return finite(value) ? Number(value.toPrecision(6)).toString().replace("-", "−") : "—";
}

export function signed(value, decimals) {
  if (!finite(value)) return "—";
  const text = decimals === undefined ? number(value) : value.toFixed(decimals).replace("-", "−");
  return value > 0 ? "+" + text : text;
}

export function percent(value, withSign = false, decimals = 1) {
  if (!finite(value)) return "—";
  const scaled = Math.abs(value * 100);
  const text = scaled && scaled < 10 ** -decimals ? scaled.toPrecision(2) : scaled.toFixed(decimals);
  return (value < 0 ? "−" : value > 0 && withSign ? "+" : "") + text + "%";
}

export function probability(value, decimals = 3) {
  if (!finite(value)) return "—";
  if (value > 0 && value < 0.0001) {
    const [mantissa, exponent] = value.toExponential(1).split("e-");
    const superscript = Array.from(exponent, digit => "⁰¹²³⁴⁵⁶⁷⁸⁹"[digit]).join("");
    return `${mantissa} × 10⁻${superscript}`;
  }
  return value.toFixed(value > 0 && value < 0.01 ? 4 : decimals);
}

export function observedTail(p, replicates) {
  if (!finite(p) || p < 0 || p > 1 || !Number.isSafeInteger(replicates) || replicates < 1) return null;
  const atLeastObserved = Math.round(p * (replicates + 1) - 1);
  return atLeastObserved >= 0 ? atLeastObserved / replicates : null;
}

export function placeboReliability(status, collisionRate) {
  const flag = status?.startsWith("unreliable") ? status :
    collisionRate > 0.01 ? "unreliable: strata too small" : "";
  return flag && finite(collisionRate) ? `${flag} · ${percent(collisionRate)} collisions` : flag;
}

export function tone(value) {
  return value > 0 ? "positive" : value < 0 ? "negative" : "";
}

export function count(value) {
  return Number.isSafeInteger(value) ? value.toLocaleString("en-US") : "—";
}

export function utc(value) {
  if (value == null) return "—";
  const date = new Date(typeof value === "number" ? value * 1000 : value);
  return Number.isNaN(date.valueOf()) ? "—" : date.toISOString().replace("T", " ")
    .replace(/(?:\.\d+)?(?:Z|\+00:00)$/, " UTC");
}

export function short(value) {
  return typeof value !== "string" ? "—" : value.length > 15 ? value.slice(0, 8) + "…" + value.slice(-5) : value;
}

export function deadPools(counts) {
  const { pools_with_candles, survivors, unknown_snapshots } = counts;
  return unknown_snapshots == null ? null : pools_with_candles - survivors - unknown_snapshots;
}

export const verdictTitle = status => ({
  indistinguishable_from_luck: "Indistinguishable from luck.",
  edge_survives_placebo: "The edge survives placebo.",
  beats_placebo_unprofitable: "Beats placebo. Still unprofitable.",
  inconclusive: "Inconclusive.",
})[status] ?? "Verdict unavailable.";

export async function api(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) {
    const { detail } = await response.json();
    if (response.status === 429 || response.status === 503) {
      const wait = response.headers.get("Retry-After");
      throw new Error(wait ? `${detail} Try again in ${wait} seconds.` : detail);
    }
    throw new Error(typeof detail === "string" ? detail : `${detail.path}: ${detail.message}`);
  }
  return response.json();
}
