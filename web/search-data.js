import { HEX, validSignature } from "./registry-core.js";
import { count, finite, observedTail, percent, placeboReliability, probability, short, tone, utc } from "./ui.js";

const FAMILY = {
  spike: { title: "Volume spike", rule: "volume vs 12-bar average" },
  dip: { title: "Dip buy", rule: "drawdown over 12 bars" },
  momentum: { title: "Launch momentum", rule: "3-bar volume floor" },
};
const BARS_PER_HOUR = 12;
const BASIS_POINTS = 10_000;

function thresholdLabel(family, threshold) {
  if (family === "spike") return `≥ ${threshold / BASIS_POINTS}×`;
  if (family === "dip") return `≤ ${percent(threshold / BASIS_POINTS, true, 0)}`;
  return `≥ ${count(threshold)}`;
}

export function heatmapShade(value, maxMagnitude) {
  if (!finite(value) || value === 0 || !finite(maxMagnitude) || maxMagnitude <= 0) return "heat-neutral";
  const level = Math.min(5, Math.max(1, Math.ceil(5 * Math.abs(value) / maxMagnitude)));
  return `heat-${tone(value)} heat-${level}`;
}

export function searchSummary(batch) {
  const best = batch.variants.filter(row => finite(row.p_value)).reduce(
    (lowest, row) => lowest === null || row.p_value < lowest.p_value ? row : lowest, null);
  const tested = batch.variants.filter(row => finite(row.realistic_mean_net_return));
  return {
    best, total: count(batch.n_trials), reliability: reliability(best),
    losses: count(tested.filter(row => row.realistic_mean_net_return < 0).length),
    scored: count(tested.length),
  };
}

function reliability(row) {
  return placeboReliability(row?.placebo_status, row?.collision_rate);
}

export function searchGrid(batch, best) {
  const variants = new Map(batch.variants.map(row => [row.name, row]));
  const magnitude = Math.max(0, ...batch.variants.map(row => Math.abs(row.realistic_mean_net_return)));
  const exits = batch.grid.tp_sl_bp.flatMap(([tp, sl]) => batch.grid.max_hold_bars.map(hold => ({
    id: `tp${tp}-sl${sl}-h${hold}`,
    pair: `${percent(tp / BASIS_POINTS, true, 0).slice(0, -1)} / ${percent(-sl / BASIS_POINTS, true, 0)}`,
    hold: `${hold / BARS_PER_HOUR}\u00a0h`,
  })));
  const labels = new Map();
  const families = batch.grid.families.map(({ name, thresholds }) => ({
    name, ...FAMILY[name],
    rows: thresholds.map(threshold => {
      const label = thresholdLabel(name, threshold);
      return {
        label,
        cells: exits.map(exit => {
          const variant = variants.get(`b2-${name}-v${String(threshold).replace("-", "m")}-${exit.id}`);
          const value = variant.realistic_mean_net_return;
          const selected = variant.spec_sha256 === batch.selected?.spec_sha256;
          const bestRaw = variant.spec_sha256 === best?.spec_sha256;
          const warning = reliability(variant);
          const marker = [selected && "Selected", bestRaw && "Lowest raw p"].filter(Boolean).join(" · ");
          labels.set(variant.spec_sha256, `${FAMILY[name].title} ${label} · ${exit.pair} · ${exit.hold}`);
          return {
            id: variant.spec_sha256,
            appearance: [heatmapShade(value, magnitude), selected && "heat-selected", bestRaw && "heat-best"]
              .filter(Boolean).join(" "),
            realistic: percent(value, true),
            comparison: `${percent(variant.naive_mean_net_return, true)} · p ${probability(variant.p_value, 2)}`,
            marker,
            reliability: warning,
          };
        }),
      };
    }),
  }));
  function card(row) {
    if (!row) return null;
    const tail = observedTail(row.p_value, batch.replicates);
    const raw = probability(row.p_value, 2);
    const adjusted = probability(row.adjusted_p_value, 2);
    return {
      label: labels.get(row.spec_sha256), raw, adjusted, pComparison: `${raw} → ${adjusted}`,
      realistic: percent(row.realistic_mean_net_return, true),
      realisticTone: tone(row.realistic_mean_net_return),
      naive: percent(row.naive_mean_net_return, true),
      naiveTone: tone(row.naive_mean_net_return),
      attempts: count(row.uncensored_attempts),
      reliability: reliability(row),
      tail: tail === null ? "—" : percent(1 - tail, false, 2),
    };
  }
  return { exits, families, winner: card(batch.selected), discovery: card(best) };
}

export function batchRegistration(index, batch) {
  const manifest = index?.batch_2;
  const digest = manifest?.payload_sha256;
  const unknown = "Registration status unknown.";
  if (!batch?.selected || typeof digest !== "string" || !HEX.test(digest) ||
      !Array.isArray(manifest.specs) || !Array.isArray(index.records)) {
    return { label: unknown, signature: "" };
  }
  if (manifest.journal_head !== batch.journal_head || manifest.n_trials !== batch.n_trials ||
      !manifest.specs.includes(batch.selected.spec_sha256)) {
    return { label: "Published commitment differs from this search.", signature: "" };
  }
  const matching = index.records.filter(row => row.memo_hash === digest);
  const record = matching.find(row => !row.duplicate_of && !row.authority_unverified && validSignature(row.signature) &&
    Number.isSafeInteger(row.slot) && row.slot >= 0 && Number.isSafeInteger(row.block_time));
  const absent = matching.length === 0 && manifest.index_complete && !index.stale && !index.refreshing;
  return {
    label: record ? `Registered · slot ${count(record.slot)} · ${utc(record.block_time)}` :
      absent ? "Not registered yet" : unknown,
    signature: record?.signature ?? "",
    payload: short(digest),
    report: manifest?.report_at != null ? utc(manifest.report_at) : "",
  };
}
