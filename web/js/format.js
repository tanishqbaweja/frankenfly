// Pure formatting helpers (no DOM). Property-tested in tests/format.test.mjs.

/** "k/n" for a count, never a percentage. Returns null for a missing value. */
export function formatKN(v) {
  if (!v || !Number.isInteger(v.k) || !Number.isInteger(v.n) || v.n < 0 || v.k < 0 || v.k > v.n) return null;
  return `${v.k}/${v.n}`;
}

/** Share of a k/n in [0, 1] (0 when n = 0), for meters only. */
export function shareKN(v) {
  if (!v || !v.n) return 0;
  return Math.max(0, Math.min(1, v.k / v.n));
}

/** Seconds with a fixed number of decimals, e.g. "t = 2.415 s". */
export function formatSeconds(t, digits = 3) {
  if (!Number.isFinite(t)) return '–';
  return `${t.toFixed(digits)} s`;
}

export const OWNER_TEXT = { fly: 'fly', ours: 'our code', both: 'both', luck: 'luck' };

export function ownerChip(owner) {
  const o = OWNER_TEXT[owner] ? owner : 'ours';
  return `<span class="chip ${o}">${OWNER_TEXT[o]}</span>`;
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
