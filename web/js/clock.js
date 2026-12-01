// Pure time helpers shared by the timeline and the brain jar (no DOM). Property-tested in tests/clock.test.mjs.

/** Sim time -> x in [x0, x0 + w] for the window [t0, t1]. */
export function simToX(t, t0, t1, x0, w) {
  const span = t1 - t0;
  if (!(span > 0)) return x0;
  return x0 + ((t - t0) / span) * w;
}

/** x -> sim time, the inverse of simToX, clamped to [t0, t1]. */
export function xToSim(x, t0, t1, x0, w) {
  if (!(w > 0)) return t0;
  const t = t0 + ((x - x0) / w) * (t1 - t0);
  return Math.max(t0, Math.min(t1, t));
}

/** First index i with arr[i] >= t (arr sorted ascending). */
export function lowerBound(arr, t) {
  let lo = 0, hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] < t) lo = mid + 1; else hi = mid;
  }
  return lo;
}

/** The spikes of a sorted array that fall in [a, b). */
export function spikesIn(arr, a, b) {
  if (!(b > a)) return [];
  return arr.slice(lowerBound(arr, a), lowerBound(arr, b));
}

/** Count of spikes in [a, b) without allocating. */
export function countIn(arr, a, b) {
  if (!(b > a)) return 0;
  return lowerBound(arr, b) - lowerBound(arr, a);
}

/** The last spike at or before t, or -Infinity. */
export function lastSpikeAtOrBefore(arr, t) {
  const i = lowerBound(arr, t + 1e-12) - 1;
  return i >= 0 ? arr[i] : -Infinity;
}

/**
 * Exponential activity kernel: sum over spikes t_k <= t of exp(-(t - t_k) / tau), using only the spikes in the last
 * 6 tau (the rest add < 0.25% each). Never negative; never larger than the number of spikes it sums.
 */
export function activity(arr, t, tau) {
  if (!(tau > 0) || !arr.length) return 0;
  const i1 = lowerBound(arr, t + 1e-12);
  const i0 = lowerBound(arr, t - 6 * tau);
  let a = 0;
  for (let i = i0; i < i1; i++) a += Math.exp(-(t - arr[i]) / tau);
  return a;
}

/** Whether t lies in any [a, b) window of a sorted, non-overlapping window list. */
export function inWindows(wins, t) {
  let lo = 0, hi = wins.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const [a, b] = wins[mid];
    if (t < a) hi = mid - 1;
    else if (t >= b) lo = mid + 1;
    else return true;
  }
  return false;
}
