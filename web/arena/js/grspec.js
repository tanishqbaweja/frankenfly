// GR (new game renders, 2026-11-04): helpers for the take specs in ../takes/*.json.
// A take spec describes one close render: which recording, how video time maps to sim time (time map), and the
// camera as keyframes over video time (eased). Everything here is a pure function of its inputs, so render mode stays
// deterministic (no clock, no Math.random).
import { clamp } from './util.js';

export const EASE = {
  linear: (x) => x,
  inOutSine: (x) => 0.5 - 0.5 * Math.cos(Math.PI * x),
  inOutCubic: (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2),
  inOutQuint: (x) => (x < 0.5 ? 16 * x * x * x * x * x : 1 - Math.pow(-2 * x + 2, 5) / 2),
  outCubic: (x) => 1 - Math.pow(1 - x, 3),
  inCubic: (x) => x * x * x,
  outQuart: (x) => 1 - Math.pow(1 - x, 4),
  smoother: (x) => x * x * x * (x * (x * 6 - 15) + 10),
};
export const ease = (name, x) => (EASE[name] || EASE.inOutCubic)(clamp(x, 0, 1));

export async function loadSpec(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`take spec ${url}: HTTP ${r.status}`);
  return r.json();
}

// ---- time map: video time u (s, from the take's first frame) -> sim time (s) -------------------------------------
// spec.time = {sim0, speed: [[u, sim s per video s], ...]}: the playback speed is eased (smoothstep, so it is C1)
// between its keys and held outside them; sim(u) = sim0 + its integral (a fine table, deterministic).
// Or spec.time = {keys: [[u, sim], ...]}: piecewise linear (only for holds and plain stretches).
export class TimeMap {
  constructor(t, dur) {
    this.dur = dur;
    this.kind = t && t.speed ? 'speed' : 'keys';
    if (this.kind === 'speed') {
      const keys = t.speed;
      const sp = (u) => {
        if (u <= keys[0][0]) return keys[0][1];
        for (let i = 0; i < keys.length - 1; i++) {
          const [ua, va] = keys[i], [ub, vb] = keys[i + 1];
          if (u <= ub) { const x = clamp((u - ua) / Math.max(1e-9, ub - ua), 0, 1); return va + (vb - va) * x * x * (3 - 2 * x); }
        }
        return keys[keys.length - 1][1];
      };
      this.step = 1 / 2400;
      const n = Math.ceil((dur + 2) / this.step) + 2;
      this.tab = new Float64Array(n);
      let s = t.sim0 || 0;
      this.tab[0] = s;
      for (let i = 1; i < n; i++) {                      // trapezoid rule on a 1/2400 s grid
        const u0 = (i - 1) * this.step, u1 = i * this.step;
        s += 0.5 * (sp(u0) + sp(u1)) * this.step;
        this.tab[i] = s;
      }
      this.speedAt = sp;
    } else {
      this.keys = (t && t.keys) || [[0, 0], [dur, dur * 0.25]];
      this.speedAt = (u) => {
        const k = this.keys;
        for (let i = 0; i < k.length - 1; i++) if (u <= k[i + 1][0]) return (k[i + 1][1] - k[i][1]) / Math.max(1e-9, k[i + 1][0] - k[i][0]);
        return 0;
      };
    }
  }

  sim(u) {
    if (this.kind === 'speed') {
      const x = clamp(u, 0, (this.tab.length - 1) * this.step) / this.step;
      const i = Math.min(this.tab.length - 2, Math.floor(x)), f = x - i;
      return this.tab[i] + (this.tab[i + 1] - this.tab[i]) * f;
    }
    const k = this.keys;
    if (u <= k[0][0]) return k[0][1];
    for (let i = 0; i < k.length - 1; i++) {
      const [ua, sa] = k[i], [ub, sb] = k[i + 1];
      if (u <= ub) return sa + (sb - sa) * (u - ua) / Math.max(1e-9, ub - ua);
    }
    return k[k.length - 1][1];
  }

  // the first video time at which sim time reaches s (for the info / manifest)
  videoOf(s) {
    let lo = 0, hi = this.dur;
    if (this.sim(hi) < s) return null;
    for (let i = 0; i < 60; i++) { const m = 0.5 * (lo + hi); if (this.sim(m) < s) lo = m; else hi = m; }
    return hi;
  }
}

// ---- keyframe interpolation ---------------------------------------------------------------------------------------
// keys: [{u, ...values, ease}] sorted by u; returns {i, w} (the pair and the eased weight) at video time u.
export function keyPair(keys, u) {
  if (u <= keys[0].u) return { a: keys[0], b: keys[0], w: 0 };
  for (let i = 0; i < keys.length - 1; i++) {
    const a = keys[i], b = keys[i + 1];
    if (u <= b.u) return { a, b, w: ease(b.ease || 'inOutCubic', (u - a.u) / Math.max(1e-9, b.u - a.u)) };
  }
  const z = keys[keys.length - 1];
  return { a: z, b: z, w: 0 };
}

// value of field f between a and b at weight w; log space for sizes (zooms read as even motion)
export function mixField(a, b, f, w, log = false, dflt = 0) {
  const va = a[f] ?? dflt, vb = b[f] ?? va;
  if (log && va > 0 && vb > 0) return Math.exp(Math.log(va) + (Math.log(vb) - Math.log(va)) * w);
  return va + (vb - va) * w;
}

// a scalar envelope from keys [[u, v], ...] (smootherstep between keys, held outside)
export function envelope(keys, u) {
  if (!keys || !keys.length) return 0;
  if (u <= keys[0][0]) return keys[0][1];
  for (let i = 0; i < keys.length - 1; i++) {
    const [ua, va] = keys[i], [ub, vb] = keys[i + 1];
    if (u <= ub) return va + (vb - va) * EASE.smoother(clamp((u - ua) / Math.max(1e-9, ub - ua), 0, 1));
  }
  return keys[keys.length - 1][1];
}

// zero-phase exponential smoothing (forward then backward) of a uniformly sampled series, steady-state edges
export function smoothZP(raw, dt, tau) {
  const n = raw.length, out = new Float64Array(n);
  if (!(tau > 0) || n < 3) { out.set(raw); return out; }
  const a = 1 - Math.exp(-dt / tau), fwd = new Float64Array(n);
  const m = Math.min(n - 1, Math.max(1, Math.round(0.1 / dt)));
  const lag = (v) => (v * dt * (1 - a)) / a;
  const v0 = (raw[m] - raw[0]) / (m * dt), v1 = (raw[n - 1] - raw[n - 1 - m]) / (m * dt);
  fwd[0] = raw[0] - lag(v0);
  for (let i = 1; i < n; i++) fwd[i] = fwd[i - 1] + a * (raw[i] - fwd[i - 1]);
  out[n - 1] = fwd[n - 1] + lag(v1);
  for (let i = n - 2; i >= 0; i--) out[i] = out[i + 1] + a * (fwd[i] - out[i + 1]);
  return out;
}

// linear sample of a series on the recording's grid
export function sampleGrid(arr, t0, dt, t) {
  const n = arr.length, u = (t - t0) / dt;
  if (u <= 0) return arr[0];
  if (u >= n - 1) return arr[n - 1];
  const i = Math.floor(u), f = u - i;
  return arr[i] + (arr[i + 1] - arr[i]) * f;
}

// deterministic interleaved-gradient style hash -> [0, 1)
export function hash01(x) {
  const s = Math.sin(x * 12.9898) * 43758.5453;
  return s - Math.floor(s);
}
