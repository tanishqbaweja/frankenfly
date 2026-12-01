// Spike data of one run (every neuron's real spike times, CSR in graph-row order) and its per-frame read-out:
// for any screen time t and the take's TimeMap, which neurons spiked how long ago (in SCREEN seconds, so a flash
// looks the same whatever the slow-motion factor).
export class Run {
  constructor(pack) {
    this.ptr = pack.a.ptr;     // Uint32 [N + 1]
    this.t = pack.a.t;         // Float32 ms, sorted within each neuron
    this.meta = pack.meta;
    this.N = this.ptr.length - 1;
    const act = [];
    for (let i = 0; i < this.N; i++) if (this.ptr[i + 1] > this.ptr[i]) act.push(i);
    this.active = Uint32Array.from(act);
  }
  // first spike index of neuron i with time >= s (ms)
  lower(i, s) {
    let lo = this.ptr[i], hi = this.ptr[i + 1];
    const t = this.t;
    while (lo < hi) { const m = (lo + hi) >> 1; if (t[m] < s) lo = m + 1; else hi = m; }
    return lo;
  }
  // screen-time ages (s) of neuron i's spikes inside the window [tNow - maxAge, tNow], newest first (max k)
  ages(i, tm, tNow, maxAge, k = 4, out = []) {
    out.length = 0;
    const P = tm.pieces(tNow - maxAge, tNow);
    for (let p = P.length - 1; p >= 0 && out.length < k; p--) {
      const g = P[p];
      const a = this.lower(i, g.sa), b = this.lower(i, g.sb + 1e-6);
      for (let j = b - 1; j >= a && out.length < k; j--) out.push(tNow - g.toScreen(this.t[j]));
    }
    return out;
  }
  count(i, s0, s1) { return this.lower(i, s1) - this.lower(i, s0); }
}

// Per-frame activity textures:
//  soma[row]   = sum over recent spikes of exp(-age / tau)   (R32F, 1024 wide), every neuron of the map
//  fib[k]      = the 4 newest spike ages of fibre neuron k   (RGBA32F, 2048 wide), 1e3 = none
export function somaFlash(run, tm, t, tau, out, gainOf) {
  out.fill(0);
  if (!run) return out;
  const maxAge = tau * 6;
  const P = tm.pieces(t - maxAge, t);
  if (!P.length) return out;
  const act = run.active, T = run.t;
  for (let n = 0; n < act.length; n++) {
    const i = act[n];
    let v = 0;
    for (const g of P) {
      const a = run.lower(i, g.sa), b = run.lower(i, g.sb + 1e-6);
      for (let j = a; j < b; j++) {
        const age = t - g.toScreen(T[j]);
        if (age >= 0) v += Math.exp(-age / tau);
      }
    }
    if (v > 0) out[i] = gainOf ? v * gainOf(i) : v;
  }
  return out;
}
