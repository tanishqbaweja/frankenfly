// Coin moments (v2 "tongue" pass): the timeline of each coin touch, read from the recording (coin states and the
// tongue motor neuron's spikes), and the slow-motion time warp built on it. Everything here is a pure function of sim
// time, so render mode can still draw any frame directly.
//
// One moment, in sim time (T = the touch; test T timing in brackets):
//   T            the head touches the coin: its sugar-taste cells switch on (our game rule); ring flash, close-up starts,
//                time slows from the base speed to the close-up factor (slowmo)
//   s1           first MN9 spike [about T + 48 ms]: the proboscis starts to unfold; its extension follows the
//                MN9 rate smoothed with an alpha kernel (mn9tau), full at mn9sat Hz
//   tc           the tip reaches the coin (extension >= 0.985): lapping starts, the coin starts to dissolve; the
//                labellar pads open from 30 ms before and pulse with the laps
//   tHold        slow motion eases back to the base speed (90 ms of sim time)
//   Tend         the touch ends (coin state 2) [T + 0.5 s]: the last bite, the coin is gone; laps stop, the pads close
//   sN           last MN9 spike [about Tend + 14 ms]: the proboscis retracts as the rate decays
//   tOut         the camera eases back out to the follow framing (closeout)
//
// Run-2 pass (causal=1, the default): nothing here starts before its event. The close-up and its slow motion start at
// the touch (the fix pass started them 10 and 25 ms before it), the moment begins at the touch, the laps stop and the
// pads close from the end of the touch on, and the pads open from the tongue's own extension (MN9-driven, so causal)
// instead of 30 ms before it reaches the coin. causal=0 restores the fix pass offsets.
// Licked (run-1 pass): a coin counts only when it is licked, and "licked" comes from the recording's MN9 spikes alone:
// the MN9-driven extension reaches the coin (tc) well before the touch ends (m.licked = m.contact). The coin's state 2
// in a recording only means our sugar drive ended; it never decides anything here. A coin touched but not licked (the
// scrambled run) gets the same close-up with the tongue folded, and stays in the level.
import { clamp, smoother, smoothstep } from './util.js';
import { coinActivity, closeOutAt } from './run3.js';

export const MN9_CHS = ['MN9_L', 'MN9_R'];
const FULL = 0.985;           // extension counted as "on the coin"
const SLOW_IN_END = 0.03;     // slow-motion ramp around the touch ends here (s, sim; it starts at P.slowin)
const SLOW_OUT = 0.09;        // slow-motion ramp back to the base speed (s, sim)

const ramp = (t, a, b) => (b <= a ? (t >= a ? 1 : 0) : smoother((t - a) / (b - a)));
const sm01 = (x) => smoothstep(0, 1, x);

// smoothed rate (Hz) of the MN9 channels at sim time t: alpha kernel (x e^-x / tau), causal (spikes up to t only)
export function mn9Rate(rec, t, tau) {
  let r = 0;
  for (const ch of MN9_CHS) {
    for (const s of rec.spikesIn(ch, t - 12 * tau, t)) { const x = (t - s) / tau; r += (x * Math.exp(-x)) / tau; }
  }
  return r;
}

// proboscis extension 0..1 from the smoothed rate (full at sat Hz)
export function extension(rate, sat) {
  return smoothstep(0, 1, rate / Math.max(1e-6, sat));
}

export class Moments {
  // P: page parameters (closein, closeout, mn9tau, mn9sat, laps, slowin, closecoins). Only coins that were touched get
  // a moment. The touch and its end come from the recording's coin_touch / coin_sugar_off events when it has them
  // (exact), else from the coin states in the frames (first state-1 frame, first state-2 frame).
  constructor(rec, P) {
    this.rec = rec;
    this.P = P;
    this.list = [];
    this.causal = P.causal > 0;
    this.slowIn = this.causal ? 0 : Number.isFinite(P.slowin) ? Math.min(0, P.slowin) : -0.025;
    const STEP = 0.001;
    const ev = rec.rec.events || [];
    const evT = (type, id) => { const e = ev.find((x) => x.type === type && x.id === id); return e && Number.isFinite(e.t) ? e.t : null; };
    const pick = String(P.closecoins ?? 'all').trim().toLowerCase();
    const picked = pick === 'all' || pick === '' || pick === 'auto' ? null : new Set(pick === 'none' ? [] : pick.split(/[\s,;]+/).filter(Boolean));
    // run-3 pass (coinmoment=states): the moment comes from the frames' coin states (level run 3: 1 = our sugar input on
    // in this bin, 2 = used up): its first state-1 frame, riding over state-1 gaps up to coingap, to the first state-2
    // frame (used up) or, when the coin is never used up (arm F walks through), its last state-1 frame
    const states = P.coinmoment === 'states';
    rec.coinIds.forEach((id, c) => {
      const ft = rec.coinTimes[c];
      if (ft.touch === null || ft.touch === undefined) return;
      let T, Tend, win = null;
      if (states) {
        win = rec.coinWindow(c, Number.isFinite(P.coingap) ? P.coingap : 0.05);
        if (!win) return;
        T = win.T;
        Tend = win.Tend;
      } else {
        T = evT('coin_touch', id) ?? ft.touch;
        Tend = evT('coin_sugar_off', id) ?? evT('coin_end', id) ?? ft.gone ?? T + 0.5;
      }
      const spk = [];
      for (const ch of MN9_CHS) for (const s of rec.spikesIn(ch, T - 1e-9, Tend + 0.1)) spk.push(s);
      spk.sort((a, b) => a - b);
      const s1 = spk.length ? spk[0] : null;
      const sN = spk.length ? spk[spk.length - 1] : null;
      const m = { id, c, T, Tend, s1, sN, tc: null, tr: null, tMove: null, nSpikes: spk.length,
        close: picked === null || picked.has(String(id).toLowerCase()) };
      if (win) Object.assign(m, { usedUp: win.usedUp, window: win });
      // extension on a 1 ms grid: when it starts to move, reaches the coin, starts to retract
      if (s1 !== null) {
        for (let t = s1; t <= Tend + 0.4; t += STEP) {
          const e = extension(mn9Rate(rec, t, P.mn9tau), P.mn9sat);
          if (m.tMove === null && e >= 0.05) m.tMove = t;
          if (m.tc === null && e >= FULL) m.tc = t;
          if (m.tc !== null && e >= FULL) m.tr = t + STEP;
        }
      }
      m.tOut = (sN ?? Tend) + 0.02;
      m.tHold = (m.tc ?? T + 0.11) + 0.01;
      // run-3 pass (holdmode=activity): when the tongue never reaches full extension (a graze), the slow motion holds
      // while our mouthpart input or tongue-neuron spikes keep coming: each one that arrives while it holds extends the
      // hold by holdgap (causal: the hold at time t needs only events at or before t)
      if (P.holdmode === 'activity' && m.tc === null) {
        const gap = Number.isFinite(P.holdgap) ? P.holdgap : 0.06;
        const acts = spk.slice();
        for (const f of rec.frames) if (f.t >= T - 1e-9 && f.t <= Tend + 1e-9 && (f.taste || [0, 0])[0] > 0 && (f.coins?.[c] ?? 0) === 1) acts.push(f.t);
        acts.sort((a, b) => a - b);
        let hold = T + 0.11;
        for (const x of acts) if (x <= hold + 1e-9) hold = Math.max(hold, x + gap);
        m.tHold = hold + 0.01;
        m.holdActivity = +hold.toFixed(4);
      }
      // run-3 pass (holdmode=activity): the close-up eases out closequiet sim s after the last of our sugar input from
      // this coin (mouthparts or a foot) or of its tongue-neuron spikes, each one that comes while it holds extending it
      // (run3.js closeOutAt): causal, where runs 1-2 eased out 20 ms after the moment's last MN9 spike (knowing it was the
      // last needed up to 80 ms of look-ahead; at 89001 c3, a graze, it would have needed 0.55 s)
      if (P.holdmode === 'activity') {
        const quiet = Number.isFinite(P.closequiet) ? P.closequiet : 0.06;
        m.tOut = Math.max(closeOutAt(T, coinActivity(rec, m, spk), quiet), m.tHold);
      }
      // dissolve progress (0..1) from first contact to the end of the touch; it advances fastest while the tip presses
      // on the coin (each lap takes a bite)
      m.contact = m.tc !== null && m.tc < Tend - 0.05;
      m.licked = m.contact;                       // the only rule for "licked": the MN9-driven tongue reached the coin
      if (m.contact) {
        const n = Math.max(2, Math.ceil((Tend - m.tc) / 0.0005) + 1);
        const h = (Tend - m.tc) / (n - 1);
        const cum = new Float64Array(n);
        for (let i = 1; i < n; i++) {
          const ta = m.tc + (i - 1) * h, tb = ta + h;
          cum[i] = cum[i - 1] + 0.5 * h * (this.biteRate(m, ta) + this.biteRate(m, tb));
        }
        const tot = cum[n - 1] || 1;
        for (let i = 0; i < n; i++) cum[i] /= tot;
        m.dis = { t0: m.tc, h, n, cum };
      }
      this.list.push(m);
    });
  }

  // lap stroke 0..1 (0 = tip pressed on the coin, 1 = lifted by lapamp): starts at contact, stops when the coin is
  // gone (the touch ends) or the proboscis starts to fold back, whichever comes first
  lap(m, t) {
    if (m.tc === null || !(this.P.laps > 0) || t < m.tc) return 0;
    const tEnd = this.lapEnd(m);
    const off = this.causal ? ramp(t, tEnd, tEnd + 0.04) : ramp(t, tEnd - 0.02, tEnd + 0.02);
    const on = ramp(t, m.tc, m.tc + 0.04) * (1 - off);
    return on * (0.5 - 0.5 * Math.cos(2 * Math.PI * this.P.laps * (t - m.tc)));
  }

  lapEnd(m) {
    return Math.min(m.tr ?? Infinity, m.Tend + 0.01);
  }

  // times the labellum presses on the coin (the lap stroke at its lowest), for the bite bursts: tc + k / laps
  presses(m) {
    const out = [];
    if (!m.contact || !(this.P.laps > 0)) return out;
    const tEnd = Math.min(this.lapEnd(m), m.Tend) - 0.02;
    for (let k = 0; ; k++) {
      const t = m.tc + k / this.P.laps;
      if (t > tEnd) break;
      out.push(t);
    }
    return out;
  }

  // labellar pads opening 0..1 (ours): they open as the tip comes onto the coin, pulse with the laps (widest while it
  // presses: each lap takes a bite) and close when the coin is gone or the proboscis starts to fold back. causal=1: they
  // open with the tongue's extension e (0.8 -> full; MN9-driven) and close from the end of the laps on
  labOpen(m, t, e = null) {
    if (m.tc === null || !m.contact) return 0;
    const tEnd = this.lapEnd(m);
    let on;
    if (this.causal && e !== null) {
      if (t < m.T) return 0;
      on = smoothstep(0.8, FULL, e) * (1 - ramp(t, tEnd, tEnd + 0.05));
    } else {
      if (t < m.tc - 0.03) return 0;
      on = ramp(t, m.tc - 0.03, m.tc + 0.01) * (1 - ramp(t, tEnd - 0.015, tEnd + 0.035));
    }
    return on * (1 - 0.65 * this.lap(m, t));
  }

  // eating speed (relative) at sim time t: fastest while the pads press. eatfrom=contact (fix pass F3): almost all of it
  // on the presses, so each press cuts a bite notch where the pads press
  biteRate(m, t) {
    const l = this.lap(m, t);
    if (this.P.eatfrom === 'contact') return 0.08 + 0.92 * Math.pow(1 - l, 4);
    return 0.35 + 0.65 * (1 - l);
  }

  // dissolve progress 0..1 (null: the tongue never reached this coin)
  dissolve(m, t) {
    if (!m.contact) return null;
    const d = m.dis;
    if (t <= d.t0) return 0;
    const x = (t - d.t0) / d.h;
    if (x >= d.n - 1) return 1;
    const i = Math.floor(x), f = x - i;
    return d.cum[i] + (d.cum[i + 1] - d.cum[i]) * f;
  }

  // sim time at which the dissolve reaches progress p (inverse of dissolve(); for the sparkles' birth times)
  dissolveTime(m, p) {
    const d = m.dis;
    if (!d) return Infinity;
    if (p <= 0) return d.t0;
    if (p >= 1) return d.t0 + (d.n - 1) * d.h;
    let lo = 0, hi = d.n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (d.cum[mid] < p) lo = mid; else hi = mid; }
    const span = d.cum[hi] - d.cum[lo];
    return d.t0 + (lo + (span > 0 ? (p - d.cum[lo]) / span : 0)) * d.h;
  }

  // close-up weight 0..1 (0 for coins left out by closecoins)
  close(m, t) {
    if (!m.close) return 0;
    const a = this.causal ? m.T : m.T - 0.01;
    return Math.min(ramp(t, a, m.T + this.P.closein), 1 - ramp(t, m.tOut, m.tOut + this.P.closeout));
  }

  // slow-motion weight 0..1 (0 for coins left out by closecoins)
  slow(m, t) {
    if (!m.close) return 0;
    return Math.min(ramp(t, m.T + this.slowIn, m.T + SLOW_IN_END), 1 - ramp(t, m.tHold, m.tHold + SLOW_OUT));
  }

  // raster highlight of the MN9 row 0..1
  highlight(m, t) {
    return Math.min(ramp(t, m.T, m.T + 0.03), 1 - ramp(t, m.tOut + 0.05, m.tOut + 0.05 + this.P.closeout));
  }

  // the moment whose window contains t (the latest one if several overlap), or null
  at(t) {
    let best = null;
    const pre = this.causal ? 0 : 0.06;
    for (const m of this.list) if (t >= m.T - pre && t <= m.tOut + this.P.closeout + 0.35) best = m;
    return best;
  }

  // the moment a coin belongs to
  forCoin(id) {
    return this.list.find((m) => m.id === id) || null;
  }

  summary() {
    const r = (x) => (x === null || x === undefined ? null : +x.toFixed(4));
    return this.list.map((m) => ({ id: m.id, touch: r(m.T), end: r(m.Tend), firstMN9: r(m.s1), lastMN9: r(m.sN),
      mn9Spikes: m.nSpikes, tongueMoves: r(m.tMove), tongueOnCoin: r(m.tc), retracts: r(m.tr), slowHoldEnd: r(m.tHold),
      closeOut: r(m.tOut), contact: m.contact, licked: m.licked, closeup: m.close,
      // run-3 pass (coinmoment=states): used up or not, the state-1 gaps bridged, later runs, the activity hold
      ...(m.window ? { usedUp: m.usedUp, bridged: m.window.bridged.map(([a, b]) => [r(a), r(b)]), laterRuns: m.window.later.length,
        holdActivity: m.holdActivity ?? null, facts: m.facts || null } : {}) }));
  }
}

// Slow motion: video seconds per sim second = 1/speed outside the moments, rising to slowmo inside them. Video time
// U(t) = integral of that rate (trapezoids on a 0.5 ms grid); simAt(u) inverts it. Inactive (no moment, or slowmo not
// slower than the base) -> exactly the old linear mapping.
export class TimeWarp {
  constructor(rec, speed, slowmo, moments) {
    this.base = 1 / speed;
    this.close = slowmo > this.base ? slowmo : this.base;
    this.moments = moments;
    this.t0 = rec.t0;
    this.t1 = rec.t1;
    this.active = !!moments && moments.list.length > 0 && this.close > this.base + 1e-9;
    if (!this.active) return;
    const h = 0.0005;
    const n = Math.ceil((this.t1 - this.t0) / h) + 1;
    this.h = h;
    this.n = n;
    this.U = new Float64Array(n);
    let prev = this.rate(this.t0);
    for (let i = 1; i < n; i++) {
      const r = this.rate(this.t0 + i * h);
      this.U[i] = this.U[i - 1] + 0.5 * h * (prev + r);
      prev = r;
    }
  }

  rate(t) {
    if (!this.active) return this.base;
    let w = 0;
    for (const m of this.moments.list) w = Math.max(w, this.moments.slow(m, t));
    return this.base + (this.close - this.base) * w;
  }

  // the playback speed (sim s per video s) at sim time t, for the speed chip
  speedAt(t) {
    return 1 / this.rate(t);
  }

  videoAt(t) {
    if (!this.active) return (t - this.t0) * this.base;
    const x = (t - this.t0) / this.h;
    if (x <= 0) return (t - this.t0) * this.base;
    if (x >= this.n - 1) return this.U[this.n - 1] + (t - (this.t0 + (this.n - 1) * this.h)) * this.base;
    const i = Math.floor(x), f = x - i;
    return this.U[i] + (this.U[i + 1] - this.U[i]) * f;
  }

  simAt(u) {
    if (!this.active) return this.t0 + u / this.base;
    const U = this.U, n = this.n;
    if (u <= 0) return this.t0 + u / this.base;
    if (u >= U[n - 1]) return this.t0 + (n - 1) * this.h + (u - U[n - 1]) / this.base;
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (U[mid] <= u) lo = mid; else hi = mid; }
    const span = U[hi] - U[lo];
    return this.t0 + (lo + (span > 0 ? (u - U[lo]) / span : 0)) * this.h;
  }
}

// label opacity from video times: fade in over fin s from u0, hold, fade out over fout s from u1
export function labelAlpha(u, u0, u1, fin = 0.22, fout = 0.35) {
  if (u0 === null || u1 === null || u < u0 || u > u1 + fout) return 0;
  return Math.min(sm01((u - u0) / fin), 1 - sm01((u - u1) / fout));
}

export { ramp, clamp };
