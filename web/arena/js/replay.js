// Recording access: random-access sampling at any sim time (interpolated), so render mode can draw frame k directly.
// Format: see ../RECORDING_FORMAT.txt (flylevel-recording v1).
import * as THREE from 'three';

const qa = new THREE.Quaternion();
const qb = new THREE.Quaternion();

// Zero-phase exponential smoothing (forward then backward pass) of a uniformly sampled series.
function smoothZeroPhase(raw, dt, tau) {
  const n = raw.length;
  const a = 1 - Math.exp(-dt / tau);
  const fwd = new Float64Array(n), out = new Float64Array(n);
  fwd[0] = raw[0];
  for (let i = 1; i < n; i++) fwd[i] = fwd[i - 1] + a * (raw[i] - fwd[i - 1]);
  out[n - 1] = fwd[n - 1];
  for (let i = n - 2; i >= 0; i--) out[i] = out[i + 1] + a * (fwd[i] - out[i + 1]);
  return out;
}

// Forward-only exponential smoothing (causal: each value depends only on the samples at or before it).
function smoothForward(raw, dt, tau) {
  const n = raw.length;
  const a = 1 - Math.exp(-dt / tau);
  const out = new Float64Array(n);
  out[0] = raw[0];
  for (let i = 1; i < n; i++) out[i] = out[i - 1] + a * (raw[i] - out[i - 1]);
  return out;
}

export class Recording {
  constructor(rec, opts = {}) {
    if (rec.format !== 'flylevel-recording') throw new Error('not a flylevel-recording file');
    this.rec = rec;
    this.frames = rec.frames;
    this.n = this.frames.length;
    this.t0 = this.frames[0].t;
    this.t1 = this.frames[this.n - 1].t;
    this.dt = rec.dt || (this.t1 - this.t0) / Math.max(1, this.n - 1);
    this.uniform = this.frames.every((f, i) => Math.abs(f.t - (this.t0 + i * this.dt)) < this.dt * 1e-3);
    this.jointNames = rec.fly?.joint_names || [];
    this.axisOrder = rec.fly?.axis_order || ['yaw', 'pitch', 'roll'];
    this.enemyIds = rec.enemy_ids || [];
    this.coinIds = rec.coin_ids || [];
    this.channels = rec.neuron_channels || [];

    // spike times per channel (exact if given, else one spike per count at the frame time)
    this.spikes = {};
    for (const ch of this.channels) this.spikes[ch] = [];
    if (rec.spike_times) {
      for (const ch of Object.keys(rec.spike_times)) this.spikes[ch] = rec.spike_times[ch].slice().sort((a, b) => a - b);
      // run-3 pass (spikeclip=1): level run 3's spike_times hold all 40 s, the frames stop 0.5 s after the flagpole;
      // spikes after the last frame are dropped (nothing may count or show them)
      if (opts.clipSpikes) {
        this.spikesClipped = 0;
        for (const ch of Object.keys(this.spikes)) {
          const k = this.spikes[ch].filter((t) => t <= this.t1 + 1e-9);
          this.spikesClipped += this.spikes[ch].length - k.length;
          this.spikes[ch] = k;
        }
      }
    } else {
      this.frames.forEach((f) => (f.spk || []).forEach((c, j) => { for (let k = 0; k < c; k++) this.spikes[this.channels[j]].push(f.t); }));
    }

    // per-enemy cumulative walked distance (mm) for the walk animation
    this.enemyDist = this.enemyIds.map(() => new Float64Array(this.n));
    this.enemyIds.forEach((_, e) => {
      let d = 0;
      for (let i = 1; i < this.n; i++) {
        const a = this.frames[i - 1].enemies?.[e], b = this.frames[i].enemies?.[e];
        if (a && b) d += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        this.enemyDist[e][i] = d;
      }
    });
    // coin touch/collect times
    this.coinTimes = this.coinIds.map((_, c) => {
      let touch = null, gone = null;
      for (const f of this.frames) {
        const s = f.coins?.[c] ?? 0;
        if (s >= 1 && touch === null) touch = f.t;
        if (s >= 2 && gone === null) gone = f.t;
      }
      return { touch, gone };
    });
    // smoothed camera track (zero-phase exponential smoothing of the fly's x), so the scroll stays calm in a hop
    const raw = this.frames.map((f) => f.root[0]);
    const a = 1 - Math.exp(-this.dt / (opts.camTau ?? 0.12));
    const fwd = new Float64Array(this.n), out = new Float64Array(this.n);
    // camEdge (v2): start each pass from its steady state for the speed at that end (lag = v dt (1-a)/a), so the
    // track does not run ahead of the fly in the first frames
    const m = Math.min(this.n - 1, Math.max(1, Math.round(0.1 / this.dt)));
    const lag = (v) => (opts.camEdge ? v * this.dt * (1 - a) / a : 0);
    const v0 = (raw[m] - raw[0]) / (m * this.dt), v1 = (raw[this.n - 1] - raw[this.n - 1 - m]) / (m * this.dt);
    fwd[0] = raw[0] - lag(v0);
    for (let i = 1; i < this.n; i++) fwd[i] = fwd[i - 1] + a * (raw[i] - fwd[i - 1]);
    out[this.n - 1] = fwd[this.n - 1] + lag(v1);
    for (let i = this.n - 2; i >= 0; i--) out[i] = out[i + 1] + a * (fwd[i] - out[i + 1]);
    this.camTrack = out;
    // the fly's depth (sim y, mm), zero-phase smoothed (tau 0.3 s): the depth-of-field focus plane follows it (a real
    // fly wanders up to 30 mm off the walking line in run 1; each jump moves it 13-15 mm sideways)
    // run-2 pass (causal=1): a forward-only (causal) smoothing, so the focus plane never moves before a jump
    this.depthTrack = opts.causalDepth ? smoothForward(this.frames.map((f) => f.root[1]), this.dt, 0.3)
      : smoothZeroPhase(this.frames.map((f) => f.root[1]), this.dt, 0.3);
    // how far the fly and the walking enemies leave the walking line (max |y|, mm)
    let offFly = 0, offEnemy = 0;
    for (const f of this.frames) {
      offFly = Math.max(offFly, Math.abs(f.root[1]));
      for (const e of f.enemies || []) if (e && e[4] === 1) offEnemy = Math.max(offEnemy, Math.abs(e[1]));
    }
    this.offLine = { fly: offFly, enemies: offEnemy };
    // on-screen walking direction of each enemy (+1 toward +x = screen right, -1 = screen left); frames without
    // motion take the nearest walking direction (the next one before it starts, the last one after it stops);
    // zero-phase smoothed (tau 0.1 s) so a turn is gradual. Used by the v2 look to face the enemy where it goes.
    this.enemyDir = this.enemyIds.map((_, e) => {
      const d = new Float64Array(this.n);
      let last = 0;
      for (let i = 1; i < this.n; i++) {
        const p = this.frames[i - 1].enemies?.[e], q = this.frames[i].enemies?.[e];
        const dx = p && q ? q[0] - p[0] : 0;
        if (Math.abs(dx) > 1e-6) last = Math.sign(dx);
        d[i] = last;
      }
      const first = d.find((v) => v !== 0) || -1;
      for (let i = 0; i < this.n && d[i] === 0; i++) d[i] = first;
      return smoothZeroPhase(d, this.dt, 0.1);
    });
    // run-2 pass: the sky stripes' shift (deg, per frame "sky"; sky_drift) and our mapping's walking command (per frame
    // "walk" = [command, fraction]; walk_command every 10 ms)
    this.skyDrift = rec.sky_drift || null;
    this.sky = this.frames.some((f) => Number.isFinite(f.sky)) ? Float64Array.from(this.frames, (f) => (Number.isFinite(f.sky) ? f.sky : 0)) : null;
    this.walkCmd = rec.walk_command && Array.isArray(rec.walk_command.t) ? rec.walk_command : null;
    this.hasWalk = !!this.walkCmd || this.frames.some((f) => Array.isArray(f.walk));
  }

  // the stripes' shift at sim time t (deg, front to back): linear between the recorded frames (the drift is linear in
  // time inside a window and held outside, so this equals the recording's formula); 0 without sky data
  skyAt(t) {
    if (!this.sky) return 0;
    const { i, f } = this.locate(t);
    const j = Math.min(this.n - 1, i + 1);
    return this.sky[i] + (this.sky[j] - this.sky[i]) * f;
  }

  // true while the stripes move (inside a recorded drift window)
  driftOn(t) {
    const w = this.skyDrift && this.skyDrift.windows_s;
    if (!w) return false;
    for (const [a, b] of w) if (t >= a && t < b) return true;
    return false;
  }

  // our mapping's command in force at sim time t: {mode: 1 forward | 0 stand | -1 backward, frac}. From walk_command
  // (a decision at t_i holds for [t_i, t_i + 10 ms)); before the first decision the fly stands; else the frame's "walk"
  walkAt(t) {
    const w = this.walkCmd;
    if (w) {
      const T = w.t;
      if (!T.length || t < T[0]) return { mode: 0, frac: 0 };
      let lo = 0, hi = T.length - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (T[m] <= t) lo = m; else hi = m; }
      const i = T[hi] <= t ? hi : lo;
      return { mode: w.mode[i], frac: w.frac[i] };
    }
    const { fa } = this.locate(t);
    const a = fa.walk || [0, 0];
    return { mode: a[0], frac: a[1] };
  }

  // run-3 pass: coin c's moment from the frames' coin states (level run 3: 0 present, 1 our sugar input on in this bin,
  // 2 used up). T = its first state-1 frame; state-1 gaps up to `gap` s (from one state-1 frame to the next) are bridged;
  // Tend = the first state-2 frame (used up) or, when no state 2 follows, the last state-1 frame of that run. Returns
  // {T, Tend, usedUp, bridged: [[a, b]], later: [[a, b]] (state-1 runs after a longer gap: not part of the moment)}
  coinWindow(c, gap = 0.05) {
    const fr = this.frames, n = this.n;
    const st = (i) => fr[i].coins?.[c] ?? 0;
    let i0 = -1;
    for (let i = 0; i < n; i++) if (st(i) === 1) { i0 = i; break; }
    if (i0 < 0) return null;
    let last = i0, end = null, stop = n;
    const bridged = [];
    for (let i = i0 + 1; i < n; i++) {
      const s = st(i);
      if (s === 2) { end = i; stop = i; break; }
      if (s !== 1) continue;
      const g = fr[i].t - fr[last].t;
      if (g > 1.5 * this.dt) {
        if (g > gap + 1e-6) { stop = i; break; }
        bridged.push([fr[last].t, fr[i].t]);
      }
      last = i;
    }
    const later = [];
    for (let i = stop; i < n && end === null; i++) {
      if (st(i) !== 1) continue;
      const l = later[later.length - 1];
      if (l && fr[i].t - l[1] <= 1.5 * this.dt) l[1] = fr[i].t; else later.push([fr[i].t, fr[i].t]);
    }
    return { T: fr[i0].t, Tend: end !== null ? fr[end].t : fr[last].t, usedUp: end !== null, bridged, later };
  }

  // first times of the recording's events of a type (e.g. 'jump_start', 'coin_touch'); spikes by channel prefix
  eventTimes(type, channelPrefix = null) {
    const ev = this.rec.events || [];
    return ev.filter((e) => e.type === type && (!channelPrefix || String(e.channel || '').startsWith(channelPrefix)))
      .map((e) => e.t).sort((a, b) => a - b);
  }

  locate(t) {
    const tt = Math.min(this.t1, Math.max(this.t0, t));
    let i;
    if (this.uniform) {
      i = Math.min(this.n - 2, Math.max(0, Math.floor((tt - this.t0) / this.dt)));
    } else {
      let lo = 0, hi = this.n - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (this.frames[m].t <= tt) lo = m; else hi = m; }
      i = Math.min(lo, this.n - 2);
    }
    const fa = this.frames[i], fb = this.frames[i + 1] || fa;
    const span = fb.t - fa.t;
    const f = span > 0 ? Math.min(1, Math.max(0, (tt - fa.t) / span)) : 0;
    return { i, f, fa, fb, t: tt };
  }

  sample(t) {
    const { i, f, fa, fb, t: tt } = this.locate(t);
    const ra = fa.root, rb = fb.root;
    const pos = [ra[0] + (rb[0] - ra[0]) * f, ra[1] + (rb[1] - ra[1]) * f, ra[2] + (rb[2] - ra[2]) * f];
    qa.set(ra[4], ra[5], ra[6], ra[3]);
    qb.set(rb[4], rb[5], rb[6], rb[3]);
    qa.slerp(qb, f);
    const angles = {};
    const A = fa.q || [], Bq = fb.q || A;
    for (let j = 0; j < this.jointNames.length; j++) angles[this.jointNames[j]] = A[j] + ((Bq[j] ?? A[j]) - A[j]) * f;
    const enemies = this.enemyIds.map((id, e) => {
      const a = fa.enemies?.[e], b = fb.enemies?.[e] || a;
      if (!a) return null;
      let dyaw = b[3] - a[3];
      while (dyaw > Math.PI) dyaw -= 2 * Math.PI;
      while (dyaw < -Math.PI) dyaw += 2 * Math.PI;
      const d0 = this.enemyDist[e][i], d1 = this.enemyDist[e][Math.min(this.n - 1, i + 1)];
      const moving = d1 - d0 > 1e-6 ? 1 : 0;
      const dirA = this.enemyDir[e][i], dirB = this.enemyDir[e][Math.min(this.n - 1, i + 1)];
      return { id, x: a[0] + (b[0] - a[0]) * f, y: a[1] + (b[1] - a[1]) * f, z: a[2] + (b[2] - a[2]) * f,
        yaw: a[3] + dyaw * f, state: f < 0.5 ? a[4] : b[4], dist: d0 + (d1 - d0) * f, walkWeight: this.walkWeight(e, i, f), t: tt, moving,
        screenDir: dirA + (dirB - dirA) * f };
    });
    const coins = this.coinIds.map((id, c) => ({ id, state: (f < 0.999 ? fa.coins?.[c] : fb.coins?.[c]) ?? 0, ...this.coinTimes[c] }));
    const j = Math.min(this.n - 1, i + 1);
    const cam = this.camTrack[i] + (this.camTrack[j] - this.camTrack[i]) * f;
    const depth = this.depthTrack[i] + (this.depthTrack[j] - this.depthTrack[i]) * f;
    return { t: tt, pos, quat: qa.clone(), angles, enemies, coins, camX: cam, depth, loom: fa.loom || null };
  }

  // smooth idle<->walk blend: fraction of 'moving' frames in a +-40 ms window
  walkWeight(e, i, f) {
    const w = Math.max(1, Math.round(0.04 / this.dt));
    let mv = 0, cnt = 0;
    for (let k = i - w; k <= i + w; k++) {
      if (k < 1 || k >= this.n) continue;
      cnt += 1;
      if (this.enemyDist[e][k] - this.enemyDist[e][k - 1] > 1e-6) mv += 1;
    }
    return cnt ? mv / cnt : 0;
  }

  // spikes of a channel in (ta, tb]
  spikesIn(ch, ta, tb) {
    const s = this.spikes[ch] || [];
    let lo = 0, hi = s.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (s[m] <= ta) lo = m + 1; else hi = m; }
    const out = [];
    for (let k = lo; k < s.length && s[k] <= tb; k++) out.push(s[k]);
    return out;
  }

  // leaky trace of a set of channels at time t (tau in s)
  trace(chs, t, tau) {
    let a = 0;
    for (const ch of chs) for (const s of this.spikesIn(ch, t - 8 * tau, t)) a += Math.exp(-(t - s) / tau);
    return a;
  }
}
