// The v2 side camera as pure functions of sim time (render mode stays deterministic). Shared by main.js and the
// local node checks. Run-1 fix pass (2026-11-02, game/RUN1_FIX_NOTES.txt):
//   F1  coin close-up: the focus is the head centre itself (x and height), so the head holds still on screen while the
//       body walks; closetau > 0 adds a zero-phase smoothing of that track (sim seconds; 0 = locked).
//   F9  jumps (real runs, jumpcam=causal): nothing about a leap enters the camera before its escape-neuron (GF) spike.
//       The follow track is the zero-phase smoothing of a jump-free x (each leap replaced by the walking pace, its
//       displacement added back after it), so it cannot pan ahead of a jump. From the spike on, the camera pans by a
//       designed curve: part of the leap during the leap, a hold while the dodged enemy is still on screen, then the
//       rest. The pull-out stays (pulljump); pullfit raises it per jump just enough that the fly's whole leap and the
//       incoming enemy both stay fully in frame from the spike until the enemy has popped.
//   Intro: an establishing shot (intro=1): wide on the whole level, then an ease into the normal framing.
// Run-2 pass (2026-11-02, game/RUN2_BUILD_NOTES.txt):
//   T5  pullstart=entry: each enemy's pull-out starts when it enters the frame (or at its escape spike, if earlier) and
//       eases out by pulljump over pullin; the same rule for every enemy of a real or scrambled run, so nothing before a
//       spike hints at a jump. A jump that needs more room gets it from its spike on (an extra pull-out on the same
//       C1 curve as the pan), never before. causal=1 also starts every push-in at its event (hit, coin touch, spike).
//   T1  fitClose(): the coin close-up keeps the lock on the eye but is framed so the coin's top stays coinmargin px
//       inside the frame top: the eye moves down first (to closeymax), then the zoom eases off.
//   T3  wideHold(): the intro's hold pushes in about the frame centre (intropush=centre), so the castle stays in frame.
import { clamp, smoother, smoothstep } from './util.js';

const S = (x) => smoother(x);
const S1 = (x) => { const t = clamp(x, 0, 1); return t * t * (3 - 2 * t); };   // the leap pan: C1, quicker mid-way

// zero-phase exponential smoothing (forward, then backward); edge: start each pass from its steady state for the speed
// at that end (as Recording.camTrack, so the track does not run ahead of or behind the fly in the first frames)
export function zeroPhaseEdge(raw, dt, tau, edge = true) {
  const n = raw.length;
  const out = new Float64Array(n);
  if (!(tau > 0) || n < 3) { out.set(raw); return out; }
  const a = 1 - Math.exp(-dt / tau);
  const fwd = new Float64Array(n);
  const m = Math.min(n - 1, Math.max(1, Math.round(0.1 / dt)));
  const lag = (v) => (edge ? (v * dt * (1 - a)) / a : 0);
  const v0 = (raw[m] - raw[0]) / (m * dt), v1 = (raw[n - 1] - raw[n - 1 - m]) / (m * dt);
  fwd[0] = raw[0] - lag(v0);
  for (let i = 1; i < n; i++) fwd[i] = fwd[i - 1] + a * (raw[i] - fwd[i - 1]);
  out[n - 1] = fwd[n - 1] + lag(v1);
  for (let i = n - 2; i >= 0; i--) out[i] = out[i + 1] + a * (fwd[i] - out[i + 1]);
  return out;
}

// rotate v [x, y, z] by the unit quaternion q given as w, x, y, z
function qrot(w, x, y, z, v) {
  const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}

export class CameraPath {
  // o: {rec, game, P, level, B, viewW, viewH, W, H, flyX, groundFrac, anchorH, pitch, zoomClose, realRun, pullJumps,
  //     camEdge, headLocal: [x, y, z] head centre in the thorax frame (sim axes, mm), flyHalfW, enemyHalfW, popDur}
  constructor(o) {
    Object.assign(this, o);
    const rec = o.rec;
    this.n = rec.n;
    this.dt = rec.dt;
    this.t0 = rec.t0;
    this.cosP = Math.cos(o.pitch || 0);
    this.sinP = Math.sin(o.pitch || 0);
    this.x = Float64Array.from(rec.frames, (f) => f.root[0]);
    this.mode = o.P.jumpcam === 'zerophase' || !(o.realRun && o.game.jumps.length) ? 'zerophase' : 'causal';
    this.jumps = [];
    this.buildHead();
    this.buildFollow();
    this.buildPushes();
  }

  // value of a series sampled on the recording's frame grid, at sim time t (linear)
  at(arr, t) {
    const u = (t - this.t0) / this.dt;
    if (u <= 0) return arr[0];
    if (u >= this.n - 1) return arr[this.n - 1];
    const i = Math.floor(u), f = u - i;
    return arr[i] + (arr[i + 1] - arr[i]) * f;
  }

  // ---- F1: the head centre's track (three.js axes: X along the level, Y up, Z toward the camera) ----------------
  buildHead() {
    const hl = this.headLocal || [0.27, 0, 0.06];
    const n = this.n, hx = new Float64Array(n), hy = new Float64Array(n), hz = new Float64Array(n);
    this.rec.frames.forEach((f, i) => {
      const r = f.root, p = qrot(r[3], r[4], r[5], r[6], hl);
      hx[i] = r[0] + p[0]; hy[i] = r[2] + p[2]; hz[i] = -(r[1] + p[1]);
    });
    const tau = Number.isFinite(this.P.closetau) ? this.P.closetau : 0;
    this.head = tau > 0 ? [zeroPhaseEdge(hx, this.dt, tau, false), zeroPhaseEdge(hy, this.dt, tau, false), zeroPhaseEdge(hz, this.dt, tau, false)]
      : [hx, hy, hz];
  }

  headAt(t, out) {
    const v = { x: this.at(this.head[0], t), y: this.at(this.head[1], t), z: this.at(this.head[2], t) };
    if (out) { out.x = v.x; out.y = v.y; out.z = v.z; return out; }
    return v;
  }

  // ---- F9: follow track -----------------------------------------------------------------------------------------
  buildFollow() {
    const { rec, P } = this;
    if (this.mode !== 'causal') { this.base = rec.camTrack; return; }
    const xs = (t) => this.at(this.x, t);
    const ev = rec.rec.events || [];
    const gfAll = rec.eventTimes('spike', 'GF');
    const settle = Number.isFinite(P.leapsettle) ? P.leapsettle : 0.35;
    for (const j of this.game.jumps) {
      const e = ev.find((x) => x.type === 'spike' && String(x.channel || '').startsWith('GF') && x.enemy !== undefined &&
        String(x.enemy) === String(j.enemy) && x.t <= j.t + 1e-9);
      const before = gfAll.filter((g) => g <= j.t + 1e-9 && j.t - g < 0.1);
      const ts = e ? e.t : before.length ? before[before.length - 1] : j.t - 0.003;
      const tj = j.t;
      const v = (xs(tj) - xs(tj - 0.25)) / 0.25;                       // walking pace before the jump
      const tSet = tj + settle;                                         // after the leap, the slide and the recovery
      const D = xs(tSet) - (xs(tj) + v * (tSet - tj));                  // the leap's displacement against that pace
      // the leap's end: where the fly first comes within 0.5 mm of its farthest point back (the fit tries a few pan
      // lengths around it)
      let xmin = Infinity;
      for (let t = tj; t <= Math.min(tj + 0.3, tSet); t += 0.001) xmin = Math.min(xmin, xs(t));
      let tL = tj + 0.08;
      for (let t = tj; t <= Math.min(tj + 0.3, tSet); t += 0.001) if (xs(t) <= xmin + 0.5) { tL = t; break; }
      const en = this.game.enemies.find((x) => x.id === j.enemy) || null;
      this.jumps.push({ ts, tj, tSet, v, D, tL, tA: Math.max(tL, ts + 0.04), land: j.land, enemy: j.enemy, en, a: 0.6, amp: P.pulljump * P.push });
    }
    this.jumps.sort((p, q) => p.ts - q.ts);
    // jump-free x: inside a leap the walking pace goes on; after it, the leap's displacement is taken out
    const n = this.n, xt = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const t = this.t0 + i * this.dt;
      let off = 0, val = null;
      for (const J of this.jumps) {
        if (t >= J.tSet) off += J.D;
        else if (t >= J.tj) { val = xs(J.tj) + J.v * (t - J.tj) - off; break; }
        else break;
      }
      xt[i] = val !== null ? val : this.x[i] - off;
    }
    this.xFree = xt;
    this.base = zeroPhaseEdge(xt, this.dt, P.camtau, this.camEdge !== false);
  }

  // the camera's pan response to jump J at sim time t (0 before its spike, 1 once caught up): a share a of the leap
  // during the leap (C1 ease from the spike to tA), a hold while the dodged enemy is on screen, the rest after it
  gOf(J, t) {
    if (t <= J.ts) return 0;
    const hold = J.tH ?? (J.tA + 0.2);
    return J.a * S1((t - J.ts) / Math.max(1e-3, J.tA - J.ts)) + (1 - J.a) * S((t - hold) / Math.max(1e-3, J.T2 ?? 0.5));
  }

  // the follow anchor (the point the camera keeps at flyX from the left) at sim time t; s = rec.sample(t) (fallback)
  camX(t, s = null) {
    if (this.mode !== 'causal') return s ? s.camX : this.at(this.base, t);
    let c = this.at(this.base, t);
    for (const J of this.jumps) c += J.D * this.gOf(J, t);
    return c;
  }

  // ---- zoom: push-ins (amp > 0) and pull-outs (amp < 0) around the recording's events ---------------------------
  // T5: with pullstart=entry (or spike) the jump pull-outs are not made here but by setEnemyPulls(), once the enemies'
  // frame entries are known; causal=1 starts each push-in at its event (the fix pass started them 0.12-0.18 s early)
  get entryPulls() { return this.P.pullstart === 'entry' || this.P.pullstart === 'spike'; }

  buildPushes() {
    const { rec, P, game } = this;
    this.pushes = [];
    if (!(P.push > 0) || !this.camera2) return;
    const causal = P.causal > 0;
    let jumps = rec.eventTimes('jump_start');
    if (!jumps.length) jumps = rec.eventTimes('spike', 'GF').filter((t, i, a) => i === 0 || t - a[i - 1] > 0.3);
    const gf = rec.eventTimes('spike', 'GF');
    for (const tj of jumps) {
      const t0 = Math.min(tj, ...gf.filter((g) => g <= tj && tj - g < 0.1));   // the spike just before the jump, if any
      if (this.pullJumps) {
        if (this.entryPulls) continue;                                         // setEnemyPulls() (T5)
        const J = this.jumps.find((x) => Math.abs(x.tj - tj) < 1e-6) || null;
        const p = { a: t0 - 0.30, b: t0 + 0.02, c: t0 + 0.34, d: t0 + 0.80, amp: -P.pulljump * P.push, jump: J };
        if (J) J.push = p;
        this.pushes.push(p);
      } else if (causal) this.pushes.push({ a: t0, b: t0 + 0.16, c: t0 + 0.30, d: t0 + 0.62, amp: P.pushjump * P.push, why: 'jump' });
      else this.pushes.push({ a: t0 - 0.16, b: t0 + 0.06, c: t0 + 0.30, d: t0 + 0.62, amp: P.pushjump * P.push });
    }
    if (!(P.closeup > 0)) for (const tc of rec.eventTimes('coin_touch')) {
      this.pushes.push(causal ? { a: tc, b: tc + 0.18, c: tc + 0.50, d: tc + 0.85, amp: P.pushcoin * P.push, why: 'coin' }
        : { a: tc - 0.18, b: tc + 0.05, c: tc + 0.50, d: tc + 0.85, amp: P.pushcoin * P.push });
    }
    if (P.hitfx > 0) for (const h of game.hits) {
      this.pushes.push(causal ? { a: h.t, b: h.t + 0.12, c: h.t + 0.25, d: h.t + 0.55, amp: P.pushhit * P.push, why: 'hit' }
        : { a: h.t - 0.12, b: h.t + 0.03, c: h.t + 0.25, d: h.t + 0.55, amp: P.pushhit * P.push });
    }
  }

  // T5: one pull-out per enemy that walked (real and scrambled runs alike), from its frame entry in the camera without
  // this rule (or its escape spike, if that is earlier; pullstart=spike: the spike, or the entry for an enemy with no
  // jump), easing out by pulljump over pullin sim s, held until the enemy is gone (its pop, or its exit), then back in
  // over 0.46 s. list: [{enemy, enter (sim s or null), ts (spike or null), gone (sim s), J (jump or null)}]
  setEnemyPulls(list) {
    const P = this.P;
    this.pulls = [];
    if (!this.entryPulls || !(P.push > 0) || !this.camera2 || !(P.pulljump > 0) || !this.realRun) return;
    for (const it of list) {
      const cands = [];
      if (P.pullstart === 'entry' && Number.isFinite(it.enter)) cands.push(it.enter);
      if (Number.isFinite(it.ts)) cands.push(it.ts);
      if (P.pullstart === 'spike' && !Number.isFinite(it.ts) && Number.isFinite(it.enter)) cands.push(it.enter);
      if (!cands.length) continue;
      const a = Math.min(...cands);
      const c = Math.max(a + Math.max(0.05, P.pullin), (Number.isFinite(it.gone) ? it.gone : a + 0.8) + 0.1);
      const p = { a, b: a + Math.max(0.02, P.pullin), c, d: c + 0.46, amp: -P.pulljump * P.push, enemy: it.enemy, why: 'enemy ' + it.enemy };
      this.pushes.push(p);
      this.pulls.push(p);
      if (it.J) it.J.push = p;
    }
  }

  zoomAt(t) {
    let zin = 0, zout = 0;
    for (const p of this.pushes) {
      const w = Math.min(S((t - p.a) / (p.b - p.a)), 1 - S((t - p.c) / (p.d - p.c)));
      if (p.amp >= 0) zin = Math.max(zin, p.amp * w); else zout = Math.max(zout, -p.amp * w);
    }
    return (1 + zin) / (1 + zout);
  }

  // ---- F9: fit each jump's pan (a) and pull-out (amp) so the fly and the incoming enemy stay in frame -----------
  // enemyAt(J, t) -> {x, half, on} (on = drawn: walking and not popped yet); popEnd(J) -> sim time it is gone;
  // enemyFrom(J) (run-2 pass, optional) -> sim time from which the enemy has to stay in frame: its entry into the frame
  // without this jump's moves (88201's early jump: the enemy is still far away at the spike and enters 0.9 s later)
  fitJumps(enemyAt, popEnd, enemyFrom = null) {
    const P = this.P;
    this.fit = [];
    if (this.mode !== 'causal') return;
    const mL = Number.isFinite(P.jumpmargin) ? P.jumpmargin : 0.025, mR = mL;
    const amp0Of = () => P.pulljump;
    const fh = this.flyHalfW || 2.0;
    for (const J of this.jumps) {
      J.tH = Math.max(J.tL + 0.02, popEnd(J));
      J.T2 = Number.isFinite(P.catchup) ? P.catchup : 0.5;
      if (J.push) { J.push.c = Math.max(J.push.c, J.tH + 0.1); J.push.d = J.push.c + 0.46; }
      // T5 (entry pulls): the base pull-out (from the entry) keeps pulljump; any extra the leap needs starts at the
      // spike, on the pan's curve (pushX), so nothing before the spike depends on the jump
      if (this.entryPulls && J.push) {
        J.pushX = { a: J.ts, b: J.ts + 0.08, c: J.push.c, d: J.push.d, amp: J.push.amp, jumpExtra: true, why: 'jump extra ' + J.enemy };
        this.pushes.push(J.pushX);
      }
      const t1 = J.tH + J.T2 + 0.05, step = 0.002;
      const grid = [];
      const eFrom = enemyFrom ? Math.max(J.ts, enemyFrom(J) ?? J.ts) : J.ts;
      J.enemyFrom = eFrom;
      for (let t = J.ts; t <= t1; t += step) {
        const e = t >= eFrom - 1e-9 ? enemyAt(J, t) : null;
        grid.push({ t, x: this.at(this.x, t), e, base: this.camX(t) - J.D * this.gOf(J, t) });
      }
      // rX (entry pulls): how long the extra pull-out takes from the spike (null = as long as the pan); a quick
      // reaction (70-100 ms of sim time) when the leap outruns the pan
      const setParams = (a, amp, tA, rX = null) => {
        J.a = a;
        J.tA = tA;
        if (J.pushX) { J.pushX.amp = -amp * P.push; J.pushX.b = Math.max(J.ts + 0.02, rX === null ? tA : J.ts + rX); }
        else if (J.push) J.push.amp = -amp * P.push;
      };
      // run-2 pass: an enemy that is still walking in at the spike (its right edge past the margin, 88201 e3) may not be
      // pushed further out by the camera's reaction, but it need not be inside the margin before it has walked in
      let eRef = 1 - mR;
      {
        setParams(0, amp0Of(), J.tA);
        const g0 = grid.find((g) => g.e && g.e.on);
        if (g0) {
          const vw = this.viewW / this.zoomAt(g0.t), c = g0.base + J.D * this.gOf(J, g0.t);
          eRef = Math.max(1 - mR, this.flyX + (g0.e.x + g0.e.half - c) / vw + 0.002);
        }
      }
      J.enemyRef = eRef;
      const margins = (a, amp, tA, rX = null) => {
        setParams(a, amp, tA, rX);
        let worst = Infinity, wFly = Infinity, wEn = Infinity;
        for (const g of grid) {
          const vw = this.viewW / this.zoomAt(g.t);
          const c = g.base + J.D * this.gOf(J, g.t);
          const mf = this.flyX + (g.x - fh - c) / vw - mL;
          wFly = Math.min(wFly, mf);
          worst = Math.min(worst, mf);
          if (g.e && g.e.on) {
            const me = eRef - (this.flyX + (g.e.x + g.e.half - c) / vw);
            wEn = Math.min(wEn, me);
            worst = Math.min(worst, me);
          }
        }
        return { worst, wFly, wEn };
      };
      // the pan length: from the spike to the leap's end, give or take a little
      const tAs = [-0.03, -0.015, 0, 0.015, 0.03, 0.05].map((d) => Math.max(J.ts + 0.04, J.tL + d)).filter((x) => x < J.tH);
      const amp0 = P.pulljump, ampMax = P.pullfit > 0 ? Math.max(amp0, Number.isFinite(P.pullmax) ? P.pullmax : 0.6) : amp0;
      const rXs = J.pushX ? [null, 0.1, 0.07] : [null];
      let best = null;
      for (let amp = amp0; amp <= ampMax + 1e-9; amp += 0.01) {
        let bA = null;
        for (const rX of rXs) {
          for (const tA of tAs) {
            for (let a = 0; a <= 1.0001; a += 0.01) {
              const m = margins(a, amp, tA, rX);
              if (!bA || m.worst > bA.m.worst + 1e-9) bA = { a, tA, rX, m };
            }
          }
          if (bA.m.worst >= 0) break;                       // the slower reaction is enough
        }
        if (!best || bA.m.worst > best.m.worst) best = { amp, ...bA };
        if (bA.m.worst >= 0) { best = { amp, ...bA }; break; }
        if (!(P.pullfit > 0)) break;
      }
      J.a = best.a;
      J.tA = best.tA;
      J.amp = best.amp;
      J.rX = best.rX;
      if (J.pushX) { J.pushX.amp = -best.amp * P.push; J.pushX.b = Math.max(J.ts + 0.02, best.rX === null ? best.tA : J.ts + best.rX); }
      else if (J.push) J.push.amp = -best.amp * P.push;
      this.fit.push({ enemy: J.enemy, spike: +J.ts.toFixed(4), jump: +J.tj.toFixed(4), panEnd: +J.tA.toFixed(4),
        hold: +J.tH.toFixed(4), catchup: J.T2, leap: +J.D.toFixed(2), a: +best.a.toFixed(2), pull: +best.amp.toFixed(2),
        pullStart: J.push ? +J.push.a.toFixed(4) : null, pullBase: J.pushX ? P.pulljump : null,
        pullRamp: J.pushX ? +(J.pushX.b - J.ts).toFixed(3) : null,
        marginFly: +best.m.wFly.toFixed(3), marginEnemy: +best.m.wEn.toFixed(3), enemyRef: +J.enemyRef.toFixed(4), ok: best.m.worst >= 0 });
    }
  }

  // ---- T1: the coin close-up's framing -----------------------------------------------------------------------------
  // dTop = how far the coin's top sits above the lock point (mm, screen up) while the close-up holds (it rides with the
  // lock point, so it is constant). Returns {zoom, closey}: the lock point stays locked; it moves down from closey
  // (up to closeymax), then the zoom eases, until the coin's top is coinmargin px (at H) under the frame top.
  // check(zoom, closey) (optional) -> the smallest margin (px) over the whole close-up, from the coin's actual track
  // (a coin that is not licked stops riding with the head when the touch ends, while the camera still holds on the eye
  // for 20 ms and then eases out): the framing is then tightened in small steps until that margin holds too
  fitClose(dTop, check = null) {
    const P = this.P, H = this.H;
    const zc = this.zoomClose, y0 = P.closey;
    const out = { zoom: zc, closey: y0, dTop, fitted: false };
    if (!(P.coinfit > 0) || !Number.isFinite(dTop)) return out;
    const mPx = (P.coinmargin * H) / 1080;
    const marginAt = (zoom, cy) => H * cy - (dTop * H * zoom) / this.viewH;     // px from the coin's top to the frame top
    const yMax = Math.max(y0, P.closeymax);
    let zoom = zc, cy = y0;
    if (marginAt(zc, y0) < mPx) {
      cy = (mPx + (dTop * H * zc) / this.viewH) / H;
      if (cy > yMax) { cy = yMax; zoom = Math.min(zc, Math.max(1, ((H * cy - mPx) * this.viewH) / (dTop * H))); }
    }
    let worst = check ? check(zoom, cy) : null;
    for (let i = 0; check && i < 80 && worst < mPx; i++) {
      if (cy < yMax - 1e-9) cy = Math.min(yMax, cy + Math.max(0.002, (mPx - worst) / H));
      else zoom = Math.max(1, zoom * 0.985);
      worst = check(zoom, cy);
    }
    return { zoom, closey: cy, dTop, fitted: zoom !== zc || cy !== y0, worstPx: worst };
  }

  // ---- run-3 pass (closefit=whole): the close-up framed to hold the whole coin. In level run 3 the coin is a fixed
  // sensor volume resting on the ground (2.1 mm across) and the fly's head or a foot is in it, so the frame keeps the
  // coin's top cointop px under the frame top (clear of the 4-row label stack) and the ground under it groundmargin px
  // above the frame bottom (a touching foot stays in frame; the drain reaches the coin's bottom), with the lock on the
  // eye kept (the eye may sit anywhere between; as near closey as the coin allows) and the zoom as close as zoomClose.
  // dTop / dBot = the most the coin's top sits above the lock point and the lock point above the ground (mm, screen up)
  // over the close-up; check(zoom, closey) (optional) -> the worst margin deficit (px, >= 0 = holds) over the actual
  // frames, eases included: the framing is then widened in 1.5% zoom steps until it holds
  fitWhole(dTop, dBot, check = null) {
    const P = this.P, H = this.H;
    const zc = this.zoomClose;
    const a = (Number.isFinite(P.cointop) ? P.cointop : 190) / 1080, b = (Number.isFinite(P.groundmargin) ? P.groundmargin : 70) / 1080;
    const place = (zoom) => {
      const vh = this.viewH / zoom;
      const lo = a + dTop / vh, hi = 1 - b - dBot / vh;
      return clamp(P.closey, lo, Math.max(lo, hi));
    };
    let zoom = Math.max(1, Math.min(zc, (this.viewH * (1 - a - b)) / Math.max(1e-6, dTop + dBot)));
    let cy = place(zoom);
    let worst = check ? check(zoom, cy) : null;
    for (let i = 0; check && i < 80 && worst < 0 && zoom > 1; i++) {
      zoom = Math.max(1, zoom * 0.985);
      cy = place(zoom);
      worst = check(zoom, cy);
    }
    return { zoom, closey: cy, dTop, dBot, fitted: true, whole: true, worstPx: worst };
  }

  // ---- T3: the intro's wide frame during the hold: Wd (the wide shot) pushed in by share k about its centre
  // (intropush=centre) - the castle at the right edge stays in frame; intropush=fly returns Wd unchanged (the fix pass
  // pushes in toward the fly through the intro weight instead)
  wideHold(Wd, k) {
    if (this.P.intropush !== 'centre' || !(k > 0)) return Wd;
    const s = 1 - k;
    return { cx: Wd.cx, cy: Wd.cy, vw: Wd.vw * s, vh: Wd.vh * s };
  }

  // ---- the frame at sim time t: {cx, cy, vw, vh, zoom, sf} (cy = the frame centre along the screen's up direction)
  // close = {w, F} (coin close-up weight and focus); intro = {w (1 = wide), wide: {cx, cy, vw, vh}}
  frame(t, s = null, close = null, intro = null) {
    const { viewW, viewH, flyX, groundFrac, anchorH, level, B, P } = this;
    let zoom = this.zoomAt(t);
    let vw = viewW / zoom, vh = viewH / zoom;
    const xLo = (level.bounds?.x_min ?? 0) * B + vw / 2, xHi = (level.bounds?.x_max ?? 40) * B - vw / 2;
    const cam = this.camX(t, s);
    let cx = clamp(cam + (0.5 - flyX) * vw, xLo, Math.max(xLo, xHi));
    let cy = anchorH - (groundFrac + anchorH / viewH - 0.5) * vh;        // the anchor keeps its screen height
    let sf = 1;
    if (close && close.w > 0) {
      const w = close.w, F = close.F;
      const zc = Number.isFinite(close.zoom) ? close.zoom : this.zoomClose;    // T1: per-moment fit (fitClose)
      const yc = Number.isFinite(close.y) ? close.y : P.closey;
      const hF = F.y * this.cosP - F.z * this.sinP;                       // F along the screen's up direction
      const uF = (F.x - cx) / vw, vF = (hF - cy) / vh;                     // F's place in the follow framing
      zoom = Math.exp(Math.log(zoom) + (Math.log(zc) - Math.log(zoom)) * w);
      vw = viewW / zoom; vh = viewH / zoom;
      cx = F.x - (uF + (P.closex - 0.5 - uF) * w) * vw;
      cy = hF - (vF + (0.5 - yc - vF) * w) * vh;
      if (P.closeshadow > 1) sf = 1 + (Math.min(Math.max(zoom, 1), P.closeshadow) - 1) * w;
    }
    if (intro && intro.w > 0) {
      // ease from the wide establishing frame: zoom in log space, the fly's anchor glides on screen
      const w = intro.w, Wd = intro.wide;
      const ax = s ? s.pos[0] : this.at(this.x, t), ah = anchorH;
      const uN = (ax - cx) / vw, vN = (ah - cy) / vh, uW = (ax - Wd.cx) / Wd.vw, vW = (ah - Wd.cy) / Wd.vh;
      const lv = Math.exp(Math.log(vw) + (Math.log(Wd.vw) - Math.log(vw)) * w);
      const lh = lv * (vh / vw);
      cx = ax - (uN + (uW - uN) * w) * lv;
      cy = ah - (vN + (vW - vN) * w) * lh;
      vw = lv; vh = lh; zoom = viewW / vw;
      sf = Math.min(sf, viewW / vw);                                      // the shadow frustum widens with the view
    }
    return { cx, cy, vw, vh, zoom, sf };
  }

  // the top of the follow framing (mm above the ground) at zoom z (no close-up)
  frameTop(z) {
    return this.anchorH * (1 - 1 / z) + (1 - this.groundFrac) * this.viewH / z;
  }
}
