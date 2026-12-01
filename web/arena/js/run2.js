// Level run 2 helpers (run-2 pass, 2026-11-02; game/RUN2_BUILD_NOTES.txt). Pure functions of the recording and sim
// time (deterministic in render mode), shared by main.js, hud.js and the local node checks.
//   - isRun2: the recording has our walking mapping's command (walk_command) or the moving sky (sky_drift);
//   - WalkChip: the walking chip's state at sim time t, from our mapping's command (walk_command, 10 ms decisions). A
//     state shows once its command has held walkconfirm sim s (twice that for standing) and then stays at least
//     walkhold sim s, so 10-60 ms flickers never flash (readable at 4x); every switch depends only on the commands at
//     or before it (causal); fix2 (walkback > 0, game/RUN2_FIX2_NOTES.txt): a backward command shows only once it has
//     held walkback sim s, so backward flickers shorter than the run-2 counts' 200 ms bout rule never flash;
//   - earlyJumps: the jumps REPORT.md section 5 classes as early (no contact predicted within 400 ms of the escape
//     spike): 88005 e3, 88201 e1, 88202 e2, 88216 e1. Only 88201 is a clip run here.

export const WALK_TXT = {
  1: 'Walking program on: its forward-walking neuron',
  0: 'Standing: our mapping',
  '-1': 'Brief backward command',
};
export const SKY_TXT = 'Sky stripes moving: our input';

// the four early jumps of REPORT.md section 5 (POST HOC classes), by walking seed
const EARLY = { 88005: ['e3'], 88201: ['e1'], 88202: ['e2'], 88216: ['e1'] };

export function isRun2(recJson) {
  return !!(recJson && (recJson.walk_command || recJson.sky_drift));
}

export function walkSeed(recJson) {
  const r = recJson && recJson.provenance && recJson.provenance.run;
  return r && Number.isFinite(r.walk_seed) ? r.walk_seed : null;
}

export function earlyJumps(recJson, P) {
  const v = String(P.earlyjumps ?? 'auto').trim().toLowerCase();
  if (v === 'none' || v === '0' || v === '') return [];
  if (v !== 'auto') return v.split(/[\s,;]+/).filter(Boolean);
  return EARLY[walkSeed(recJson)] || [];
}

export class WalkChip {
  // rec: Recording (walkAt); P: walkconfirm, walkhold, walkclock, walkback (fix2), speed; warp (fix1, walkclock=video):
  // the TimeWarp
  constructor(rec, P, warp = null) {
    this.rec = rec;
    const conf = Math.max(0, Number.isFinite(P.walkconfirm) ? P.walkconfirm : 0.03);
    const hold = Math.max(0, Number.isFinite(P.walkhold) ? P.walkhold : 0.12);
    const back = Math.max(0, Number.isFinite(P.walkback) ? P.walkback : 0);
    this.confirm = conf;
    this.hold = hold;
    this.back = back;
    // fix1 (walkclock=video, labels check M5): the confirm and hold times count in video time, as walkconfirm / speed
    // and walkhold / speed video seconds. At the base speed that is exactly the old rule; in a 10x coin close-up the chip
    // follows our mapping's command 2.5x sooner in sim time (it said "Walking program on" for 36 frames under the stop
    // line). Still causal: every switch depends only on the commands at or before it. walkclock=sim = the run-2 pass.
    const video = String(P.walkclock || 'sim') === 'video' && !!warp && typeof warp.videoAt === 'function';
    const k = video ? 1 / (P.speed > 0 ? P.speed : 0.25) : 1;
    const clk = video ? (t) => warp.videoAt(t) : (t) => t;
    this.clock = video ? 'video' : 'sim';
    const step = 0.001;
    const t0 = rec.t0, t1 = rec.t1;
    let cmd = rec.walkAt(t0).mode, cmdSince = t0;
    let shown = cmd, since = t0;
    this.seg = [{ t: t0, mode: shown }];
    // fix2 (walkback, look check S5): a backward command (-1) shows only once it has held walkback sim s (at least
    // walkconfirm), counted in the same clock as walkconfirm: walkback / speed video s with walkclock=video (the same at
    // the base speed; less sim time in a slowed close-up, where none of 88001's backward commands falls; 88201 has none).
    // 0.2 = the run-2 counts' bout rule (run_plan.json "bout": a run of consecutive decisions with the same command
    // lasting >= 200 ms; REPORT.md section 7: no backward bout in any run), so a shorter backward flicker (88001: 10-90
    // ms) never flashes "Brief backward command": the chip keeps the state it shows ("Walking program on" in 88001).
    // Still causal (the commands at or before t). walkback=0 = the fix1 pass, exactly.
    const need = (m) => k * (m === 0 ? 2 * conf : m === -1 && back > 0 ? Math.max(conf, back) : conf);
    for (let i = 1; t0 + i * step <= t1 + 1e-9; i++) {
      const t = t0 + i * step;
      const c = rec.walkAt(t).mode;
      if (c !== cmd) { cmd = c; cmdSince = t; }
      if (cmd !== shown && clk(t) - clk(cmdSince) >= need(cmd) - 1e-9 * k && clk(t) - clk(since) >= k * hold - 1e-9 * k) {
        shown = cmd; since = t;
        this.seg.push({ t, mode: shown });
      }
    }
  }

  // {mode, since} at sim time t
  at(t) {
    const s = this.seg;
    let lo = 0, hi = s.length - 1;
    if (t < s[0].t) return { mode: s[0].mode, since: s[0].t };
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (s[m].t <= t) lo = m; else hi = m; }
    const i = s[hi].t <= t ? hi : lo;
    return { mode: s[i].mode, since: s[i].t };
  }

  summary() {
    return this.seg.map((x) => [+x.t.toFixed(3), x.mode]);
  }
}

// the first forward command at or after t (sim s), or null
export function firstForward(rec, t, tMax = Infinity) {
  const w = rec.walkCmd;
  if (!w) return null;
  for (let i = 0; i < w.t.length; i++) if (w.t[i] >= t - 1e-9 && w.t[i] <= tMax && w.mode[i] === 1) return w.t[i];
  return null;
}

// the first stand command at or after t (sim s), or null
export function firstStand(rec, t, tMax = Infinity) {
  const w = rec.walkCmd;
  if (!w) return null;
  for (let i = 0; i < w.t.length; i++) if (w.t[i] >= t - 1e-9 && w.t[i] <= tMax && w.mode[i] === 0) return w.t[i];
  return null;
}
