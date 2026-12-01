// Level run 3 helpers (run-3 pass, 2026-11-02; game/RUN3_BUILD_NOTES.txt, README.txt "RUN 3 PASS"). Level run 3 has no
// danger-cell shortcut (only our eye model reaches its danger cells) and honest coins (only its mouthparts or a foot
// switch on its sugar-sensing cells, only while touching; a coin runs out after half a second of such input). Its
// recordings add per-frame "taste", "contact" and "walk_mapping", coin states 0 / 1 / 2 (present / our sugar input on in
// this 1 ms bin / used up) and new events. Everything here is a pure function of the recording and sim time (render
// mode stays deterministic), shared by main.js, game.js, hud.js and the local node checks. Nothing here starts before
// its event: every callout, drain, close-up end and label reacts only to frames and spikes at or before the time it is
// drawn.
//   - isRun3 / armOf / resolveRun3: which recordings get the run-3 behaviour (URL parameters, 'auto' = run 3 only);
//   - CoinDrain: each coin's share of its half second used up, from its state-1 frames (our input clock);
//   - ContactCallouts: which part touches a coin now (mouthparts > foot > antenna), from the frames' "contact" and
//     "taste";
//   - coinActivity / closeOutAt: the causal end of a run-3 close-up (after a quiet window with no sugar input and no
//     tongue-neuron spike);
//   - coinFacts: per coin moment, the first sugar-switching part, the mouthpart input, a graze, the stand and its cause;
//   - buildLabels3: the run-3 label set (REPORT.md section 6 with VERIFY.md section 9's wording), at most 4 rows.
// Fix pass (2026-11-02, game/RUN3_FIX_NOTES.txt): sugarLineEnd (a coin's sugar line ends with the input it names,
// coinlineend=input), the callout's hold in video time (coclock=video), 89301's hit count line (scrhits=all), and the
// four new parameters' 'auto' in resolveRun3 (coinglass=frost is drawn by coinfx.js).
import { firstForward, WalkChip } from './run2.js';

// the touching-part callouts (near the fly; one at a time, in this priority)
export const CONTACT_TXT = {
  mouth: 'Mouthparts: mouthpart sugar-sensing cells on (our input)',
  foot: 'Foot: leg sugar-sensing cells on (our input)',
  antenna: 'Antenna: no input',
};
export const CONTACT_PRIORITY = ['mouth', 'foot', 'antenna'];
const CO_FADE_OUT = 0.12;           // video s
export const CONTACT_DOT = { mouth: '#ffc94a', foot: '#7fe0a0', antenna: '#b8c2cf' };
// arm F's walking chip (our walking program is always on there; its walking neurons are recorded, not used)
export const WALK_ALWAYS_TXT = 'Walking program: ours, always on';

// a run-3 recording: its frames carry the touching parts ("contact")
export function isRun3(recJson) {
  if (!recJson) return false;
  if (Array.isArray(recJson.contact_fields)) return true;
  const f = recJson.frames && recJson.frames[0];
  return !!(f && Array.isArray(f.contact));
}

// 'E' (its own walking neurons, through our mapping) | 'F' (our walking program always on) | null
export function armOf(recJson) {
  const a = recJson && (recJson.arm || (recJson.provenance && recJson.provenance.run && recJson.provenance.run.arm));
  return a === 'E' || a === 'F' ? a : null;
}

// Resolve the run-3 'auto' parameters for this recording (mutates P; main.js and the node harness call it before the
// recording and the moments are built). Runs 1 and 2 get exactly their old values, so they draw as before.
export function resolveRun3(P, recJson) {
  const v = String(P.run3 ?? 'auto');
  const on = v === '1' || v === 'true' || (v === 'auto' && isRun3(recJson));
  const arm = on ? armOf(recJson) : null;
  const pick = (k, yes, no) => { if (P[k] === 'auto' || P[k] === undefined) P[k] = on ? yes : no; };
  pick('coinmoment', 'states', 'events');
  pick('coinlook', 'drain', 'eat');
  pick('tongueaim', 'down', 'coin');
  pick('holdmode', 'activity', 'fixed');
  pick('contacts', '1', '0');
  pick('coincount', 'usedup', 'licked');
  pick('spikeclip', '1', '0');
  pick('coinride', 'fixed', 'head');
  pick('closefit', 'whole', 'top');
  // arm F walks straight through its coins: no close-up (a 10x close-up of the tongue at a coin it walks past would
  // read as reaching for it); its passages play at the base speed
  pick('closecoins', arm === 'F' ? 'none' : 'all', 'all');
  // run-3 fix pass (game/RUN3_FIX_NOTES.txt): the drained coin opaque (look M1), the sugar lines end with their input
  // (labels M1), the callout's hold in video time (labels M2), 89301's hit count without "every enemy" (labels M3); the
  // second value is the run-3 pass's (runs 1-2 never use any of them)
  pick('coinglass', 'frost', 'see');
  pick('coinlineend', 'input', 'moment');
  pick('coclock', 'video', 'sim');
  pick('coantenna', 'first', 'any');
  pick('scrhits', 'all', 'every');
  if (on) {
    if (P.labelset === 'auto') P.labelset = 'run3';
    if (P.raster === 'auto') P.raster = 'run3';
    if (P.walkchip === 'auto' && arm === 'F') P.walkchip = 'always';
  }
  P.run3on = on;
  P.run3arm = arm;
  return { on, arm };
}

// ---- our sugar-input clock -------------------------------------------------------------------------------------------
// q(c, t) = the share of coin c's half second (drainlen) used up at sim time t: its state-1 time so far (each state-1
// frame counts its frame interval, linearly inside it), and 1 from its first state-2 frame on. Causal.
export class CoinDrain {
  constructor(rec, len = 0.5) {
    this.rec = rec;
    this.len = len > 0 ? len : 0.5;
    const fr = rec.frames, n = rec.n;
    this.cum = rec.coinIds.map((_, c) => {
      const a = new Float64Array(n + 1);
      for (let i = 0; i < n; i++) {
        const s = fr[i].coins?.[c] ?? 0;
        const dtI = i + 1 < n ? fr[i + 1].t - fr[i].t : rec.dt;
        a[i + 1] = a[i] + (s === 1 ? dtI : 0);
      }
      return a;
    });
    this.usedAt = rec.coinIds.map((_, c) => { for (const f of fr) if ((f.coins?.[c] ?? 0) === 2) return f.t; return null; });
    this.firstAt = rec.coinIds.map((_, c) => { for (const f of fr) if ((f.coins?.[c] ?? 0) === 1) return f.t; return null; });
    // the last state-1 frame (a coin never used up keeps the share it had then)
    this.lastAt = rec.coinIds.map((_, c) => { let x = null; for (const f of fr) if ((f.coins?.[c] ?? 0) === 1) x = f.t; return x; });
  }

  // the input time (s) of coin c up to sim time t
  inputAt(c, t) {
    const rec = this.rec;
    if (t <= rec.t0) return 0;
    const { i, fa, fb } = rec.locate(t);
    const s = fa.coins?.[c] ?? 0;
    const into = Math.max(0, Math.min(t, fb.t) - fa.t);
    return this.cum[c][i] + (s === 1 ? into : 0);
  }

  q(c, t) {
    if (this.usedAt[c] !== null && t >= this.usedAt[c]) return 1;
    return Math.min(1, this.inputAt(c, t) / this.len);
  }

  summary() {
    const r = (x) => (x === null ? null : +x.toFixed(4));
    return this.rec.coinIds.map((id, c) => ({ id, firstInput: r(this.firstAt[c]), lastInput: r(this.lastAt[c]),
      inputS: +this.cum[c][this.rec.n].toFixed(4), usedUp: r(this.usedAt[c]),
      leftShare: this.usedAt[c] !== null ? 0 : +(1 - Math.min(1, this.cum[c][this.rec.n] / this.len)).toFixed(3) }));
  }
}

// ---- which part touches a coin -----------------------------------------------------------------------------------------
// From the frames' "contact" = [mouthparts, tarsi, antennae, other parts] (1 = overlaps a coin in this 1 ms bin) and
// "taste" = [our input into the mouthpart / leg sugar cells, Hz] in force. A part is live in a frame when it touches a
// coin that is placed and not used up (the nearest placed coin to the head, within 8 mm) and, for the mouthparts and a
// foot, when our input for it is on in that frame ("cells on (our input)"); an antenna touch is live whenever it
// touches such a coin (it switches nothing on). Other body parts get no callout.
// One callout at a time, in priority mouthparts > foot > antenna. A part's callout rides over gaps in its contact up to
// hold sim s (causal: it ends hold after its last live frame; the coin moment rides over input gaps of the same size).
// Mouthparts and a foot show at once (they switch our input on: the coin drains from that frame); an antenna callout
// shows only once an antenna alone has touched for confirm video s (it never flashes for a few frames before the
// mouthparts arrive). Pure function of the frames up to t.
export class ContactCallouts {
  // coins: [{id, c, x (mm, level x), placed (sim s or null)}]; o: {hold (sim s), confirm (video s), V (sim -> video s),
  // headX (sim mm ahead of the thorax), clock ('sim' | 'video'), speed (the base sim s per video s)}
  // Fix pass (coclock=video, labels M2): the hold counts in video time, hold / speed video s (0.2 s: 0.05 s of sim at
  // 4x, 0.02 s at 10x), so in a 10x close-up "cells on (our input)" no longer stays 30 frames after the input stops;
  // at the base speed it is the same hold as before. Causal either way (V of times at or before t).
  constructor(rec, coins, o = {}) {
    this.rec = rec;
    this.hold = Math.max(0, Number.isFinite(o.hold) ? o.hold : 0.05);
    this.confirm = Math.max(0, Number.isFinite(o.confirm) ? o.confirm : 0.15);
    this.clock = o.clock === 'video' ? 'video' : 'sim';
    this.holdV = this.hold / (Number.isFinite(o.speed) && o.speed > 0 ? o.speed : 0.25);
    // fix pass (coantenna=first): "Antenna: no input" only while no sugar-switching part (mouthparts, foot) has touched
    // that coin yet, i.e. an antenna touching it first. With the video-time hold, a foot's 25-46 ms input gaps in a 10x
    // close-up end the foot's callout, and an antenna touching alone inside such a gap would flash "Antenna: no input"
    // for 5 frames (89001 c3); the callout simply ends there instead. any = the run-3 pass
    this.antennaRule = o.antenna === 'first' ? 'first' : 'any';
    const V = o.V || ((t) => t * 4);
    const headX = Number.isFinite(o.headX) ? o.headX : 1.3;
    const fr = rec.frames;
    const live = [];                                 // per frame: {t, coin, mouth, foot, antenna} or null
    this.frames = [];                                // (for the checks) every frame with a live part
    for (let i = 0; i < rec.n; i++) {
      const f = fr[i];
      const ct = f.contact || [0, 0, 0, 0], ts = f.taste || [0, 0];
      let row = null;
      if (ct[0] || ct[1] || ct[2]) {
        let best = null;
        for (const k of coins) {
          if (k.placed === null || k.placed === undefined || f.t < k.placed - 1e-9) continue;
          const d = Math.abs(f.root[0] + headX - k.x);
          if (d <= 8 && (!best || d < best.d)) best = { d, k };
        }
        if (best && (f.coins?.[best.k.c] ?? 0) !== 2) {
          row = { t: f.t, coin: best.k.id, mouth: ct[0] === 1 && ts[0] > 0, foot: ct[1] === 1 && ts[1] > 0, antenna: ct[2] === 1 };
          if (!(row.mouth || row.foot || row.antenna)) row = null;
        }
      }
      live.push(row);
      if (row) this.frames.push(row);
    }
    // the shown part per frame: candidate = the highest-priority part live within hold; an antenna candidate needs to
    // have held confirm video s first
    const last = { mouth: -Infinity, foot: -Infinity, antenna: -Infinity }, lastCoin = { mouth: null, foot: null, antenna: null };
    // a coin used up (its first state-2 frame) ends every callout about it at once: no input can come from it any more
    const usedAt = {};
    for (const k of coins) { usedAt[k.id] = Infinity; for (const f of fr) if ((f.coins?.[k.c] ?? 0) === 2) { usedAt[k.id] = f.t; break; } }
    let antSince = null;
    this.seg = [];                                   // [{t0, t1, part, coin}] (t1 exclusive; frame grid)
    let cur = null;
    // a part is still held at t when its last live frame is within the hold (sim s, or video s with coclock=video)
    const held = this.clock === 'video'
      ? (t, tl) => tl > -Infinity && V(t) - V(tl) <= this.holdV + 1e-9
      : (t, tl) => t - tl <= this.hold + 1e-9;
    const sugarSeen = {};                            // coins a sugar-switching part has touched so far (coantenna=first)
    for (let i = 0; i < rec.n; i++) {
      const t = fr[i].t, row = live[i];
      if (row) for (const p of CONTACT_PRIORITY) if (row[p]) { last[p] = t; lastCoin[p] = row.coin; }
      if (row && (row.mouth || row.foot)) sugarSeen[row.coin] = true;
      let cand = null;
      for (const p of CONTACT_PRIORITY) {
        if (p === 'antenna' && this.antennaRule === 'first' && sugarSeen[lastCoin.antenna]) continue;
        if (held(t, last[p]) && t < usedAt[lastCoin[p]] - 1e-9) { cand = p; break; }
      }
      if (cand === 'antenna') { if (antSince === null) antSince = t; } else antSince = null;
      const show = cand === 'antenna' ? (V(t) - V(antSince) >= this.confirm - 1e-9 ? 'antenna' : null) : cand;
      const coin = show ? lastCoin[show] : null;
      if (!cur || cur.part !== show || cur.coin !== coin) {
        if (cur) { cur.t1 = t; if (cur.part) this.seg.push(cur); }
        cur = { t0: t, t1: Infinity, part: show, coin };
      }
    }
    if (cur && cur.part) { cur.t1 = rec.t1 + 1e-6; this.seg.push(cur); }
    // runs: consecutive shown segments (no gap) = one pill on screen (it fades in at the run's start, out after its end;
    // a part change inside a run swaps the text)
    this.runs = [];
    for (const s of this.seg) {
      const r = this.runs[this.runs.length - 1];
      if (r && Math.abs(r.t1 - s.t0) < 1e-6) r.t1 = s.t1; else this.runs.push({ t0: s.t0, t1: s.t1 });
    }
  }

  // the shown segment at sim time t, or null
  segAt(t) {
    for (const s of this.seg) { if (t >= s.t0 - 1e-9 && t < s.t1 - 1e-9) return s; if (s.t0 > t) break; }
    return null;
  }

  // the callout at sim time t (u = video time, V = sim -> video): {part, coin, a} or null. It fades in over 0.15 s of
  // video from its run's start and out over CO_FADE_OUT video s after the run's end (keeping the last part's text; a
  // short fade, so "cells on" does not linger once the input has stopped)
  state(t, u, V) {
    const s = this.segAt(t);
    if (s) {
      const r = this.runs.find((x) => t >= x.t0 - 1e-9 && t < x.t1 - 1e-9);
      return { part: s.part, coin: s.coin, a: sm((u - V(r.t0)) / 0.15) };
    }
    let lastRun = null;
    for (const x of this.runs) { if (x.t1 <= t + 1e-9) lastRun = x; else break; }
    if (!lastRun) return null;
    const k = (u - V(lastRun.t1)) / CO_FADE_OUT;
    if (k >= 1) return null;
    const ls = this.seg.filter((x) => x.t1 <= lastRun.t1 + 1e-9).pop();
    const aIn = sm((V(lastRun.t1) - V(lastRun.t0)) / 0.15);
    return ls ? { part: ls.part, coin: ls.coin, a: aIn * (1 - sm(k)) } : null;
  }

  summary() {
    const r = (x) => +x.toFixed(4);
    return { hold: this.hold, clock: this.clock, holdVideo: this.clock === 'video' ? +this.holdV.toFixed(4) : null, confirm: this.confirm,
      antenna: this.antennaRule,
      segments: this.seg.map((s) => [s.part, s.coin, r(s.t0), r(Math.min(s.t1, this.rec.t1))]) };
  }
}

// ---- when a coin's sugar line ends (fix pass, coinlineend=input; labels M1) -------------------------------------------
// The line names one input: "Mouthparts in the coin: our sugar input is on." the mouthpart input, "A foot touches first:
// its leg sugar-sensing cells are on (our input)." the leg input. That input is on in a frame when this coin is in state 1
// (our sugar input on from it) and the part touches with our input for it in force (contact and taste, as the callout
// reads them). The line ends (sim time) once the input has been off for gap s (the coin moment's bridging gap: a
// shorter pause is the same touch, as coinWindow bridges it), and at the latest on the coin's used-up frame (its first
// state-2 frame: no input can come from it any more). A coin never used up ends its line by the gap rule only: its last
// state-1 frame is known to be the last one only a gap later, so ending there would be a look-ahead (the truncation test
// caught it). Causal: at any time it needs only the frames up to then.
export function sugarLineEnd(rec, m, part, gap = 0.05) {
  const fr = rec.frames, p = part === 'foot' ? 1 : 0;
  const on = (f, strict) => {
    if ((f.coins?.[m.c] ?? 0) !== 1) return false;
    const ct = f.contact || [0, 0, 0, 0], ts = f.taste || [0, 0];
    return ts[p] > 0 && (!strict || ct[p] === 1);
  };
  const { i: i0 } = rec.locate(m.T);
  const iT = i0 + (fr[i0].t < m.T - 1e-9 ? 1 : 0);
  // the line's own reading of the touch (coinFacts.firstPart): with contact when the frames carry it at the touch
  const strict = !!fr[iT] && on(fr[iT], true);
  // the touch frame is the line's event (its part's input on there, by coinFacts); the same gap rule as coinWindow
  // (a later input frame no more than gap after the last one continues the line)
  let tl = m.T;
  for (let i = iT; i < rec.n; i++) {
    const f = fr[i];
    if (f.t - tl > gap + 1e-6) return { t: tl + gap, why: 'input off' };
    if (m.usedUp && f.t >= m.Tend - 1e-9) return { t: m.Tend, why: 'used up' };
    if (on(f, strict)) tl = f.t;
  }
  return { t: Math.min(rec.t1, tl + gap), why: 'input off' };
}

// ---- the causal end of a run-3 close-up ----------------------------------------------------------------------------
// Activity of a coin moment: every frame with our sugar input on from this coin (state 1: mouthparts or a foot) and
// every tongue-neuron spike. closeOutAt: the close-up holds while activity keeps coming; it eases out quiet sim s after
// the last activity of the chain that starts at the touch (each activity that comes while it still holds extends it).
// At any time t the decision needs only what happened up to t (the end is the first moment with quiet s of silence).
export function coinActivity(rec, m, spikes) {
  const acts = spikes.slice();
  for (const f of rec.frames) if (f.t >= m.T - 1e-9 && (f.coins?.[m.c] ?? 0) === 1 && f.t <= m.Tend + 1e-9) acts.push(f.t);
  return acts.sort((a, b) => a - b);
}
export function closeOutAt(T, acts, quiet) {
  let end = T + quiet;
  for (const x of acts) if (x >= T - 1e-9 && x <= end + 1e-9) end = Math.max(end, x + quiet);
  return end;
}

// ---- facts about each coin moment (from the recording only) ----------------------------------------------------------
// firstPart: the sugar-switching part at the moment's first frame (mouth, or foot when only a tarsus is in); mouthMs: our
// mouthpart input (ms) for this coin (the recording's sugar_inputs windows); graze: mouthpart input under grazems ms
// with tongue-neuron spikes in the moment; restart: our mapping's first forward command after the coin was used up
export function coinFacts(rec, m, P = {}) {
  const fr = rec.frames;
  const out = { firstPart: null, mouthMs: 0, mouthFrom: null, mouthTo: null, graze: null, restart: null };
  const { i: i0 } = rec.locate(m.T);
  const f0 = fr[i0 + (fr[i0].t < m.T - 1e-9 ? 1 : 0)] || fr[i0];
  const ct = f0.contact || [0, 0, 0, 0], ts = f0.taste || [0, 0];
  out.firstPart = ct[0] === 1 && ts[0] > 0 ? 'mouth' : ct[1] === 1 && ts[1] > 0 ? 'foot' : ts[0] > 0 ? 'mouth' : ts[1] > 0 ? 'foot' : null;
  for (let i = 0; i < rec.n; i++) {
    const f = fr[i];
    if (f.t < m.T - 1e-9 || f.t > m.Tend + 1e-9) continue;
    if ((f.taste || [0, 0])[0] > 0 && (f.coins?.[m.c] ?? 0) === 1) {
      out.mouthMs += (i + 1 < rec.n ? fr[i + 1].t - f.t : rec.dt) * 1000;
      if (out.mouthFrom === null) out.mouthFrom = f.t;
      out.mouthTo = i + 1 < rec.n ? fr[i + 1].t : f.t;
    }
  }
  // the exact mouthpart input windows of this coin, when the recording lists them (sugar_inputs), override the frame sum
  const win = ((rec.rec.sugar_inputs && rec.rec.sugar_inputs.windows) || []).filter((w) => w.kind === 'mouth' && w.coin === m.id);
  if (win.length) {
    out.mouthMs = win.reduce((s, w) => s + (w.end_s - w.start_s) * 1000, 0);
    out.mouthFrom = Math.min(...win.map((w) => w.start_s));
    out.mouthTo = Math.max(...win.map((w) => w.end_s));
  }
  out.mouthMs = Math.round(out.mouthMs);
  const gms = Number.isFinite(P.grazems) ? P.grazems : 50;
  if (out.mouthMs > 0 && out.mouthMs < gms && m.nSpikes > 0) out.graze = { ms: out.mouthMs, spikes: m.nSpikes, end: out.mouthTo };
  if (m.usedUp) out.restart = firstForward(rec, m.Tend);
  return out;
}

const NUM_WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'];
export function grazeText(g) {
  const k = g.spikes <= 10 ? NUM_WORDS[g.spikes] : String(g.spikes);
  return `Its mouthparts only grazed this coin (${g.ms} ms): ${k} tongue-neuron spike${g.spikes === 1 ? '' : 's'}.`;
}

// the walking chip's standing windows after the touch of moment m (chip = WalkChip), as [t0, t1) sim pairs, up to tMax;
// with the stand command that led to each (its S rate above our threshold: the stop-signal candidate cells; else its
// walking neurons quiet)
export function standWindows(rec, chip, m, tMax) {
  const out = [];
  const seg = chip.seg;
  const w = rec.walkCmd;
  for (let i = 0; i < seg.length; i++) {
    const s = seg[i], e = seg[i + 1] ? seg[i + 1].t : rec.t1;
    if (s.mode !== 0 || e <= m.T + 1e-9 || s.t > tMax) continue;
    const t0 = Math.max(s.t, m.T);
    // the stand command run that the chip confirmed: the last start of a stand run at or before the chip's switch
    let tc = null, cause = 'F';
    if (w) {
      for (let k = 0; k < w.t.length && w.t[k] <= s.t + 1e-9; k++) if (w.mode[k] === 0 && (k === 0 || w.mode[k - 1] !== 0)) tc = k;
      const thr = (w.thresholds && Number.isFinite(w.thresholds.S_thr)) ? w.thresholds.S_thr : 50;
      if (tc !== null && Array.isArray(w.S) && w.S[tc] > thr) cause = 'S';
    }
    out.push({ t0, t1: e, cmd: tc !== null && w ? w.t[tc] : null, cause });
  }
  return out;
}

// ---- the run-3 labels --------------------------------------------------------------------------------------------------
// REPORT.md section 6 with VERIFY.md section 9's wording (the verifier wins) and the task's binding lines, each line
// while its subject is on screen, in three slots under the run tag (so at most 4 rows). Lines are placed in time order
// (schedule): a line starts on its event into the first of its slots that is free; when none is, it takes the slot of a
// lower-priority line (or an equal one already shown for at least 1.5 s), which then ends on that event with a quick
// fade, the new line coming in right after it (CUT_FADE); otherwise it waits up to its `late` limit or is dropped. No
// line ends early because of something still to come; the only fixed times known ahead are our own stimulus schedule
// (the stripes' drift window).
// Fixed slots, so a coin's lines read top to bottom in the order they happen: s3 = the setting or what touches (the
// walking program, the stripes, the level code, the coin's sugar line, the danger cells); s4 = the coin rule's first
// half, then the stop, the restart, a hit; s5 = the walk start, the coin rule's second half, then the tongue line, a
// graze, the eyes line while an enemy is on screen, the level code at the first enemy.
// Priorities: 3 = what happens now (touch, stop, tongue, restart, hit, walk start, the scrambled-wiring line at the
// start), 2 = the coin rule (its coin on screen) and the danger cells' line (its enemy on screen), 1 = the stripes, eyes
// and level-code lines, 0 = the walking program.
export function buildLabels3(game) {
  const P = game.P, rec = game.rec, W = game.warp;
  const V = (t) => W.videoAt(t);
  const arm = armOf(rec.rec);
  const real = game.wiring === 'real', scr = game.wiring === 'scrambled';
  const t0 = rec.t0, t1 = rec.t1;
  const uEnd = V(t1) + 1;
  const drifts = ((rec.skyDrift && rec.skyDrift.windows_s) || []).filter(([a, b]) => a < t1 && b > t0);
  const d0 = drifts[0] || null;
  const cands = [];
  // (a line that ends with its own input, endCut, is added whatever its length: whether it shows must not depend on how
  // long the input will last; the others are left out under 0.3 s, as before)
  const add = (key, u0, u1, slots, prio, why, o = {}) => { if (u1 > u0 + 0.3 || o.endCut) cands.push({ key, u0, u1, slots, prio, why, late: 0, ...o }); };
  const walkKey = arm === 'F' ? 'r3WalkingF' : 'r3Walking';
  game.dyn = game.dyn || {};
  const enterOf = (e) => (game.enemyWin[e.id] && Number.isFinite(game.enemyWin[e.id].enter) ? Math.max(e.start, game.enemyWin[e.id].enter) : e.start);
  const popOf = (e) => { const pe = game.popEnd(e.id); return pe !== null ? pe : e.hit ? e.hit.t + 0.35 : e.start + e.arrive + 0.35; };
  if (!real && !scr) return { s3: [], s4: [], s5: [] };

  // the split screen (compact=1 with compactlabels=1): one half, two rows under the run tag. Row A: the walking
  // program's line for the whole clip (arm F: "Walking program: ours, always on in this run ..."); row B: what happens:
  // the coin's sugar line at its touch, then arm F's tongue line (real) or the scrambled result line, a hit's line
  if (P.compact > 0 && P.compactlabels > 0) {
    add(walkKey, 0, uEnd, ['s3'], 0, 'walking');
    for (const m of game.moments.list) {
      const fx = m.facts || {};
      // (arm F: the result line carries the coin; the touching part is in the callout over the fly)
      if (arm !== 'F') add(fx.firstPart === 'foot' ? 'r3Foot' : 'r3Mouth', V(m.T), V(m.T) + 2.0, ['s4'], 3, 'coin ' + m.id);
      if (real && arm === 'F' && m.s1 !== null) add('r3CoinF', V(m.s1), V(m.s1) + 3.0, ['s4'], 3, 'coin F ' + m.id);
      if (scr && arm === 'F') add('r3ScrF1', V(m.T + 0.1), V(m.T + 0.1) + 3.5, ['s4'], 3, 'coin scr ' + m.id);
    }
    for (const e of game.enemies) if (e.hit && P.hitfx > 0) add('r3Hit', V(e.hit.t), V(e.hit.t) + 2.6, ['s4'], 3, 'hit ' + e.id);
    return finish(game, cands);
  }

  if (scr && arm !== 'F') {
    // the scrambled twin of arm E (89101): it stands; the stripes; no coin or enemy ever appears
    add('r3Scrambled', 0, d0 ? V(d0[1]) + 0.6 : 6.6, ['s3'], 2, 'scrambled wiring');
    if (d0 && V(d0[0]) - 0.42 >= 1.2) add(walkKey, 0, V(d0[0]) - 0.42, ['s4'], 0, 'start');
    if (d0) {
      add('r3Stripes', V(d0[0]), V(d0[1]) + 0.6, ['s5', 's4'], 1, 'first drift');
      add('r3ScrSame', V(d0[0] + 0.3), uEnd, ['s4', 's5'], 3, 'drift');
      add('r3ScrNone', V(d0[1]) + 1.2, uEnd, ['s5', 's3'], 2, 'none placed');
      add(walkKey, V(d0[1]) + 1.0, uEnd, ['s3'], 0, 'after the drift', { late: 2 });
    }
    return finish(game, cands);
  }

  // ---- real wiring (arm E or F), and the scrambled twin of arm F (89301)
  if (scr) add('r3Scrambled', 0, d0 ? Math.max(V(d0[0]) + 1.6, 4.5) : 4.5, ['s3'], 3, 'scrambled wiring');
  if (d0 && V(d0[0]) - 0.42 >= 1.2) add(walkKey, 0, V(d0[0]) - 0.42, [scr ? 's4' : 's3'], 0, 'start');
  else if (!d0) add(walkKey, 0, 4.5, [scr ? 's4' : 's3'], 0, 'start');
  // a coin our level code has placed and whose moment has not ended yet (an event in the past): the coin's lines come
  // first then, so the walking program's line is not started (it would be cut at the touch)
  const coinOpen = (t) => game.moments.list.some((m) => Number.isFinite(game.placed[m.id]) && game.placed[m.id] <= t && t <= m.tOut);
  if (d0) {
    add('r3Stripes', V(d0[0]), V(d0[1]) + 0.3, scr ? ['s3', 's4'] : ['s3'], 1, 'first drift');
    add('r3Eyes', V(d0[0]) + 0.25, V(d0[1]) + 0.3, ['s4'], 1, 'first drift');
    const tA = W.simAt ? W.simAt(V(d0[1]) + 1.0) : d0[1] + 0.25;
    if (!coinOpen(tA)) add(walkKey, V(d0[1]) + 1.0, V(d0[1]) + 5.0, ['s3'], 0, 'after the first drift', { late: 1.5 });
  }
  if (real && arm !== 'F') {
    const tw = firstForward(rec, t0);
    if (tw !== null) add('r3WalkStart', V(tw), V(tw) + 3.6, ['s5'], 3, 'walk start');
  }
  const firstCoin = Math.min(...Object.values(game.placed), Infinity);
  if (Number.isFinite(firstCoin)) add('levelCode', V(firstCoin), V(firstCoin) + 3.2, ['s3'], 1, 'first coin', { late: 1.5 });
  // the walking chip (our mapping's command), for the stop lines (arm E)
  const chip = real && arm !== 'F' && rec.walkCmd ? new WalkChip(rec, P, W) : null;
  // each coin: the coin rule from its placement; then the moment's lines on their events
  for (const m of game.moments.list) {
    const tp = game.placed[m.id];
    const fx = m.facts || {};
    const uOut = V(m.tOut) + 0.25;
    if (Number.isFinite(tp)) {
      // the rule while its coin is on screen and nothing about it has happened yet, and on through the moment where a
      // slot is free (the moment's own lines take its slots on their events)
      // (the first half above the second whatever slots they get: s4 / s3 and s5 / s4)
      add('r3Rule1', V(tp), Math.max(uOut, V(m.T) + 2.0), ['s4', 's3'], 2, 'rule ' + m.id, { late: 2.5 });
      add('r3Rule2', V(tp), Math.max(uOut, V(m.T) + 2.0), ['s5', 's4'], 2, 'rule ' + m.id, { late: 2.5 });
    }
    const sugarKey = fx.firstPart === 'foot' ? 'r3Foot' : 'r3Mouth';
    const restart = fx.restart;
    if (P.coinlineend === 'input') {
      // fix pass (coinlineend=input, labels M1): the line ends with the input it names (off for the bridging gap), at
      // the latest at the moment's end (the used-up frame), with the cut fade (endCut). Arm F drops it, as the split
      // screen does: our program walks it through the coin in 0.13-0.33 s of input, the callout over the fly names the
      // touching part while its input is on, and the coin's result line (r3CoinF / r3ScrF1) carries the coin
      if (arm !== 'F') {
        const le = sugarLineEnd(rec, m, fx.firstPart === 'foot' ? 'foot' : 'mouth', Number.isFinite(P.coingap) ? P.coingap : 0.05);
        m.sugarLine = { key: sugarKey, end: le.t, why: le.why };
        add(sugarKey, V(m.T), V(le.t), ['s3'], 3, 'coin ' + m.id, { endCut: true });
      }
    } else {
      add(sugarKey, V(m.T), restart !== null && restart !== undefined ? Math.max(V(restart), V(m.T) + 2.0) : Math.max(uOut, V(m.T) + 2.0),
        ['s3'], 3, 'coin ' + m.id);
    }
    if (real && arm !== 'F') {
      // the stop: each time the walking chip shows "Standing" after the touch, up to the restart (until it leaves it, at
      // least 0.8 s), with its cause (the stop-signal candidate cells above our threshold, or its walking neurons quiet)
      if (chip) {
        standWindows(rec, chip, m, restart ?? m.Tend + 0.3).forEach((sw, j) => {
          add(sw.cause === 'S' ? 'r3StopS' : 'r3StopF', V(sw.t0), Math.max(V(sw.t1), V(sw.t0) + 0.8), ['s4'], 3, `stop ${m.id} ${j + 1}`, { late: 0.6 });
        });
      }
      if (m.tMove !== null) add('r3Tongue', V(m.tMove), Math.max(uOut, V(m.tMove) + 2.4), ['s5'], 3, 'tongue ' + m.id);
      if (fx.graze && m.usedUp) {
        // the graze line once the coin is used up (no more input can come from it, so "only grazed" and the spike
        // count are known then)
        const key = 'r3Graze_' + m.id;
        game.dyn[key] = grazeText(fx.graze);
        add(key, V(m.Tend), V(m.Tend) + 4.0, ['s5'], 3, 'graze ' + m.id);
      }
      if (restart !== null && restart !== undefined) add('r3Restart', V(restart), V(restart) + 3.2, ['s4'], 3, 'restart ' + m.id, { late: 1.5 });
    } else if (real && arm === 'F') {
      // arm F: our program walks it straight through; from its first tongue-neuron spike (with the tongue disclosure)
      if (m.s1 !== null) add('r3CoinF', V(m.s1), Math.max(V(m.s1) + 3.0, uOut + 1.0), ['s4'], 3, 'coin F ' + m.id);
    } else if (scr && arm === 'F') {
      // the scrambled twin of arm F: no tongue-neuron spike in the first 0.1 s of the touch (none came at all)
      const silent = rec.spikesIn('MN9_L', m.T - 1e-9, m.T + 0.1).length + rec.spikesIn('MN9_R', m.T - 1e-9, m.T + 0.1).length === 0;
      if (silent) add('r3ScrF1', V(m.T + 0.1), V(m.T + 0.1) + 3.5, ['s4'], 3, 'coin scr ' + m.id, { late: 1.0 });
    }
  }
  // each enemy: the no-shortcut line while it is on screen (frame entry to its pop), the hit line at its hit (with the
  // hit flash and pop named as ours); the level-code line at the first enemy; the scrambled twin's result at its first hit
  const firstEn = game.enemies.filter((e) => e.start !== null).sort((a, b) => a.start - b.start)[0] || null;
  let firstHit = true;
  for (const e of game.enemies) {
    if (e.start === null) continue;
    const enter = enterOf(e), end = popOf(e);
    add('r3Danger', V(enter), Math.max(V(end), V(enter) + 0.8), ['s3'], 2, 'enemy ' + e.id);
    // the eyes line while an enemy is on screen (the danger cells get only what our eye model sends through its wiring)
    add('r3Eyes', V(enter) + 0.25, Math.max(V(end), V(enter) + 1.0), ['s5'], 1, 'enemy eyes ' + e.id);
    if (e === firstEn) add('levelCode', V(enter), Math.max(V(enter) + 2.05, V(e.hit ? e.hit.t : end)), ['s4'], 1, 'first enemy');
    if (e.hit && P.hitfx > 0) {
      add('r3Hit', V(e.hit.t), V(e.hit.t) + 2.6, ['s4'], 3, 'hit ' + e.id);
      // fix pass (scrhits=all, labels M3): "all 48 enemies hit it" (the never-say list has "every enemy"); every = the
      // task's binding line word for word (r3ScrF2)
      if (scr && arm === 'F' && firstHit) add(P.scrhits === 'every' ? 'r3ScrF2' : 'r3ScrF2all', V(e.hit.t), V(e.hit.t) + 3.2, ['s5'], 3, 'scrambled hits');
      firstHit = false;
    }
    // after its pop the walking program's line comes back while no coin is open (e.g. on to the flagpole)
    const uBack = Math.max(V(end), V(enter) + 0.8) + 1.0;
    const tBack = W.simAt ? W.simAt(uBack) : end + 0.25;
    if (!coinOpen(tBack)) add(walkKey, uBack, uBack + 6.0, ['s3'], 0, 'after enemy ' + e.id, { late: 1.0 });
  }
  return finish(game, cands);
}

// place the lines and keep the ones that found no slot (for the checks)
function finish(game, cands) {
  const items = schedule(cands);
  game.labels3Dropped = cands.filter((c) => c.dropped).map((c) => [c.key, c.why]);
  return items;
}

const FADE_OUT = 0.35, GAP = 0.05;
export const CUT_FADE = 0.15;       // a line cut by an event fades out this fast (video s); the new line starts after it
const MIN_SHOWN = 0.8;              // a line is cut by a lower-priority-2 line only after this long on screen (video s)
// place the candidate lines into the slots in the order they start (see buildLabels3). An attempt that fails is tried
// again 0.05 s later (up to the line's `late` limit), in time order with every other attempt, so a line placed late can
// never overlap one placed after it. A line is cut by a priority-3 line (an event: touch, stop, tongue, restart, hit)
// after 0.05 s on screen, by any other higher-priority line after MIN_SHOWN, by an equal one after 1.5 s.
function schedule(cands) {
  const items = { s3: [], s4: [], s5: [] };
  // a line cut by an event, or ended by its own input (fix pass: endCut, coinlineend=input), fades out in CUT_FADE
  const endOf = (it) => (it.cut || it.endCut ? it.u1 + CUT_FADE : it.u1 + FADE_OUT + GAP);
  const busyAt = (slot, u) => {
    for (const it of items[slot]) if (u >= it.u0 - 1e-9 && u < endOf(it) - 1e-9) return it;
    return null;
  };
  const queue = cands.map((c, i) => ({ c, u: c.u0, i }));
  const order = (a, b) => a.u - b.u || b.c.prio - a.c.prio || a.i - b.i;
  queue.sort(order);
  while (queue.length) {
    const { c, u, i } = queue.shift();
    let placed = false;
    for (const s of c.slots) if (!busyAt(s, u)) { items[s].push({ ...c, u0: u, slot: s, ev: c.u0 }); placed = true; break; }
    for (const s of c.slots) {
      if (placed) break;
      const it = busyAt(s, u);
      if (!it || it.cut || u >= it.u1 - 1e-9) continue;                // already ending: not cut again
      const shown = u - it.u0;
      const ok = it.prio < c.prio ? shown >= (c.prio >= 3 ? 0.05 : MIN_SHOWN) : it.prio === c.prio && shown >= 1.5 && it.why !== c.why;
      if (!ok) continue;
      it.u1 = u; it.cut = true;
      items[s].push({ ...c, u0: u + CUT_FADE, slot: s, ev: c.u0 });
      placed = true;
    }
    if (placed) continue;
    const nu = u + 0.05;
    if (nu <= c.u0 + c.late + 1e-9 && nu < c.u1 - 0.8) {
      const k = queue.findIndex((q) => order(q, { c, u: nu, i }) > 0);
      queue.splice(k < 0 ? queue.length : k, 0, { c, u: nu, i });
    } else c.dropped = true;
  }
  for (const s of Object.keys(items)) items[s].sort((a, b) => a.u0 - b.u0);
  return items;
}

function sm(x) { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); }
