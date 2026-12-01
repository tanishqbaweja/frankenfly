// Game timeline of a recorded run (run-1 pass, 2026-11-02). Everything here comes from the recording's events and
// spikes and is a pure function of sim time (deterministic in render mode):
//   - when our level code placed each coin (coin_placed), so a coin pops in then and never before;
//   - the recorded hits (hit events: MuJoCo contact of the enemy sphere with the head or thorax meshes);
//   - the enemies dodged: an enemy that started (enemy_start) and has no hit event; counted when the fly has landed
//     and the enemy has reached the spot our level code aimed it at (its planned arrival);
//   - the coins licked: a coin counts only when the MN9-driven tongue reached it (moment.licked), at its last bite;
//   - the on-screen labels: the report's wording (game/recordings/run1/report.txt, sections 0 and 5) with verify.txt's
//     correction (the drive is UP TO 8 Hz), and when each one shows.
// Nothing on screen may say the fly sees, steers, chooses, aims, tastes, likes, eats, licks or wants anything.
// Fix pass (2026-11-02, game/RUN1_FIX_NOTES.txt): F2 a dodged enemy pops once its dodge is counted (ours, named in the
// jump label); F5 the coin rule line at the first coin; F6 "silent (0 of 48 coins in 16 runs)" without "too", the
// scrambled-wiring line only at the start, never more than labmax rows; F7 an enemy's labels start when it enters the
// frame (setEnemyWindows, from the camera) and the level-code line stays at least 2 s while the first enemy is seen.
// Run-2 pass (2026-11-02, game/RUN2_BUILD_NOTES.txt): "sugar-sensing cells" (run 1's recordings say "sugar-taste": the
// page overrides it); T4 "Hit flash and enemy pop: our animation." at each hit (slot 5; at hit 1 it takes over from the
// level-code line); T6 the danger label ends when its enemy has popped (dangerend=pop); causal=1 label windows start at
// or after their event; level run 2's labels (labelset=run2): REPORT.md section 6 with the main session's overrides,
// each line while its subject is on screen (buildLabels2), at most 4 rows.
// Fix1 pass (2026-11-02, game/RUN2_FIX_NOTES.txt): the escape spikes that start no jump and their line at the raster
// (gfrepeat), the first coin's level-code line where it fits (coincode), pops named on time (popname), the split
// screen's label rows (compactItems2).
// Run-3 pass (2026-11-02, game/RUN3_BUILD_NOTES.txt): level run 3's label set (labelset=run3: REPORT.md section 6 with
// VERIFY.md section 9's wording, js/run3.js buildLabels3), lines that end on the event that replaces them (cut), the
// score's coin counter for coins used up (coincount=usedup), the no-enemy line's wording.
// Run-3 fix pass (2026-11-02, game/RUN3_FIX_NOTES.txt): a coin's sugar line that ends with its input fades like a cut line
// (coinlineend=input), and 89301's hit count line without "every enemy" (r3ScrF2all, scrhits=all).
import { clamp } from './util.js';
import { isRun2, earlyJumps, firstForward, firstStand } from './run2.js';
import { buildLabels3, CUT_FADE } from './run3.js';

// Label wording. Real wiring: the five labels of report.txt section 5 (label 3 corrected to "up to 8 Hz"). Scrambled
// wiring: the halves of labels 3 and 5 that hold there (its escape and tongue neurons never fired), plus the report's
// scrambled-clip lines. The counts (0 of 48 ...) are run 1's 16 scrambled runs (report.txt, Table 1).
export const TXT = {
  run: 'Recorded run, re-rendered.',
  walking: 'Walking: our program.',
  danger: 'Our code spots each enemy and switches on its danger cells (up to 8 Hz, our setting); its wiring fires the escape neuron.',
  dangerScr: 'Our code spots each enemy and switches on its danger cells (up to 8 Hz, our setting).',
  noEscape: 'Same enemies, same danger cells: the escape neuron never fired (0 of 48 enemies in 16 runs).',
  jump: 'Jump and landing assist: our animation.',
  jumpPop: 'Jump, landing assist and enemy pop: our animation.',
  coin: 'Touching a coin switches on its sugar-sensing cells (our game rule); its tongue neuron fires through its wiring.',
  coinScr: 'Touching a coin switches on its sugar-sensing cells (our game rule).',
  coinRule: 'A coin counts only if its tongue neuron fires (our game rule).',
  tongueSilent: 'Its tongue neuron stayed silent (0 of 48 coins in 16 runs).',
  scrambled: 'Scrambled wiring: every connection rewired at random (the same number in and out per neuron).',
  levelCode: 'Our level code puts the coins in its path and aims the enemies at it.',
  eyeTitle: 'Eye view: drawn by our code, not used by its brain in this run',
  hitPop: 'Hit flash and enemy pop: our animation.',
  // level run 2 (REPORT.md section 6, lines 474-510, with the main session's overrides)
  r2Run: 'Recorded run, re-rendered.',
  r2Walking: 'Walking program: ours. When it walks or stands: its own walking neurons, read through our mapping.',
  r2Eyes: 'Its eyes: our optics and our motion detector (twice its calibrated strength) feed its motion-sensing cells.',
  r2StripesA: 'Moving sky stripes for one second (0.5-1.5 s): our input.',
  r2StripesB: "Moving sky stripes for one second every 5 s: our level's rule, whatever the fly does.",
  r2Danger: 'Our code spots each enemy and switches on its danger cells (up to 8 Hz, our setting); our eye model feeds them too. Its wiring fires the escape neuron.',
  r2Jump: 'Jump and landing assist: our animation, started by its escape neuron. Escape-neuron spikes with no enemy: ignored by our rule.',
  r2CoinSugar: 'Touching a coin switches on its sugar-sensing cells for half a second (our game rule).',
  r2CoinStop: 'Two of its stop-signal candidate cells fire and its walking neuron goes quiet, so our mapping stands it still.',
  r2Tongue: 'Its tongue neuron fires through its wiring.',
  r2WalkStart: 'About a fifth of a second after the stripes start moving, its forward-walking neuron, DNg100, switches on, and our code moves the legs: 32 of 32 runs.',
  r2Restart: 'Our sugar input ends. Its walking neuron comes back on with no new moving stripes, and it walks on: 96 of 96 coins.',
  r2Early: 'Its escape neuron fired early, with the enemy still far away. Our rule jumps on the first spike; the enemy was aimed at where it would have been.',
  r2NoEnemy: 'Escape-neuron spike, no enemy: ignored (no jump).',
  r2Pop: 'Enemy pop: our animation.',
  r2Scrambled: 'Scrambled wiring: every connection rewired at random (the same number in and out per neuron).',
  r2ScrSame: 'Same moving stripes: its walking neurons never fired. It never took a step: 0 of 32 runs, 40 seconds each.',
  r2ScrNone: 'Coins and enemies appear only when the fly comes near, so none appeared.',
  r2EyeTitle: 'Eye view: our optics model',
  r2EyeSub: 'input to our motion detector, which feeds its motion cells',
  // fix1 pass (2026-11-02, game/RUN2_FIX_NOTES.txt)
  // labels M4 (popname): label 6 in run 1's jumpPop form, for a jump whose pop line could not start with the pop
  r2JumpPop: 'Jump, landing assist and enemy pop: our animation, started by its escape neuron. Escape-neuron spikes with no enemy: ignored by our rule.',
  // look M2 (gfrepeat=line): an escape-neuron spike that starts no jump (the enemy has had its jump), above the raster
  r2GfAgain: 'Escape neuron fired again: our rule jumps once per enemy (the pop is our animation; the enemy was still there in the sim).',
  r2GfAgain1: 'Escape neuron fired again: our rule jumps once per enemy',
  r2GfAgain2: '(the pop is our animation; the enemy was still there in the sim).',
  // labels M1 (compactlabels=1): the split screen's rows merge two pairs of section-6 lines, word for word
  c2DriftA: 'Moving sky stripes for one second (0.5-1.5 s): our input. Its eyes: our optics and our motion detector (twice its calibrated strength) feed its motion-sensing cells.',
  c2DriftB: "Moving sky stripes for one second every 5 s: our level's rule, whatever the fly does. Its eyes: our optics and our motion detector (twice its calibrated strength) feed its motion-sensing cells.",
  c2StopTongue: 'Two of its stop-signal candidate cells fire and its walking neuron goes quiet, so our mapping stands it still. Its tongue neuron fires through its wiring.',
  // run-3 pass (2026-11-02): level run 3, REPORT.md section 6 with VERIFY.md section 9's wording where they differ (the
  // verifier wins) and the main-session note; never the recordings' draft labels, never the coin-state word
  r3Walking: 'Walking program: ours. Walk or stand: its own walking neurons, read through our mapping.',
  r3WalkingF: 'Walking program: ours, always on in this run (its walking neurons are recorded, not used).',
  r3Eyes: 'Its eyes: our optics and our motion detector (twice its calibrated strength) feed only its motion-sensing cells.',
  r3Stripes: 'Moving sky stripes for one second (0.5-1.5 s): our input.',
  r3Danger: 'No shortcut: our code never switches on its danger cells. Only our eye model reaches them, through its own wiring.',
  // the coin rule, word for word, in two lines (one pill would run past the chips at 1080p)
  r3Rule1: "Coins, our game rule: only its mouthparts or a foot switch on its sugar-sensing cells (any foot switches on all six legs' cells), only while touching.",
  r3Rule2: 'Antennae do nothing. A coin runs out after half a second of touching.',
  r3WalkStart: 'About a quarter of a second after our stripes start moving, its forward-walking neuron DNg100 switches on and our program moves the legs (16 of 16 runs).',
  // 89001 c1 (VERIFY.md section 9) as its three sentences, each from its event
  r3Mouth: 'Mouthparts in the coin: our sugar input is on.',
  r3StopS: 'Its stop-signal candidate cells pass our threshold, so our mapping stands it still.',
  r3Tongue: 'Its tongue motor neuron fires through its wiring (the tongue movement is our animation of those spikes).',
  // when the stand comes from its walking neurons going quiet instead (S below our threshold; REPORT.md's own phrase)
  r3StopF: 'Its walking neuron goes quiet, so our mapping stands it still.',
  r3Foot: 'A foot touches first: its leg sugar-sensing cells are on (our input).',
  r3Restart: 'Half a second of touching used up: our input stops. Its walking neuron comes back on, and it walks on.',
  r3CoinF: 'Our program walks it straight through; its tongue neuron still fires (45 of 46 coins).',
  r3TongueTag: 'Tongue movement: our animation, timed by its tongue motor neuron (MN9)',
  r3Hit: 'Its escape neuron did not fire before the enemy touched it.',
  r3NoEnemy: 'Escape-neuron spike, no enemy: ignored by our rule (no jump).',
  r3Scrambled: 'Scrambled wiring: every connection rewired at random (each neuron keeps its number of connections).',
  r3ScrSame: 'Same moving stripes: its walking neurons never fired. It never took a step (0 of 16 runs, 40 s each).',
  r3ScrNone: 'Coins and enemies appear only when the fly comes near, so none appeared.',
  // 89301 (the task's wording, VERIFY.md correction 3: never "its mouthparts reach every coin"), as its two halves
  r3ScrF1: 'Our program walks it. Its mouthparts reached 46 of 48 coins in this group; its tongue neuron fired at none.',
  r3ScrF2: 'Its escape neuron never fired; every enemy hit it (48 of 48).',
  // run-3 fix pass (scrhits=all, labels M3): the same count without the never-say phrase "every enemy"
  r3ScrF2all: 'Its escape neuron never fired; all 48 enemies hit it.',
  r3EyeTitle: 'Eye view: our optics model',
  r3EyeSub: 'the input of its motion cells',
};

// real | scrambled | synthetic (P.wiring forces real / scrambled)
export function wiringOf(recJson, P) {
  if (P && (P.wiring === 'real' || P.wiring === 'scrambled')) return P.wiring;
  if (recJson.synthetic) return 'synthetic';
  const w = recJson.provenance && recJson.provenance.run && recJson.provenance.run.wiring;
  if (w === 'real' || w === 'scrambled') return w;
  const s = [recJson.label, recJson.brain_label, recJson.labels && recJson.labels.Wiring].filter(Boolean).join(' ');
  return /scrambl|shuffl/i.test(s) ? 'scrambled' : 'real';
}

// true only when the recording says its eye columns are the brain's input (run 1: they are not)
export function eyeIsBrainInput(recJson) {
  const eye = recJson.eye;
  if (!eye || !eye.frames || !eye.columns) return false;
  if (eye.used_by_brain === true) return true;
  if (eye.used_by_brain === false) return false;
  const s = [eye.what, recJson.provenance && recJson.provenance.eye_columns].filter(Boolean).join(' ');
  return !/not use|not used|does not use|doesn't use/i.test(s);
}

const pop = (x) => (x < 0 ? 0 : Math.exp(-x / 0.3));

export class Game {
  // rec: Recording; level: the level JSON; moments: Moments; warp: TimeWarp; P: page parameters
  constructor(rec, level, moments, warp, P) {
    this.rec = rec;
    this.moments = moments;
    this.warp = warp;
    this.P = P;
    this.wiring = wiringOf(rec.rec, P);
    const ev = rec.rec.events || [];
    const num = (x) => Number.isFinite(x);
    // our level code placing each coin
    this.placed = {};
    for (const e of ev) if (e.type === 'coin_placed' && e.id && num(e.t)) this.placed[e.id] = Math.min(this.placed[e.id] ?? Infinity, e.t);
    // recorded hits
    this.hits = ev.filter((e) => e.type === 'hit' && num(e.t)).map((e) => ({ t: e.t, enemy: String(e.enemy ?? ''),
      geom: String(e.geom || '') })).sort((a, b) => a.t - b.t);
    // enemies: start, jump (jump_start carries the enemy's index) and its landing, planned arrival, dodge time
    const firstT = (type, id) => { const x = ev.filter((e) => e.type === type && e.id === id && num(e.t)).map((e) => e.t); return x.length ? Math.min(...x) : null; };
    const landings = ev.filter((e) => e.type === 'landing' && num(e.t)).map((e) => e.t).sort((a, b) => a - b);
    const jumps = ev.filter((e) => e.type === 'jump_start' && num(e.t)).map((e) => {
      const id = Number.isInteger(e.enemy) ? rec.enemyIds[e.enemy] : (e.enemy === undefined ? null : String(e.enemy));
      return { t: e.t, enemy: id, land: landings.find((x) => x > e.t) ?? e.t + 0.08 };
    });
    this.jumps = jumps;
    this.enemies = rec.enemyIds.map((id) => {
      const start = firstT('enemy_start', id);
      const spec = (level.enemies || []).find((x) => x.id === id) || {};
      const arrive = spec.path && num(spec.path.arrive_ms) ? spec.path.arrive_ms / 1000 : 1.0;
      const hit = this.hits.find((h) => h.enemy === id) || null;
      const jump = jumps.find((j) => j.enemy === id) || null;
      let dodgeT = null;
      if (start !== null && !hit) dodgeT = Math.max(jump ? jump.land : start + arrive, start + arrive) + 0.02;
      return { id, start, arrive, gone: firstT('enemy_gone', id), hit, jump, dodgeT };
    });
    // score events (sim times). Run-3 pass (coincount=usedup): the coins used up (our half-second rule), counted at their
    // first state-2 frame; licked = runs 1-2 (the MN9-driven tongue reached it)
    this.lickT = (P.coincount === 'usedup' ? moments.list.filter((m) => m.usedUp) : moments.list.filter((m) => m.licked))
      .map((m) => m.Tend).sort((a, b) => a - b);
    this.dodgeT = this.enemies.map((e) => e.dodgeT).filter((x) => x !== null).sort((a, b) => a - b);
    this.hitT = this.hits.map((h) => h.t);
    // pops (ours): a hit enemy squashes and vanishes in 90 ms of sim time (as before); a dodged enemy pops over poplen
    // video seconds at the base speed, from the moment its dodge is counted (F2)
    this.popDodge = Math.max(0.02, (Number.isFinite(P.poplen) ? P.poplen : 0.3) * (P.speed || 0.25));
    this.enemyWin = {};           // id -> {enter, exit} (sim), from the camera (F7)
    // run-2 pass: which label set; the early jumps (REPORT.md section 5); the escape spikes with no enemy (raster callout)
    const ls = String(P.labelset || 'auto');
    // run-3 pass: labelset=run3 (js/run3.js resolveRun3 sets it for a level-run-3 recording)
    this.run3 = ls === 'run3';
    this.run2 = !this.run3 && (ls === 'run2' || (ls === 'auto' && isRun2(rec.rec)));
    this.early = new Set(this.run2 ? earlyJumps(rec.rec, P) : []);
    this.noEnemy = ev.filter((e) => e.type === 'gf_no_enemy' && num(e.t)).map((e) => e.t).sort((a, b) => a - b);
    // fix1 (look M2, gfrepeat): each jump's escape spike (the GF spike event of its enemy, else the last GF spike up to
    // 0.1 s before the jump, as camera.js takes it); every recorded GF spike is then a jump's (from its spike to its
    // landing), a no-enemy spike (gf_no_enemy), or a repeat that starts no jump (our rule jumps once per enemy)
    const gfAll = [...(rec.spikes.GF_R || []), ...(rec.spikes.GF_L || [])].filter((t) => t <= rec.t1 + 1e-9).sort((a, b) => a - b);
    for (const j of jumps) {
      const e = ev.find((x) => x.type === 'spike' && String(x.channel || '').startsWith('GF') && x.enemy !== undefined &&
        String(x.enemy) === String(j.enemy) && num(x.t) && x.t <= j.t + 1e-9);
      const before = gfAll.filter((g) => g <= j.t + 1e-9 && j.t - g < 0.1);
      j.ts = e ? e.t : before.length ? before[before.length - 1] : j.t - 0.003;
    }
    const inJump = (t) => jumps.some((j) => t >= j.ts - 1e-6 && t <= j.land + 1e-6);
    // recorded runs only (our jump rule); a synthetic test recording's scripted spikes are not runs of that rule
    const recRun = this.wiring === 'real' || this.wiring === 'scrambled';
    this.gfRepeat = recRun ? gfAll.filter((t) => !inJump(t) && !this.isNoEnemySpike(t)) : [];
    this.buildRcallout();
    this.buildLabels();
  }

  // fix1: the line above the raster: the no-enemy line (nmecallout) and, with gfrepeat=line, the "fired again" line,
  // each from its spike for 2.6 s of video (+0.4 s fade); the same line again within that merges, another line waits
  // until the one before has faded (never needed in these runs)
  buildRcallout() {
    const V = (t) => this.warp.videoAt(t);
    const list = [];
    if (this.P.nmecallout > 0) for (const t of this.noEnemy) list.push({ key: 'r2NoEnemy', u0: V(t), u1: V(t) + 2.6, t });
    if (this.P.gfrepeat === 'line') for (const t of this.gfRepeat) list.push({ key: 'r2GfAgain', u0: V(t), u1: V(t) + 2.6, t });
    list.sort((a, b) => a.u0 - b.u0);
    for (let i = 1; i < list.length; i++) {
      const p = list[i - 1], c = list[i];
      if (c.key === p.key && c.u0 <= p.u1 + 0.4) { p.u1 = Math.max(p.u1, c.u1); list.splice(i, 1); i--; continue; }
      if (c.u0 < p.u1 + 0.4) { const s = p.u1 + 0.4 - c.u0; c.u0 += s; c.u1 += s; }
    }
    this.rcList = list;
  }

  // fix1: the raster callout at video time u: {key, a} or null (the run-2 pass's noEnemyAt, generalised)
  rcalloutAt(u) {
    let best = null;
    for (const it of this.rcList || []) {
      if (u < it.u0 || u > it.u1 + 0.4) continue;
      const a = Math.min(sm((u - it.u0) / 0.2), 1 - sm((u - it.u1) / 0.4));
      if (!best || a > best.a) best = { key: it.key, a };
    }
    return best;
  }

  // fix1: true for an escape spike that gets no "Escape neuron fired" pill over the fly: a no-enemy spike (its line is
  // above the raster), and with gfrepeat=line a repeat that starts no jump (its line is above the raster too)
  isQuietGf(ts) {
    if (this.isNoEnemySpike(ts)) return true;
    return this.P.gfrepeat === 'line' && (this.gfRepeat || []).some((t) => Math.abs(t - ts) < 0.0015);
  }

  // run-2 pass: the raster callout at an escape-neuron spike with no enemy (its opacity at video time u, 0..1)
  noEnemyAt(u) {
    let a = 0;
    if (!(this.P.nmecallout > 0)) return 0;
    for (const t of this.noEnemy) {
      const u0 = this.warp.videoAt(t);
      const x = u - u0;
      if (x < 0 || x > 3.0) continue;
      a = Math.max(a, Math.min(sm(x / 0.2), 1 - sm((x - 2.6) / 0.4)));
    }
    return a;
  }

  // true when sim time ts is within 1.5 ms of an escape spike with no enemy (the fly callout stays off then)
  isNoEnemySpike(ts) {
    return this.noEnemy.some((t) => Math.abs(t - ts) < 0.0015);
  }

  // a dodged enemy pops (F2): on unless dodgepop=0
  get dodgePopOn() { return this.P.dodgepop > 0 && (this.wiring === 'real' || this.wiring === 'scrambled'); }

  // sim time an enemy is gone from the screen for good (its pop done), or null (it walks out as recorded)
  popEnd(id) {
    const e = this.enemies.find((x) => x.id === id);
    if (!e) return null;
    if (e.hit && this.P.hitfx > 0) return e.hit.t + 0.09;
    if (e.dodgeT !== null && this.dodgePopOn) return e.dodgeT + this.popDodge;
    return null;
  }

  // F7: when each enemy is first and last on screen (sim times, from the camera); rebuilds the label windows
  setEnemyWindows(win) {
    this.enemyWin = win || {};
    this.buildLabels();
  }

  // a coin's spawn progress at sim time t: null = no placement event (shown from the start), else 0 before, 0..1 in
  // the 0.14 s pop, 1 after
  spawn(id, t) {
    const tp = this.placed[id];
    if (!(this.P.coinspawn > 0)) return null;
    // run-2 pass (unplaced=hide): in a recorded run a coin our level code never placed is never shown (level run 2's
    // scrambled fly never comes near one); unplaced=show = drawn from the start, as before
    if (tp === undefined) return (this.wiring === 'real' || this.wiring === 'scrambled') && this.P.unplaced !== 'show' ? 0 : null;
    return clamp((t - tp) / 0.14, 0, 1) * (t >= tp ? 1 : 0);
  }

  // score at sim time t (video time u for the pops): {licked, dodged, hits, popL, popD, popH}
  score(t, u) {
    const cnt = (arr) => { let n = 0, last = -Infinity; for (const x of arr) if (x <= t) { n++; last = x; } return [n, last]; };
    const [l, lt] = cnt(this.lickT), [d, dt] = cnt(this.dodgeT), [h, ht] = cnt(this.hitT);
    const pu = (x) => (x === -Infinity ? 0 : pop(u - this.warp.videoAt(x)));
    return { licked: l, dodged: d, hits: h, popL: pu(lt), popD: pu(dt), popH: pu(ht),
      total: { licked: this.lickT.length, dodged: this.dodgeT.length, hits: this.hitT.length } };
  }

  // hit effects at sim time t: the fly's red flash (0..1, two blinks) and, per hit, the pop's progress
  flash(t) {
    let f = 0;
    for (const h of this.hits) {
      const d = t - h.t;
      if (d < 0 || d > 0.2) continue;
      const blink = (a, len) => { const x = (d - a) / len; return x < 0 || x > 1 ? 0 : Math.min(1, x / 0.15) * (1 - x) ** 1.5; };
      f = Math.max(f, blink(0, 0.07), 0.75 * blink(0.085, 0.07));
    }
    return f;
  }

  // the enemy's pop at sim time t: null (none), or {kind: 'hit' | 'dodge', p} with p 0..1 while it pops, >= 1 gone.
  // A hit: squash about its feet and vanish over 90 ms of sim time (F8: the feet stay on the ground). A dodge (F2):
  // shrink about its feet over poplen once the dodge is counted, so it never walks back across the fly.
  enemyPop(id, t) {
    const e = this.enemies.find((x) => x.id === id);
    if (!e) return null;
    if (e.hit && this.P.hitfx > 0) return t < e.hit.t ? null : { kind: 'hit', p: (t - e.hit.t) / 0.09 };
    if (e.dodgeT !== null && this.dodgePopOn) return t < e.dodgeT ? null : { kind: 'dodge', p: (t - e.dodgeT) / this.popDodge };
    return null;
  }

  // The on-screen labels of a real run (fixed slots, so nothing jumps when another label fades):
  //   chip   run tag + "Recorded run, re-rendered." + "Walking: our program." (always, one row)
  //   s3/s4  what is happening now (an enemy, a jump, a coin touch), two lines; the scrambled run's
  //          "Scrambled wiring: ..." line sits in s3 for its first scrline seconds (F6)
  //   s5     where coins and enemies first appear: our level code places them; the coin rule at the first coin (F5)
  // So at most labmax (4) rows show at once. Windows are in video time; overlapping windows in a slot are pushed back
  // so one label fades before the next. Enemy labels start when the enemy enters the frame (F7, enemylabels=frame).
  buildLabels() {
    if (this.run3) { this.labels = buildLabels3(this); return; }
    if (this.run2) return this.buildLabels2();
    const W = this.warp, V = (t) => W.videoAt(t);
    const P = this.P;
    const causal = P.causal > 0;
    const real = this.wiring === 'real', scr = this.wiring === 'scrambled';
    const items = { s3: [], s4: [], s5: [] };
    const byFrame = P.enemylabels !== 'trigger';
    const enterOf = (e) => (byFrame && this.enemyWin[e.id] && Number.isFinite(this.enemyWin[e.id].enter) ? Math.max(e.start, this.enemyWin[e.id].enter) : e.start);
    // T6: the danger label (and the scrambled no-escape line) end when the enemy has popped (dangerend=pop)
    const endOf = (e) => {
      const pe = P.dangerend === 'pop' ? this.popEnd(e.id) : null;
      if (pe !== null) return pe;
      return e.hit ? e.hit.t + 0.35 : e.jump ? e.jump.land + 0.35 : e.start + e.arrive + 0.35;
    };
    if (real || scr) {
      const firstTouch = this.moments.list.length ? Math.min(...this.moments.list.map((m) => m.T)) : Infinity;
      if (scr && P.scrline > 0) {
        // F6: the scrambled-wiring line only at the start (the run tag keeps saying "Scrambled wiring"), clear of the
        // first coin's label in the same slot
        const end = Math.min(P.scrline, Number.isFinite(firstTouch) ? V(firstTouch) - 0.45 : Infinity);
        if (end > 0.6) items.s3.push({ key: 'scrambled', u0: 0, u1: end, why: 'scrambled wiring' });
      }
      for (const m of this.moments.list) {
        const uOut = V(m.tOut) + 0.25;
        items.s3.push({ key: real ? 'coin' : 'coinScr', u0: V(m.T), u1: uOut, why: 'coin ' + m.id });
        // causal=1: "stayed silent" once no tongue-neuron spike has come in the first 0.1 s of the touch
        const silent = causal ? this.rec.spikesIn('MN9_L', m.T - 1e-9, m.T + 0.1).length + this.rec.spikesIn('MN9_R', m.T - 1e-9, m.T + 0.1).length === 0
          : m.nSpikes === 0;
        if (m.licked && m.tMove !== null) items.s4.push({ key: 'tongue', u0: V(m.tMove), u1: uOut, why: 'tongue ' + m.id });
        else if (!m.licked && silent) items.s4.push({ key: 'tongueSilent', u0: V(m.T + 0.1), u1: uOut, why: 'silent ' + m.id });
        else if (m.tMove !== null) items.s4.push({ key: 'tongue', u0: V(m.tMove), u1: uOut, why: 'tongue ' + m.id });
      }
      for (const e of this.enemies) {
        if (e.start === null) continue;
        const enter = enterOf(e);
        const end = endOf(e);
        items.s3.push({ key: scr ? 'dangerScr' : 'danger', u0: V(enter), u1: Math.max(V(end), V(enter) + 0.8), why: 'enemy ' + e.id });
        if (e.jump) items.s4.push({ key: this.dodgePopOn && e.dodgeT !== null ? 'jumpPop' : 'jump', u0: V(e.jump.t),
          u1: Math.max(V(e.jump.land + 0.45), e.dodgeT !== null ? V(e.dodgeT + this.popDodge) + 0.3 : 0), why: 'jump ' + e.id });
        if (scr) {
          // causal=1: from the frame entry (+0.1 s), never keyed to the hit to come (the fix pass: 0.4 s before it)
          const a = causal ? Math.max(enter + 0.1, e.start + 0.35) : Math.max(enter, e.hit ? Math.max(e.start + 0.35, e.hit.t - 0.4) : e.start + 0.35);
          const b = P.dangerend === 'pop' && this.popEnd(e.id) !== null ? this.popEnd(e.id) : e.hit ? e.hit.t + 0.4 : e.start + e.arrive + 0.4;
          items.s4.push({ key: 'noEscape', u0: V(a), u1: Math.max(V(b), V(a) + 0.8), why: 'noescape ' + e.id });
        }
        // T4: our hit effects named at each hit (slot 5)
        if (e.hit && P.hitlabel > 0 && P.hitfx > 0) items.s5.push({ key: 'hitPop', u0: V(e.hit.t), u1: V(e.hit.t) + 2.2, why: 'hit ' + e.id });
      }
      const firstCoin = Math.min(...Object.values(this.placed), Infinity);
      const firstEn = this.enemies.filter((e) => e.start !== null).sort((a, b) => a.start - b.start)[0] || null;
      if (Number.isFinite(firstCoin)) items.s5.push({ key: 'levelCode', u0: V(firstCoin), u1: V(firstCoin) + 3.2, why: 'first coin' });
      // F5: the coin rule, at the first coin (after the level-code line, through the score's change)
      const m1 = this.moments.list.slice().sort((a, b) => a.T - b.T)[0] || null;
      if (m1) {
        const u0 = Math.max(V(m1.T), Number.isFinite(firstCoin) ? V(firstCoin) + 3.2 + 0.4 : -Infinity);
        const u1 = Math.max(V(m1.tOut) + 0.6, (m1.licked ? V(m1.Tend) : V(m1.T)) + 1.4, u0 + 1.6);
        items.s5.push({ key: 'coinRule', u0, u1, why: 'coin rule ' + m1.id });
      }
      // F7: the level-code line from when the first enemy enters the frame, at least 2 s, and on to its spike or hit
      if (firstEn) {
        const enter = enterOf(firstEn);
        const ev = firstEn.hit ? firstEn.hit.t : firstEn.jump ? firstEn.jump.t : firstEn.start + firstEn.arrive;
        // T4: at hit 1 the hit line takes over slot 5 (the level-code line has done its job by then)
        const u1 = firstEn.hit && P.hitlabel > 0 && P.hitfx > 0 ? Math.max(V(enter) + 0.8, V(firstEn.hit.t) - 0.42)
          : Math.max(V(enter) + 2.05, V(ev) + 0.4);
        items.s5.push({ key: 'levelCode', u0: V(enter), u1, why: 'first enemy' });
      }
    }
    this.labels = settle(items);
  }

  // Level run 2 (labelset=run2): REPORT.md section 6 with the main session's overrides. The tag row says "Real wiring
  // | Recorded run, re-rendered." (or "Scrambled wiring | ..."); three slots show each line while its subject is on
  // screen, so the stack never passes 4 rows:
  //   real:  start          s3 walking program
  //          first drift    s3 stripes (arm A / B), s4 eyes, s5 walk start (at its first forward command)
  //          after it       s3 walking program again, s5 level code (first coin placed)
  //          each coin      s3 sugar, s4 stop (from its stand command), s5 tongue (from the tongue's first move),
  //                         then s4 restart (its first forward command after our sugar input ended)
  //          each enemy     s3 danger (frame entry to its pop), s4 jump (from the jump), s5 early-jump line (88201 e1)
  //                         or enemy pop / hit; the first enemy's level-code line in s5
  //          later drifts   s5 stripes (arm B), dropped if they would come late
  //   scrambled:            s3 scrambled wiring (start), s4 "Same moving stripes ..." at each drift, s5 "Coins and
  //                         enemies ..." after the first drift
  // fix1 pass (game/RUN2_FIX_NOTES.txt):
  //   popname=auto (labels M4): an enemy pop whose own line cannot start within 2 frames of the pop (slot 5 busy, or the
  //     slot-3 fallback after the danger line) is named by its jump label instead, in run 1's jumpPop form, which is up
  //     from the jump until 0.3 s after the pop; the late line is left out. jump = that form for every jump with a pop;
  //     line = the run-2 pass.
  //   coincode=free (labels M3): the first coin's level-code line goes into slot 4 or 5, whichever lets it show longest
  //     between the lines already there (it never pushes a coin line back); s5 = the run-2 pass.
  //   compact=1 + compactlabels=1 (labels M1): the split screen's rows (compactItems2).
  buildLabels2() {
    const pm = String(this.P.popname || 'line');
    const withPop = this.enemies.filter((e) => e.start !== null && !e.hit && e.jump && e.dodgeT !== null && this.dodgePopOn).map((e) => e.id);
    const named = new Set(pm === 'jump' && this.wiring === 'real' ? withPop : []);
    let items = this.labelItems2(named);
    if (pm === 'auto' && this.wiring === 'real') {
      for (let pass = 0; pass < 4; pass++) {
        const late = this.latePops(items, named, withPop);
        if (!late.length) break;
        for (const id of late) named.add(id);
        items = this.labelItems2(named);
      }
    }
    this.popByJump = [...named];
    this.labels = items;
  }

  // the dodged enemies (with a jump) whose pop line starts more than 2 frames (1/30 s) after the pop, or is missing
  latePops(items, named, withPop) {
    const V = (t) => this.warp.videoAt(t);
    const all = Object.values(items).flat();
    const out = [];
    for (const id of withPop) {
      if (named.has(id)) continue;
      const e = this.enemies.find((x) => x.id === id);
      const line = all.find((x) => x.why === 'pop ' + id);
      if (!line || line.u0 > V(e.dodgeT) + 1 / 30 + 1e-9) out.push(id);
    }
    return out;
  }

  // fix1 (coincode=free): put a line into whichever of these slots lets it show longest inside [uFrom, uTo], without
  // moving any line already there: from 0.4 s after the line before it (that one has faded) to 0.42 s before the next
  // one (it has faded before that starts). Left out if no slot gives it minLen video s.
  placeFree(items, slots, key, uFrom, uTo, why, minLen = 1.2) {
    let best = null;
    for (const s of slots) {
      const list = items[s].slice().sort((a, b) => a.u0 - b.u0);
      let g0 = -Infinity;
      for (let i = 0; i <= list.length; i++) {
        const nxt = list[i] || null;
        const a = Math.max(uFrom, g0), b = Math.min(uTo, nxt ? nxt.u0 - 0.42 : Infinity);
        if (b - a >= minLen && (!best || b - a > best.b - best.a + 1e-9)) best = { s, a, b };
        if (nxt) g0 = Math.max(g0, nxt.u1 + 0.4);
        if (g0 >= uTo) break;
      }
    }
    if (best) items[best.s].push({ key, u0: best.a, u1: best.b, why, drop: null, placed: best.s });
    return best;
  }

  labelItems2(named) {
    const W = this.warp, V = (t) => W.videoAt(t);
    const P = this.P, rec = this.rec;
    if (P.compact > 0 && P.compactlabels > 0) return this.compactItems2(named);
    const real = this.wiring === 'real', scr = this.wiring === 'scrambled';
    const items = { s3: [], s4: [], s5: [] };
    const t0 = rec.t0, t1 = rec.t1;
    const drifts = ((rec.skyDrift && rec.skyDrift.windows_s) || []).filter(([a, b]) => a < t1 && b > t0);
    const armB = String((rec.skyDrift && rec.skyDrift.arm) || '') === 'B' || drifts.length > 1;
    const enterOf = (e) => (P.enemylabels !== 'trigger' && this.enemyWin[e.id] && Number.isFinite(this.enemyWin[e.id].enter)
      ? Math.max(e.start, this.enemyWin[e.id].enter) : e.start);
    const add = (slot, key, u0, u1, why, drop = null) => {
      if (!(u1 > u0)) return;
      items[slot].push({ key, u0, u1, why, drop });
    };
    const d0 = drifts[0] || null;
    const free = P.coincode === 'free';
    let firstCoin = Infinity;
    if (scr) {
      add('s3', 'r2Scrambled', 0, d0 ? Math.max(V(d0[0]) + 1.6, 4.5) : 4.5, 'scrambled wiring');
      for (const [a, b] of drifts) add('s4', 'r2ScrSame', V(a + 0.3), V(b) + 2.0, 'drift ' + a, 1.0);
      if (d0) add('s5', 'r2ScrNone', V(d0[1]) + 1.2, V(d0[1]) + 5.2, 'none placed');
    } else if (real) {
      const firstTouch = this.moments.list.length ? Math.min(...this.moments.list.map((m) => m.T)) : Infinity;
      if (d0 && V(d0[0]) - 0.42 >= 1.2) add('s3', 'r2Walking', 0, V(d0[0]) - 0.42, 'start');
      else if (!d0) add('s3', 'r2Walking', 0, 4.5, 'start');
      if (d0) {
        add('s3', armB ? 'r2StripesB' : 'r2StripesA', V(d0[0]), V(d0[1]) + 0.6, 'first drift');
        add('s4', 'r2Eyes', V(d0[0]) + 0.25, V(d0[1]) + 0.6, 'first drift');
        const after0 = V(d0[1]) + 1.0, after1 = Number.isFinite(firstTouch) ? V(firstTouch) - 0.42 : after0 + 4;
        if (after1 - after0 >= 1.4) add('s3', 'r2Walking', after0, after1, 'after the first drift');
      }
      const tw = firstForward(rec, t0);
      if (tw !== null) add('s5', 'r2WalkStart', V(tw), V(tw) + 4.2, 'walk start');
      firstCoin = Math.min(...Object.values(this.placed), Infinity);
      if (Number.isFinite(firstCoin) && !free) add('s5', 'levelCode', V(firstCoin), V(firstCoin) + 3.2, 'first coin', 3.0);
      for (const m of this.moments.list) {
        const uOut = V(m.tOut) + 0.25;
        add('s3', 'r2CoinSugar', V(m.T), uOut, 'coin ' + m.id);
        const tStand = firstStand(rec, m.T, m.Tend + 0.3);
        const tBack = firstForward(rec, m.Tend);
        if (tStand !== null) add('s4', 'r2CoinStop', V(tStand), tBack !== null ? Math.max(V(tStand) + 0.8, V(tBack) - 0.42) : uOut, 'stop ' + m.id);
        if (m.tMove !== null) add('s5', 'r2Tongue', V(m.tMove), uOut, 'tongue ' + m.id);
        if (tBack !== null) add('s4', 'r2Restart', V(tBack), V(tBack) + 3.2, 'restart ' + m.id, 1.5);
      }
      const firstEn = this.enemies.filter((e) => e.start !== null).sort((a, b) => a.start - b.start)[0] || null;
      for (const e of this.enemies) {
        if (e.start === null) continue;
        const enter = enterOf(e);
        const pe = this.popEnd(e.id);
        const end = pe !== null && P.dangerend === 'pop' ? pe : e.hit ? e.hit.t + 0.35 : e.jump ? e.jump.land + 0.35 : e.start + e.arrive + 0.35;
        add('s3', 'r2Danger', V(enter), Math.max(V(end), V(enter) + 0.8), 'enemy ' + e.id);
        if (e.jump) {
          add('s4', named.has(e.id) ? 'r2JumpPop' : 'r2Jump', V(e.jump.t), Math.max(V(e.jump.land + 0.45), pe !== null ? V(pe) + 0.3 : 0), 'jump ' + e.id);
          if (this.early.has(e.id)) add('s5', 'r2Early', V(e.jump.t), V(e.jump.t) + 4.8, 'early jump ' + e.id);
        }
        if (e.hit && P.hitfx > 0) add('s5', 'hitPop', V(e.hit.t), V(e.hit.t) + 2.2, 'hit ' + e.id);
        // the enemy pop is ours: named in slot 5, or (an early jump, whose slot 5 holds the early-jump line) in slot 3
        // right after the danger line, so it is never left unnamed (fix1 popname: or by its jump label)
        else if (e.dodgeT !== null && this.dodgePopOn && !named.has(e.id)) {
          if (this.early.has(e.id)) add('s3', 'r2Pop', V(e.dodgeT), V(e.dodgeT) + 2.2, 'pop ' + e.id);
          else add('s5', 'r2Pop', V(e.dodgeT), V(e.dodgeT) + 2.2, 'pop ' + e.id, 1.2);
        }
      }
      if (firstEn) {
        const enter = enterOf(firstEn);
        const ev = firstEn.hit ? firstEn.hit.t : firstEn.jump ? firstEn.jump.t : firstEn.start + firstEn.arrive;
        add('s5', 'levelCode', V(enter), Math.max(V(enter) + 2.05, V(ev) + 0.4), 'first enemy', 2.5);
      }
      for (const [a, b] of drifts.slice(1)) add('s5', 'r2StripesB', V(a), V(b) + 0.6, 'drift ' + a, 1.0);
    }
    settle(items);
    // fix1 (coincode=free): the first coin's level-code line where it shows longest, never pushing a coin line back
    if (real && free && Number.isFinite(firstCoin)) this.placeFree(items, ['s4', 's5'], 'levelCode', V(firstCoin), V(firstCoin) + 3.2, 'first coin');
    // an enemy pop (ours) that slot 5 had no room for is named in slot 3 right after its danger line, never left out
    if (real) {
      const shown = new Set(Object.values(items).flat().map((x) => x.why));
      let again = false;
      for (const e of this.enemies) {
        if (e.start === null || e.hit || e.dodgeT === null || !this.dodgePopOn || shown.has('pop ' + e.id) || named.has(e.id)) continue;
        add('s3', 'r2Pop', V(e.dodgeT), V(e.dodgeT) + 2.2, 'pop ' + e.id);
        again = true;
      }
      if (again) settle(items);
    }
    return items;
  }

  // fix1 (compact=1, compactlabels=1; labels check M1): the split screen's label rows, under the chips of each half.
  //   real wiring (top):   row A (s3) the setting of the moment: the walking program, the moving stripes with the eyes
  //                        line (labels 4 + 3 as one line), the coin's sugar line, the danger cells (label 5);
  //                        row B (s4) what happens: the walk start, the level code (first coin, where it fits), the
  //                        stop with the tongue (label 7's last two sentences + the tongue disclosure), the restart,
  //                        the jump (label 6, or its jumpPop form: popname), the pop line where it fits
  //   scrambled (bottom):  one row (s3): "Same moving stripes ..." from 0.3 s into each drift, then "Coins and enemies
  //                        appear only when the fly comes near, so none appeared." to the end; the run tag carries the
  //                        whole scrambled-wiring line
  // Every line starts at or after its event; a line that would come late is dropped rather than pushed.
  compactItems2(named) {
    const W = this.warp, V = (t) => W.videoAt(t);
    const P = this.P, rec = this.rec;
    const real = this.wiring === 'real', scr = this.wiring === 'scrambled';
    const items = { s3: [], s4: [], s5: [] };
    const t0 = rec.t0, t1 = rec.t1;
    const drifts = ((rec.skyDrift && rec.skyDrift.windows_s) || []).filter(([a, b]) => a < t1 && b > t0);
    const armB = String((rec.skyDrift && rec.skyDrift.arm) || '') === 'B' || drifts.length > 1;
    const enterOf = (e) => (P.enemylabels !== 'trigger' && this.enemyWin[e.id] && Number.isFinite(this.enemyWin[e.id].enter)
      ? Math.max(e.start, this.enemyWin[e.id].enter) : e.start);
    const add = (slot, key, u0, u1, why, drop = null) => {
      if (!(u1 > u0)) return;
      items[slot].push({ key, u0, u1, why, drop });
    };
    const d0 = drifts[0] || null;
    const uEnd = V(t1) + 1;
    if (scr) {
      for (const [a, b] of drifts) add('s3', 'r2ScrSame', V(a + 0.3), V(b) + 2.0, 'drift ' + a, 1.0);
      if (d0) add('s3', 'r2ScrNone', V(d0[1]) + 2.4, uEnd, 'none placed', 1.0);
      settle(items);
      return items;
    }
    if (!real) return items;
    const firstTouch = this.moments.list.length ? Math.min(...this.moments.list.map((m) => m.T)) : Infinity;
    if (d0 && V(d0[0]) - 0.42 >= 1.2) add('s3', 'r2Walking', 0, V(d0[0]) - 0.42, 'start');
    else if (!d0) add('s3', 'r2Walking', 0, 4.5, 'start');
    if (d0) {
      add('s3', armB ? 'c2DriftB' : 'c2DriftA', V(d0[0]), V(d0[1]) + 0.6, 'first drift');
      const after0 = V(d0[1]) + 1.0, after1 = Number.isFinite(firstTouch) ? V(firstTouch) - 0.42 : after0 + 4;
      if (after1 - after0 >= 1.4) add('s3', 'r2Walking', after0, after1, 'after the first drift');
    }
    const tw = firstForward(rec, t0);
    if (tw !== null) add('s4', 'r2WalkStart', V(tw), V(tw) + 4.2, 'walk start', 0.5);
    for (const m of this.moments.list) {
      const uOut = V(m.tOut) + 0.25;
      add('s3', 'r2CoinSugar', V(m.T), uOut, 'coin ' + m.id, 0.5);
      const tStand = firstStand(rec, m.T, m.Tend + 0.3);
      const tBack = firstForward(rec, m.Tend);
      // the stop and the tongue in one line, from the later of the two (both have happened by then)
      const tA = Math.max(tStand ?? -Infinity, m.tMove ?? -Infinity);
      const key = tStand !== null && m.tMove !== null ? 'c2StopTongue' : tStand !== null ? 'r2CoinStop' : 'r2Tongue';
      if (Number.isFinite(tA)) add('s4', key, V(tA), tBack !== null ? Math.max(V(tA) + 0.8, V(tBack) - 0.42) : uOut, 'stop ' + m.id, 0.5);
      if (tBack !== null) add('s4', 'r2Restart', V(tBack), V(tBack) + 3.2, 'restart ' + m.id, 1.0);
    }
    for (const e of this.enemies) {
      if (e.start === null) continue;
      const enter = enterOf(e);
      const pe = this.popEnd(e.id);
      const end = pe !== null && P.dangerend === 'pop' ? pe : e.hit ? e.hit.t + 0.35 : e.jump ? e.jump.land + 0.35 : e.start + e.arrive + 0.35;
      add('s3', 'r2Danger', V(enter), Math.max(V(end), V(enter) + 0.8), 'enemy ' + e.id, 0.5);
      if (e.jump) {
        add('s4', named.has(e.id) ? 'r2JumpPop' : 'r2Jump', V(e.jump.t), Math.max(V(e.jump.land + 0.45), pe !== null ? V(pe) + 0.3 : 0), 'jump ' + e.id, 0.2);
        if (this.early.has(e.id)) add('s3', 'r2Early', V(e.jump.t), V(e.jump.t) + 4.8, 'early jump ' + e.id, 0.5);
      }
      if (e.hit && P.hitfx > 0) add('s4', 'hitPop', V(e.hit.t), V(e.hit.t) + 2.2, 'hit ' + e.id, 0.2);
      else if (e.dodgeT !== null && this.dodgePopOn && !named.has(e.id)) add('s4', 'r2Pop', V(e.dodgeT), V(e.dodgeT) + 2.2, 'pop ' + e.id, 1 / 30);
    }
    for (const [a, b] of drifts.slice(1)) add('s3', 'r2StripesB', V(a), V(b) + 0.6, 'drift ' + a, 1.0);
    settle(items);
    // the first coin's level-code line in row B where it fits (it never pushes the walk start or the coin lines back)
    const firstCoin = Math.min(...Object.values(this.placed), Infinity);
    if (Number.isFinite(firstCoin)) this.placeFree(items, ['s4'], 'levelCode', V(firstCoin), V(firstCoin) + 3.2, 'first coin');
    return items;
  }

  // the most label rows visible at once (run tag + slots), on a 10 ms grid of video time (F6 check)
  maxRows(u0 = 0, u1 = null) {
    const end = u1 ?? Math.max(0, ...Object.values(this.labels).flat().map((x) => x.u1 + 0.4));
    let worst = 0, at = 0;
    for (let u = u0; u <= end; u += 0.01) {
      const L = this.labelsAt(u);
      const n = 1 + Object.values(L).filter((v) => v && v.a > 0.003).length;
      if (n > worst) { worst = n; at = u; }
    }
    return { rows: worst, at: +at.toFixed(2) };
  }

  // label opacities at video time u: {key: alpha} per slot
  labelsAt(u) {
    const out = {};
    for (const [slot, list] of Object.entries(this.labels)) {
      let best = null, ba = 0;
      for (const it of list) {
        // run-3 pass: a line cut by an event (run3.js schedule) fades out in CUT_FADE s; runs 1-2 never cut a line.
        // Fix pass: so does a coin's sugar line that ends with its input (endCut, coinlineend=input)
        const fo = it.cut || it.endCut ? CUT_FADE : 0.35;
        if (u < it.u0 || u > it.u1 + fo) continue;
        const a = Math.min(sm((u - it.u0) / 0.22), 1 - sm((u - it.u1) / fo));
        if (a > ba) { ba = a; best = it; }
      }
      out[slot] = best ? { key: best.key, a: ba } : null;
    }
    return out;
  }

  summary() {
    const r = (x) => (x === null || x === undefined ? null : +x.toFixed(4));
    return { wiring: this.wiring, placed: Object.fromEntries(Object.entries(this.placed).map(([k, v]) => [k, r(v)])),
      hits: this.hits.map((h) => ({ t: r(h.t), enemy: h.enemy, geom: h.geom })),
      enemies: this.enemies.map((e) => ({ id: e.id, start: r(e.start), hit: e.hit ? r(e.hit.t) : null, jump: e.jump ? r(e.jump.t) : null,
        land: e.jump ? r(e.jump.land) : null, dodged: e.dodgeT !== null, dodgeCounted: r(e.dodgeT) })),
      licked: this.lickT.map(r),
      dodgePop: this.dodgePopOn ? r(this.popDodge) : null,
      enemyOnScreen: Object.fromEntries(Object.entries(this.enemyWin).map(([k, v]) => [k, { enter: r(v.enter), exit: r(v.exit) }])),
      maxLabelRows: this.maxRows(),
      labels: Object.fromEntries(Object.entries(this.labels).map(([k, v]) => [k, v.map((x) => [x.key, +x.u0.toFixed(3), +x.u1.toFixed(3)])])),
      // fix1: escape spikes that start no jump, the raster callout windows, the pops named by their jump label
      gfRepeat: (this.gfRepeat || []).map(r), gfrepeat: this.P.gfrepeat,
      rcallout: (this.rcList || []).map((x) => [x.key, +x.u0.toFixed(3), +x.u1.toFixed(3)]),
      popByJump: this.popByJump || [], popname: this.P.popname, coincode: this.P.coincode,
      ...(this.run3 ? { labelset: 'run3', labelsDropped: this.labels3Dropped || [], coincount: this.P.coincount,
        // every line that fades out in CUT_FADE (cut by an event, or, fix pass, ended by its own input: inputEnds too)
        cuts: Object.values(this.labels).flat().filter((x) => x.cut || x.endCut).map((x) => [x.key, +x.u1.toFixed(3)]),
        inputEnds: Object.values(this.labels).flat().filter((x) => x.endCut && !x.cut).map((x) => [x.key, +x.u1.toFixed(3)]),
        coinlineend: this.P.coinlineend, scrhits: this.P.scrhits,
        lateStarts: Object.values(this.labels).flat().filter((x) => x.ev !== undefined && x.u0 > x.ev + 1e-6).map((x) => [x.key, +(x.u0 - x.ev).toFixed(3)]) } : {}) };
  }
}

function sm(x) { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); }

// one slot's labels in order of their start: the same line again soon after merges; a line that would overlap the one
// before it waits until 0.4 s after it (and is dropped when that is more than its drop limit, in video s, late)
function settle(items) {
  for (const k of Object.keys(items)) {
    const list = items[k].sort((a, b) => a.u0 - b.u0);
    for (let i = 1; i < list.length; i++) {
      const p = list[i - 1], c = list[i];
      if (c.key === p.key && c.u0 <= p.u1 + 0.4) { p.u1 = Math.max(p.u1, c.u1); list.splice(i, 1); i--; continue; }
      if (c.u0 < p.u1 + 0.4) {
        const shift = p.u1 + 0.4 - c.u0;
        if (c.drop !== null && c.drop !== undefined && shift > c.drop) { list.splice(i, 1); i--; continue; }
        c.u0 += shift; c.u1 = Math.max(c.u1, c.u0 + 0.8);
      }
    }
  }
  return items;
}
