// DOM overlays: provenance labels, run tag, score, playback-speed chip, the eye-view inset, the spike raster, callouts,
// and the v2 opening cue (a soft ring and a small "the fly" label for the first moments of a clip).
// Run-1 pass (2026-11-02): a real run shows a run tag ("Real wiring" / "Scrambled wiring") with "Recorded run,
// re-rendered.", the persistent "Walking: our program." (+ the scrambled-wiring line), and the report's labels in fixed
// slots while the thing they describe happens (game.js); nothing moves when a label fades (CHECK_tongue T4). The raster
// says which rows our code switches on. The eye-view panel is hidden unless the eye is the brain's input.
// Run-2 pass (2026-11-02, game/RUN2_BUILD_NOTES.txt): the score says "cleared"; level run 2's raster rows (LPLC2 + LC4
// merged, GF, DNg100, Bluebell + Foxglove, MN9; spikes exactly from spike_times), the walking chip (our mapping's
// command) and the stripes chip, the eye view drawn from the recorded eye frames (both eyes, front at the right, as the
// fly faces on screen) under an honest title, the raster callout at an escape spike with no enemy, and a compact HUD
// for the split screen (compact=1).
// Fix1 pass (2026-11-02, game/RUN2_FIX_NOTES.txt): the "fired again" line right of the raster (gfrepeat), the split
// screen's label rows with the chips on the tag's line and the full raster texts (compactlabels), the intro's tag
// apart from the rest of the HUD (introtag).
// Run-3 pass (2026-11-02, game/RUN3_BUILD_NOTES.txt): level run 3's raster rows (danger cells driven only by our eye
// model; the stop-signal candidate cells the recording carries: Bluebell, Foxglove, BRK; arm F's walking neuron recorded,
// not used), the eye view's run-3 title, arm F's fixed walking chip, the touching-part callout (one callout at a time:
// a hit, else the touching part, else the escape / tongue neuron), the score's "used up" coins, the hit line with the
// hit flash and pop named as ours, arm F's coin line with the tongue disclosure.
import { TXT } from './game.js';
import { WALK_TXT, SKY_TXT } from './run2.js';
import { CONTACT_TXT, CONTACT_DOT, WALK_ALWAYS_TXT } from './run3.js';

const ROW_DEFS = [
  { label: 'LPLC2', sub: 'danger cells', driven: true, chs: ['LPLC2_R', 'LPLC2_L'], colour: '#7fd3ff', thin: true },
  { label: 'LC4', sub: 'danger cells', driven: true, chs: ['LC4_R', 'LC4_L'], colour: '#9fe7d9', thin: true },
  { label: 'GF', sub: 'escape neuron', chs: ['GF_R', 'GF_L'], colour: '#ff6b5b' },
  { label: 'MN9', sub: 'tongue neuron', chs: ['MN9_R', 'MN9_L'], colour: '#ffc94a' },
];
const DRIVEN_TAG = 'switched on by our code';
// level run 2: the report's row wording (section 6, with the main session's override for the stop cells)
const ROW_DEFS_R2 = [
  { label: 'LPLC2, LC4', sub: 'danger cells: driven by our code and by our eye model', short: 'danger cells',
    chs: ['LPLC2_R', 'LPLC2_L', 'LC4_R', 'LC4_L'], colour: '#7fd3ff', thin: true },
  { label: 'GF', sub: 'escape neuron', short: 'escape neuron', chs: ['GF_R', 'GF_L'], colour: '#ff6b5b' },
  { label: 'DNg100', sub: 'forward-walking neuron (switches our walking program on)', short: 'forward-walking neuron',
    chs: ['DNg100_R', 'DNg100_L'], colour: '#7fe0a0', thin: true },
  { label: 'Bluebell, Foxglove', sub: "stop-signal candidate cells (our mapping's choice)", short: 'stop-signal candidates',
    chs: ['Bluebell_R', 'Bluebell_L', 'Foxglove_R', 'Foxglove_L'], colour: '#c9a2ff', thin: true },
  { label: 'MN9', sub: 'tongue neuron', short: 'tongue neuron', chs: ['MN9_R', 'MN9_L'], colour: '#ffc94a' },
];
// level run 3 (REPORT.md section 6, VERIFY.md section 9 and the task's row wording; arm F: our walking program is always
// on, so its forward-walking neuron is recorded, not used)
function rowDefsR3(arm) {
  return [
    { label: 'LPLC2, LC4', sub: 'danger cells: driven only by our eye model, through its wiring', short: 'danger cells',
      chs: ['LPLC2_R', 'LPLC2_L', 'LC4_R', 'LC4_L'], colour: '#7fd3ff', thin: true },
    { label: 'GF', sub: 'escape neuron', short: 'escape neuron', chs: ['GF_R', 'GF_L'], colour: '#ff6b5b' },
    { label: 'DNg100', sub: arm === 'F' ? 'forward-walking neuron (recorded, not used in this run)' : 'forward-walking neuron (switches our walking program on)',
      short: 'forward-walking neuron', chs: ['DNg100_R', 'DNg100_L'], colour: '#7fe0a0', thin: true },
    { label: 'Bluebell, Foxglove, BRK', sub: "stop-signal candidate cells (our mapping's choice)", short: 'stop-signal candidates',
      chs: ['Bluebell_R', 'Bluebell_L', 'Foxglove_R', 'Foxglove_L', 'BRK_L1', 'BRK_L2', 'BRK_L3', 'BRK_R1', 'BRK_R2', 'BRK_R3'],
      colour: '#c9a2ff', thin: true },
    { label: 'MN9', sub: 'tongue motor neuron', short: 'tongue motor neuron', chs: ['MN9_R', 'MN9_L'], colour: '#ffc94a' },
  ];
}
const WINDOW_S = 0.5;   // sim seconds shown in the raster
const SLOT_DOT = { danger: '#7fd3ff', dangerScr: '#7fd3ff', noEscape: '#ff6b5b', jump: '#ffffff', jumpPop: '#ffffff',
  coin: '#ff8fb8', coinScr: '#ff8fb8', coinRule: '#ffd36b', tongue: '#ffc94a', tongueSilent: '#ffc94a', levelCode: '#c7d0db',
  scrambled: '#c9a2ff', hitPop: '#ff4d3d', r2Walking: '#7fe0a0', r2Eyes: '#9fe7d9', r2StripesA: '#8ea2ff', r2StripesB: '#8ea2ff',
  r2Danger: '#7fd3ff', r2Jump: '#ffffff', r2CoinSugar: '#ff8fb8', r2CoinStop: '#c9a2ff', r2Tongue: '#ffc94a', r2WalkStart: '#7fe0a0',
  r2Restart: '#7fe0a0', r2Early: '#ff6b5b', r2Pop: '#ffffff', r2Scrambled: '#c9a2ff', r2ScrSame: '#8ea2ff', r2ScrNone: '#c7d0db',
  // fix1
  r2JumpPop: '#ffffff', c2DriftA: '#8ea2ff', c2DriftB: '#8ea2ff', c2StopTongue: '#c9a2ff',
  // run-3 pass
  r3Walking: '#7fe0a0', r3WalkingF: '#7fe0a0', r3Eyes: '#9fe7d9', r3Stripes: '#8ea2ff', r3Danger: '#7fd3ff', r3Rule1: '#ffd36b',
  r3Rule2: '#ffd36b', r3WalkStart: '#7fe0a0', r3Mouth: '#ff8fb8', r3Foot: '#ff8fb8', r3StopS: '#c9a2ff', r3StopF: '#c9a2ff',
  r3Tongue: '#ffc94a', r3Restart: '#7fe0a0', r3CoinF: '#ffc94a', r3Hit: '#ff4d3d', r3Scrambled: '#c9a2ff', r3ScrSame: '#8ea2ff',
  r3ScrNone: '#c7d0db', r3ScrF1: '#ffc94a', r3ScrF2: '#ff6b5b',
  // run-3 fix pass (scrhits=all)
  r3ScrF2all: '#ff6b5b' };
// score panel words, singular / plural (fix pass F5: "coins licked" credited the fly with licking; "1 coins")
// run-2 pass: "cleared" (the report's score-card word; "dodged" credited the fly with dodging)
const SCORE_WORDS = { l: ['coin', 'coins'], d: ['cleared', 'cleared'], h: ['hit', 'hits'] };
// run-3 pass (coincount=usedup): the coin counter counts coins used up by our half-second rule
const SCORE_WORDS3 = { l: ['coin used up', 'coins used up'], d: ['cleared', 'cleared'], h: ['hit', 'hits'] };

export class Hud {
  // ctx: {wiring: real | scrambled | synthetic, game, eyeShow, eyeHonest}
  constructor(rec, opts, ctx = {}) {
    this.rec = rec;
    this.opts = opts;
    this.ctx = ctx;
    this.el = (id) => document.getElementById(id);
    const synth = !!rec.rec.synthetic;
    this.synth = synth;
    this.wiring = ctx.wiring || (synth ? 'synthetic' : 'real');
    this.run2 = !!ctx.run2;
    this.run3 = !!ctx.run3;
    this.arm = ctx.arm || null;
    this.scoreWords = opts.coincount === 'usedup' ? SCORE_WORDS3 : SCORE_WORDS;
    this.compact = opts.compact > 0;
    // fix1 (labels check M1): the split screen's label rows (compactlabels=1), the full raster row texts and the whole
    // scrambled-wiring line in the run tag; compactlabels=0 = the run-2 pass's compact HUD
    this.compactLabels = this.compact && opts.compactlabels > 0 && (this.run2 || this.run3);
    const tag = this.el('tag-synth');
    // a synthetic recording always carries its chip (label=0 only hides the provenance labels of a real run)
    if (synth) { tag.textContent = rec.rec.label || 'Synthetic test animation - not the fly brain'; tag.hidden = false; }
    // v2 layout: the eye-view panel sits bottom right (never over the block row), the speed chip bottom centre, or top
    // right under the score panel (speedpos)
    const overlay = this.el('overlay');
    if (opts.insetpos === 'br') overlay.classList.add('inset-br');
    if (this.compact) overlay.classList.add('compact');
    if (this.compactLabels) overlay.classList.add('compact-labels');
    if (this.run2) overlay.classList.add('run2');
    if (this.run3) overlay.classList.add('run3');
    this.cue = { ring: this.el('cue-ring'), echo: this.el('cue-echo'), label: this.el('cue-label') };
    // real run: run tag, persistent lines, event slots
    this.labelsOn = !synth && opts.label && (this.wiring === 'real' || this.wiring === 'scrambled');
    this.slots = {};
    if (this.labelsOn) {
      const box = this.el('labels');
      box.hidden = false;
      // fix pass F6: the run tag, "Recorded run, re-rendered." and "Walking: our program." share one row, and the
      // scrambled-wiring line is a timed label in the first slot, so the stack never passes labmax rows
      const chip = this.el('lab-chip');
      const scr = this.wiring === 'scrambled';
      if (this.compact) {
        // split screen: "Real wiring" / "Scrambled wiring: every connection rewired at random"; fix1 (compactlabels=1):
        // the whole section-6 line, "... (the same number in and out per neuron)."
        const scrTail = this.compactLabels ? (this.run3 ? TXT.r3Scrambled : TXT.r2Scrambled).replace(/^Scrambled wiring:\s*/, '') : 'every connection rewired at random';
        chip.innerHTML = `<span class="run-dot ${this.wiring}"></span><b>${scr ? 'Scrambled wiring:' : 'Real wiring'}</b>` +
          (scr ? `<span>&nbsp;${esc(scrTail)}</span>` : '') +
          `<span class="sep">|</span><span>${esc(TXT.run)}</span>`;
      } else if (this.run2 || this.run3) {
        // level runs 2 and 3: the run tag and "Recorded run, re-rendered." (run 1's "Walking: our program." is false here)
        chip.innerHTML = `<span class="run-dot ${this.wiring}"></span><b>${scr ? 'Scrambled wiring' : 'Real wiring'}</b>` +
          `<span class="sep">|</span><span>${esc(TXT.r2Run)}</span>`;
      } else {
        chip.innerHTML = `<span class="run-dot ${this.wiring}"></span><b>${scr ? 'Scrambled wiring' : 'Real wiring'}</b>` +
          `<span class="sep">|</span><span>${esc(TXT.run)}</span><span class="sep">|</span><span>${esc(TXT.walking)}</span>`;
      }
      chip.hidden = false;
      this.el('lab-base').hidden = true;
      for (const s of ['s3', 's4', 's5']) this.slots[s] = { el: this.el('lab-' + s), key: null, a: -1 };
      // fixed slot tops (below the run tag): nothing reflows when a label comes or goes
      const rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
      let top = chip.getBoundingClientRect().bottom + 0.55 * rem;
      // (fix1, compactlabels=1: placeCompact() moves s3 / s4 right under the tag; s5 is not used there)
      for (const s of ['s3', 's4', 's5']) {
        const el = this.slots[s].el;
        el.style.top = `${top.toFixed(1)}px`;
        top += 2.35 * rem;
      }
    }
    // score panel (real runs by default)
    this.scoreOn = ctx.game && (opts.score === '1' || opts.score === 'on' || (opts.score === 'auto' && !synth));
    if (this.scoreOn) {
      this.el('score').hidden = false;
      this.scoreEls = { l: this.el('sc-licked'), d: this.el('sc-dodged'), h: this.el('sc-hits') };
      // run-3 pass: the coin counter's word before the first update (index.html says "coins")
      if (this.scoreWords === SCORE_WORDS3) this.scoreEls.l.querySelector('.sc-k').textContent = SCORE_WORDS3.l[1];
      this.lastScore = { l: -1, d: -1, h: -1, pl: -1, pd: -1, ph: -1 };
    }
    const sp = this.el('speed');
    sp.hidden = !(opts.timechip > 0);
    if (!(opts.timechip > 0)) overlay.classList.add('notime');
    const spPos = opts.speedpos === 'auto' ? (this.scoreOn ? 'tr' : 'default') : opts.speedpos;
    if (spPos === 'tr') { sp.classList.add('speed-tr'); overlay.classList.add('speed-tr-on'); }
    if (spPos === 'bc') overlay.classList.add('speed-bc');
    // eye-view panel: shown only when asked or when the eye is the brain's input; titled honestly
    this.insetEl = this.el('inset');
    this.insetEl.hidden = !ctx.eyeShow;
    if (ctx.eyeShow) {
      const title = this.el('inset-title');
      if (ctx.eyeHonest && ctx.eyeInput) {
        // the eyes are the brain's input (level run 2; REPORT.md main-session note; never "what the fly sees", never
        // run 1's "not used by its brain"), whatever the label set; run 3: "Eye view: our optics model" over "the input of
        // its motion cells" (REPORT.md section 5)
        const t1 = this.run3 ? TXT.r3EyeTitle : TXT.r2EyeTitle, t2 = this.run3 ? TXT.r3EyeSub : TXT.r2EyeSub;
        title.innerHTML = `<span class="inset-t1">${esc(t1)}</span><span class="inset-t2">${esc(t2)}</span>`;
        this.insetEl.classList.add('inset-eye-on', 'inset-r2');
        this.eyeCanvas = this.el('inset-canvas');
        this.eyeLayout = 'r2';
      } else if (ctx.eyeHonest) {
        title.textContent = TXT.eyeTitle;
        this.insetEl.classList.add('inset-eye-on');
        this.eyeCanvas = this.el('inset-canvas');
      } else title.innerHTML = 'Eye view<span class="inset-tag">placeholder</span>';
    }
    // walking chip (our mapping's command) and stripes chip
    this.walkChip = ctx.walkChip || null;
    this.walkAlways = !!ctx.walkAlways;            // run-3 pass, arm F: "Walking program: ours, always on" (fixed)
    this.walkEl = this.el('walkchip');
    this.skyEl = this.el('skychip');
    if (this.walkEl) this.walkEl.hidden = !(this.walkChip || this.walkAlways);
    if (this.skyEl) this.skyEl.hidden = true;
    this.skyChipOn = !!ctx.skyChip;
    this.rcallout = this.el('rcallout');
    if (this.rcallout) this.rcallout.innerHTML = rcHtml(this.run3 ? 'r3NoEnemy' : 'r2NoEnemy');
    // fix1 (gfrepeat=line): the "fired again" line has its own element, right of the raster panel at its GF row; right
    // after a jump the fly still sits at the far left, where a line above the raster would cover it
    this.rcallout2 = this.el('rcallout2');
    if (this.rcallout2) this.rcallout2.innerHTML = rcHtml('r2GfAgain');
    this.lastChip = { walk: null, sky: -1, nme: -1, again: -1 };
    this.el('hud').hidden = !opts.hud;
    this.el('hud-src').textContent = synth ? 'synthetic placeholder, not the brain'
      : this.wiring === 'scrambled' ? 'scrambled wiring, same neuron model' : 'MaleCNS v1.0 wiring, Shiu et al. 2024 model';
    this.canvas = this.el('hud-raster');
    // raster rows: only the channel families the recording has (run 1 adds LC4)
    const has = (r) => r.chs.some((c) => (rec.channels || []).includes(c) || (rec.spikes[c] || []).length);
    if (ctx.rasterSet === 'run2' || ctx.rasterSet === 'run3') {
      this.rows = ctx.rasterSet === 'run3' ? rowDefsR3(this.arm) : ROW_DEFS_R2;
      this.el('hud').classList.add(this.compact ? 'hud-compact' : 'hud-r2');
      if (this.compactLabels) this.el('hud').classList.add('hud-compact-full');   // fix1: the full row texts, one line each
      this.rowsR2 = true;
    } else {
      this.rows = ROW_DEFS.filter((r) => r.label === 'GF' || r.label === 'MN9' || has(r));
      if (this.rows.length > 3) this.el('hud').classList.add('hud-4');
    }
    this.callout = this.el('callout');
    this.speedEl = sp;
    // coin moment labels of a synthetic recording (the tongue pass's two pills; fixed rows since the run-1 pass)
    this.moment = this.el('moment');
    this.mTouch = this.el('mlab-touch');
    this.mTongue = this.el('mlab-tongue');
    const tail = synth ? '<small>(synthetic)</small>' : '';
    this.mTouch.innerHTML = '<span class="dot dot-sugar"></span>Touching a coin switches on its sugar-sensing cells' +
      '<span class="rule">(our game rule)</span>';
    this.mTongue.innerHTML = '<span class="dot dot-mn9"></span><b>Tongue movement, aim and coin effect:</b>&nbsp;our animation' +
      '<span class="sep">|</span><b>when it moves:</b>&nbsp;set by its tongue neuron (MN9)' + tail;
    this.momentTop = null;
    this.last = { inset: null, touch: null, tongue: null };
    if (this.compactLabels && this.labelsOn) this.placeCompact();
  }

  // fix1 (compactlabels=1): one half of the split screen. The walking and stripes chips move onto the run tag's line
  // (right of it, each sized for its widest text, so nothing moves when they change), and the two label rows sit right
  // under the tag: in the top half (88001) the fly's highest leap stays below y 121 px and the enemy right of x 886 px,
  // so rows here, at most 70 rem wide, never cover either (RUN2_FIX_NOTES.txt)
  placeCompact() {
    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
    const tr = this.el('lab-chip').getBoundingClientRect();
    let x = tr.right + 0.5 * rem;
    const fit = (el, html) => {
      if (!el) return 0;
      const hid = el.hidden;
      el.hidden = false;
      el.innerHTML = html;
      const r = el.getBoundingClientRect();
      el.style.left = `${x.toFixed(1)}px`;
      el.style.right = 'auto';
      el.style.top = `${(tr.top + (tr.height - r.height) / 2).toFixed(1)}px`;
      el.hidden = hid;
      return r.width;
    };
    const ww = fit(this.walkEl, `<span class="dot walk-on"></span>${esc(WALK_TXT[1])}`);
    if (this.walkEl) this.walkEl.innerHTML = '';                     // updateChips writes the state's text
    x += ww + 0.5 * rem;
    fit(this.skyEl, `<span class="dot sky-dot"></span>${esc(SKY_TXT)}`);
    const a = this.slots.s3.el, b = this.slots.s4.el;
    a.innerHTML = '<span class="dot"></span>row';
    const h = a.getBoundingClientRect().height || 1.9 * rem;
    a.innerHTML = '';
    const top = tr.bottom + 0.4 * rem;
    a.style.top = `${top.toFixed(1)}px`;
    b.style.top = `${(top + h + 0.3 * rem).toFixed(1)}px`;
    this.compactRows = { tagBottom: +tr.bottom.toFixed(1), rowA: +top.toFixed(1), rowB: +(top + h + 0.3 * rem).toFixed(1), rowH: +h.toFixed(1) };
  }

  resize(scale) {
    const c = this.canvas;
    const r = c.getBoundingClientRect();
    c.width = Math.max(1, Math.round(r.width));
    c.height = Math.max(1, Math.round(r.height));
    this.scale = scale;
    this.labW = null;
    // the raster callout sits just above the raster panel
    if (this.rcallout && !this.el('hud').hidden) {
      const rem = parseFloat(document.documentElement.style.fontSize) || 16;
      const top = this.el('hud').getBoundingClientRect().top;
      const H = this.el('overlay').getBoundingClientRect().height || window.innerHeight;
      this.rcallout.style.bottom = (H - top + 0.45 * rem).toFixed(1) + 'px';
    }
    // fix1: the "fired again" line right of the raster panel, centred on its GF row
    if (this.rcallout2 && !this.el('hud').hidden) {
      const rem = parseFloat(document.documentElement.style.fontSize) || 16;
      const pr = this.el('hud').getBoundingClientRect(), cr = c.getBoundingClientRect();
      const gi = Math.max(0, (this.rows || []).findIndex((row) => row.label === 'GF'));
      const n = Math.max(1, (this.rows || []).length);
      this.rcallout2.style.left = (pr.right + 0.6 * rem).toFixed(1) + 'px';
      this.rcallout2.style.top = (cr.top + ((gi + 0.5) / n) * cr.height).toFixed(1) + 'px';
    }
    if (this.eyeCanvas) {
      const e = this.eyeCanvas.getBoundingClientRect();
      this.eyeCanvas.width = Math.max(1, Math.round(e.width));
      this.eyeCanvas.height = Math.max(1, Math.round(e.height));
    }
  }

  // speed = playback speed now (sim s per video s; the coin close-up slows it further). mom (coin moment, or null):
  // {hl: MN9 row highlight 0..1, inset: eye-view panel opacity, touch / tongue: label opacities, quiet: hide the MN9
  // callout (the labels say it)}. x (run-1 pass): {labels: slot -> {key, a}, score, hit: {geom, a} | null}
  update(t, speed, flyScreen, viewH, cue = null, mom = null, x = {}) {
    let slow = speed > 0 ? 1 / speed : 0;
    if ((mom || x.ramp) && slow >= 1.95) slow = Math.round(slow);  // while a slow motion ramps (coin moment, intro): whole numbers
    const sTxt = !(speed > 0) ? 'paused' : Math.abs(slow - 1) < 1e-6 ? 'real time' : slow > 1 ? `${fmt(slow)}× slow motion` : `${fmt(1 / slow)}× speed`;
    this.speedEl.innerHTML = `<span>${sTxt}</span><span class="sep">|</span><span>t = ${t.toFixed(3)} s</span>`;
    if (this.opts.hud) this.drawRaster(t, mom ? mom.hl : 0);
    // first: the callout keeps clear of them (fix1: the split screen's rows with compactlabels=1)
    if (this.labelsOn) this.updateSlots(this.compact && !this.compactLabels ? {} : (x.labels || {}));
    else this.updateMoment(mom);
    // fix1: x.rc = the raster callout {key, a} (no-enemy or "fired again"); x.nme (the run-2 pass) = the no-enemy one only
    this.updateChips(x.walk, x.sky, x.rc !== undefined ? x.rc : (x.nme > 0 ? { key: 'r2NoEnemy', a: x.nme } : null));
    if (this.opts.callouts) this.updateCallout(t, flyScreen, viewH, mom && mom.quiet, x.hit || null, x.contact || null, x.headTop);
    if (cue) this.updateCue(cue);
    if (this.scoreOn && x.score) this.updateScore(x.score);
    if (this.eyeCanvas && x.eye !== undefined) this.drawEye(x.eye);
    const ins = mom ? mom.inset : 1;
    if (ins !== this.last.inset) { this.insetEl.style.opacity = ins >= 1 ? '' : ins.toFixed(3); this.last.inset = ins; }
  }

  // real-run label slots: text swaps only while a slot is invisible; visibility (not display) keeps the layout
  updateSlots(L) {
    const rem = parseFloat(document.documentElement.style.fontSize) || 16;
    let bottom = this.baseBottom ?? (this.baseBottom = this.el('lab-chip').getBoundingClientRect().bottom);
    for (const [s, slot] of Object.entries(this.slots)) {
      const v = L[s];
      if (v && v.a > 0.003) bottom = Math.max(bottom, parseFloat(slot.el.style.top) + 2.1 * rem);
    }
    this.labelsBottom = bottom;
    for (const [s, slot] of Object.entries(this.slots)) {
      const v = L[s];
      const a = v ? v.a : 0;
      if (v && v.key !== slot.key && a > 0.003) {
        slot.el.innerHTML = slotHtml(v.key, this.ctx.game && this.ctx.game.dyn);
        slot.key = v.key;
      }
      if (Math.abs(a - slot.a) < 1e-4) continue;
      slot.a = a;
      if (!(a > 0.003)) { slot.el.style.visibility = 'hidden'; continue; }
      slot.el.style.visibility = 'visible';
      slot.el.style.opacity = a.toFixed(3);
      slot.el.style.transform = `translateY(${((1 - a) * 0.3).toFixed(3)}rem)`;
    }
  }

  // walking chip {mode}, stripes chip (true while the stripes move), raster callout {key, a} (an escape spike with no
  // enemy; fix1: or one that starts no jump) or null
  updateChips(walk, sky, rc) {
    if (this.walkEl && this.walkAlways) {
      if (this.lastChip.walk !== 'always') {
        this.walkEl.innerHTML = `<span class="dot walk-on"></span>${esc(WALK_ALWAYS_TXT)}`;
        this.lastChip.walk = 'always';
      }
    } else if (this.walkEl && this.walkChip && walk) {
      const k = String(walk.mode);
      if (k !== this.lastChip.walk) {
        this.walkEl.innerHTML = `<span class="dot walk-${k === '1' ? 'on' : k === '-1' ? 'back' : 'stand'}"></span>${esc(WALK_TXT[k] || '')}`;
        this.lastChip.walk = k;
      }
    }
    if (this.skyEl) {
      const a = this.skyChipOn ? (sky || 0) : 0;
      if (Math.abs(a - this.lastChip.sky) > 1e-4) {
        this.lastChip.sky = a;
        if (!(a > 0.003)) this.skyEl.hidden = true;
        else {
          if (!this.skyEl.innerHTML) this.skyEl.innerHTML = `<span class="dot sky-dot"></span>${esc(SKY_TXT)}`;
          this.skyEl.hidden = false;
          this.skyEl.style.opacity = a >= 1 ? '' : a.toFixed(3);
        }
      }
    }
    // the no-enemy line above the raster (the run-2 pass); fix1: the "fired again" line in its own element
    const show = (el, k, a) => {
      if (!el || Math.abs(a - this.lastChip[k]) <= 1e-4) return;
      this.lastChip[k] = a;
      el.hidden = !(a > 0.003);
      if (a > 0.003) el.style.opacity = a >= 1 ? '' : a.toFixed(3);
    };
    const on = this.opts.hud && rc ? (rc.a || 0) : 0;
    show(this.rcallout, 'nme', rc && rc.key === 'r2NoEnemy' ? on : 0);
    show(this.rcallout2, 'again', rc && rc.key === 'r2GfAgain' ? on : 0);
  }

  updateScore(sc) {
    const L = this.lastScore, E = this.scoreEls;
    const set = (k, el, n, p) => {
      if (n !== L[k]) {
        el.querySelector('.sc-n').textContent = String(n);
        el.querySelector('.sc-k').textContent = this.scoreWords[k][n === 1 ? 0 : 1];
        L[k] = n;
      }
      const pk = 'p' + k;
      const pr = Math.round(p * 1000) / 1000;
      if (pr !== L[pk]) {
        L[pk] = pr;
        el.style.setProperty('--pop', pr.toFixed(3));
      }
    };
    set('l', E.l, sc.licked, sc.popL);
    set('d', E.d, sc.dodged, sc.popD);
    set('h', E.h, sc.hits, sc.popH);
  }

  // eye view (inset=1 on a recording with eye columns): each column a dot at its azimuth / elevation, left eye left,
  // right eye right, brightness from the recorded frame (our optics; not the brain's input in run 1)
  drawEye(frame) {
    if (this.eyeLayout === 'r2') return this.drawEye2(frame);
    const c = this.eyeCanvas, g = c.getContext('2d'), eye = this.ctx.eyeData;
    const W = c.width, H = c.height;
    g.clearRect(0, 0, W, H);
    if (!eye || !frame) return;
    const n = eye.side.length, r = Math.max(1, H / 46);
    for (let i = 0; i < n; i++) {
      const left = eye.side[i] === 0;
      const az = eye.az[i], el = eye.el[i];
      const cx = left ? W * 0.25 + (az + 90) * (W * 0.22 / 100) : W * 0.75 + (az - 90) * (W * 0.22 / 100);
      const cy = H * 0.5 - el * (H * 0.45 / 90);
      const b = frame[i] / 255;
      const v = Math.round(40 + 200 * b);
      g.fillStyle = `rgb(${v},${v},${Math.min(255, v + 18)})`;
      g.fillRect(cx - r, cy - r, 2 * r, 2 * r);
    }
  }

  // level run 2's eye view: the recorded frame of every eye column (our optics, the input of our motion detector), a
  // small tile per column at its azimuth / elevation. Two maps, left eye and right eye, each with the front at its right
  // edge (as the fly faces on screen), so the stripes move right to left here as they do in the sky; elevation -70 to
  // 80 deg, bottom to top. Dark = 0, light = 1 (the band's stripes, the textured ground, an enemy's dark sphere).
  drawEye2(frame) {
    const c = this.eyeCanvas, g = c.getContext('2d'), eye = this.ctx.eyeData;
    const W = c.width, H = c.height;
    g.clearRect(0, 0, W, H);
    if (!eye || !frame) return;
    if (!this.eyeGeo) {
      const gap = Math.round(0.035 * W), capH = Math.round(0.15 * H);
      const mw = (W - gap) / 2, mh = H - capH;
      const AZ = 152, EL0 = -70, EL1 = 80;
      const kx = mw / (AZ + 4), ky = mh / (EL1 - EL0);
      const n = eye.side.length, xs = new Float32Array(n), ys = new Float32Array(n), ok = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        const left = eye.side[i] === 0, az = eye.az[i], el = eye.el[i];
        if (el < EL0 - 2 || el > EL1 + 2) continue;
        // front (az 0) at the map's right edge: left eye az -152..+4, right eye az +152..-4
        const u = left ? (az + AZ) * kx : (AZ - az) * kx;
        xs[i] = (left ? 0 : mw + gap) + u;
        ys[i] = (EL1 - el) * ky;
        ok[i] = 1;
      }
      const tw = Math.max(2, 4.9 * kx + 0.8), th = Math.max(2, 4.9 * ky + 0.8);
      this.eyeGeo = { gap, capH, mw, mh, xs, ys, ok, tw, th, n };
    }
    const G = this.eyeGeo;
    g.fillStyle = 'rgba(8,12,22,0.85)';
    g.fillRect(0, 0, G.mw, G.mh);
    g.fillRect(G.mw + G.gap, 0, G.mw, G.mh);
    for (let i = 0; i < G.n; i++) {
      if (!G.ok[i]) continue;
      const b = frame[i] / 255;
      const r = Math.round(14 + 238 * b), gg = Math.round(18 + 230 * b), bb = Math.round(34 + 204 * b);
      g.fillStyle = `rgb(${r},${gg},${bb})`;
      g.fillRect(G.xs[i] - G.tw / 2, G.ys[i] - G.th / 2, G.tw, G.th);
    }
    const fs = Math.max(8, Math.round(0.105 * H));
    g.font = `600 ${fs}px Inter, "Liberation Sans", "DejaVu Sans", sans-serif`;
    g.textBaseline = 'alphabetic';
    g.fillStyle = 'rgba(244,247,251,0.78)';
    const yb = H - Math.round(0.03 * H);
    g.textAlign = 'left';
    g.fillText('left eye', 2, yb);
    g.fillText('right eye', G.mw + G.gap + 2, yb);
    g.textAlign = 'right';
    g.fillStyle = 'rgba(255,214,140,0.85)';
    g.fillText('front \u2192', G.mw - 2, yb);
    g.fillText('front \u2192', W - 2, yb);
    g.textAlign = 'left';
  }

  updateMoment(mom) {
    const a = mom ? mom.touch : 0, b = mom ? mom.tongue : 0;
    if (a > 0.003 || b > 0.003) {
      if (this.momentTop === null) {
        // below the synthetic chip, or below the provenance box of a real run
        const chip = this.el('tag-synth');
        const ref = !chip.hidden ? chip : null;
        const rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
        this.momentTop = ref ? ref.getBoundingClientRect().bottom + 0.75 * rem : 1.5 * rem;
        this.moment.style.top = `${this.momentTop.toFixed(1)}px`;
      }
      this.moment.hidden = false;
    } else this.moment.hidden = true;
    if (a !== this.last.touch) { setLabel(this.mTouch, a); this.last.touch = a; }
    if (b !== this.last.tongue) { setLabel(this.mTongue, b); this.last.tongue = b; }
  }

  // intro (establishing shot): a = 0..1 opacity of the HUD (labels, score, speed chip, raster, callouts); the marker
  // {x, y, r (px), a, label} is a thin ring on the fly with a small "the fly" label (the cue's elements).
  // fix1 (introtag=1, labels check M2): tag = the opacity of the run tag and the walking chip (1 from frame 0); a then
  // applies to the rest (score, time chip, raster, eye view, callouts); the label slots are faded by the caller
  setIntro(a, mk, tag = null) {
    const v = clamp01(a);
    const vt = tag === null ? null : clamp01(tag);
    if (v !== this.introA || vt !== this.introTagA) {
      this.introA = v;
      this.introTagA = vt;
      const set = (id, x) => { const el = this.el(id); if (el) el.style.opacity = x >= 1 ? '' : x.toFixed(3); };
      for (const id of ['score', 'speed', 'hud', 'callout', 'inset', 'rcallout', 'rcallout2']) set(id, v);
      for (const id of ['labels', 'walkchip']) set(id, vt === null ? v : vt);
      this.speedEl.style.visibility = v > 0.003 ? '' : 'hidden';
    }
    const { ring, echo, label } = this.cue;
    if (!mk || !(mk.a > 0.003)) { if (this.introMk) { ring.hidden = echo.hidden = label.hidden = true; this.introMk = false; } return; }
    this.introMk = true;
    place(ring, mk.x, mk.y, mk.r, mk.a);
    if (mk.echo > 0.003) place(echo, mk.x, mk.y, mk.r * mk.echoR, mk.echo); else echo.hidden = true;
    label.hidden = !mk.label;
    label.style.opacity = mk.a.toFixed(3);
    label.style.left = `${(mk.x + mk.r * 0.74 + 0.006 * window.innerHeight).toFixed(1)}px`;
    label.style.top = `${(mk.y - mk.r * 0.70).toFixed(1)}px`;
  }

  // cue: {x, y, r (px), u (video s since the clip start), len (s)}. A thin ring settles onto the fly while a fainter
  // echo widens and fades; both are gone after len seconds. Pure function of u (no CSS animation).
  updateCue(c) {
    const { ring, echo, label } = this.cue;
    const u = c.u;
    const a = Math.min(smooth01(u / 0.25), 1 - smooth01((u - (c.len - 0.55)) / 0.55));
    if (!(a > 0.003) || u < 0 || u > c.len) { ring.hidden = echo.hidden = label.hidden = true; return; }
    const settle = 1 - Math.pow(1 - Math.min(1, u / 0.7), 3);
    const R = c.r * (1.22 - 0.22 * settle);
    place(ring, c.x, c.y, R, a);
    const ue = (u - 0.12) / 0.8;
    const ae = ue > 0 && ue < 1 ? 0.55 * a * (1 - smooth01(ue)) : 0;
    if (ae > 0.003) place(echo, c.x, c.y, c.r * (1.0 + 0.35 * smooth01(ue)), ae); else echo.hidden = true;
    label.hidden = false;
    label.style.opacity = a.toFixed(3);
    label.style.left = `${(c.x + R * 0.74 + 0.006 * window.innerHeight).toFixed(1)}px`;
    label.style.top = `${(c.y - R * 0.70).toFixed(1)}px`;
  }

  // hl (0..1): the coin moment highlights the MN9 row (amber band and outline) and dims the other rows
  drawRaster(t, hl = 0) {
    if (this.rowsR2) return this.drawRaster2(t, hl);
    const c = this.canvas, g = c.getContext('2d');
    const W = c.width, H = c.height, s = H / (38 * this.rows.length);
    g.clearRect(0, 0, W, H);
    const labelW = 170 * s, x0 = labelW, x1 = W - 6 * s;
    const rowH = H / this.rows.length;
    const font = (w, px) => `${w} ${Math.round(px * s)}px Inter, "Liberation Sans", "DejaVu Sans", sans-serif`;
    g.textBaseline = 'middle';
    this.rows.forEach((row, r) => {
      const yc = rowH * (r + 0.5);
      const isMN9 = row.label === 'MN9';
      const dim = hl > 0 && !isMN9 ? 1 - 0.55 * hl : 1;
      if (hl > 0 && isMN9) {
        g.fillStyle = `rgba(255,201,74,${(0.16 * hl).toFixed(3)})`;
        roundRect(g, 2 * s, yc - rowH * 0.47, W - 4 * s, rowH * 0.94, 7 * s);
        g.fill();
        g.strokeStyle = `rgba(255,214,120,${(0.75 * hl).toFixed(3)})`;
        g.lineWidth = 1.6 * s;
        g.stroke();
      }
      g.globalAlpha = dim;
      g.fillStyle = 'rgba(255,255,255,0.06)';
      g.fillRect(x0, yc - rowH * 0.36, x1 - x0, rowH * 0.72);
      // line 1: the name (row colour) and what the cells are; line 2: who switches them on (driven rows) or the sub
      g.font = font(700, 14);
      g.fillStyle = row.colour;
      g.fillText(row.label, 8 * s, yc - 7.5 * s);
      if (row.driven) {
        const wName = g.measureText(row.label).width;
        g.font = font(500, 12);
        g.fillStyle = 'rgba(244,247,251,0.82)';
        g.fillText(row.sub, 8 * s + wName + 5 * s, yc - 7.5 * s);
        g.font = font(600, 11);
        g.fillStyle = 'rgba(255,210,122,0.92)';
        g.fillText(DRIVEN_TAG, 8 * s, yc + 8.5 * s);
      } else {
        g.font = font(500, 11.5);
        g.fillStyle = 'rgba(244,247,251,0.62)';
        g.fillText(row.sub, 8 * s, yc + 8.5 * s);
      }
      g.globalAlpha = 1;
      for (const ch of row.chs) {
        for (const ts of this.rec.spikesIn(ch, t - WINDOW_S, t)) {
          const x = x0 + (x1 - x0) * (1 - (t - ts) / WINDOW_S);
          const age = (t - ts) / WINDOW_S;
          g.globalAlpha = (0.35 + 0.65 * (1 - age)) * dim;
          g.fillStyle = row.colour;
          const hh = rowH * (row.thin ? 0.5 : 0.62);
          const ww = (row.thin ? 1.6 : 3.2) * s;
          const jitter = row.thin ? ((hashf(ts) - 0.5) * rowH * 0.18) : 0;
          g.fillRect(x - ww / 2, yc - hh / 2 + jitter, ww, hh);
        }
      }
      g.globalAlpha = 1;
    });
    g.strokeStyle = 'rgba(255,255,255,0.55)';
    g.lineWidth = 1.5 * s;
    g.beginPath(); g.moveTo(x1, 2 * s); g.lineTo(x1, H - 2 * s); g.stroke();
  }

  // level run 2 (raster=run2): five rows, each spike exactly at its recorded time (spike_times) in the last WINDOW_S of
  // sim time; a row's label is its name (row colour) over what the cells are (two lines); compact: one line each
  drawRaster2(t, hl = 0) {
    const c = this.canvas, g = c.getContext('2d');
    const W = c.width, H = c.height, n = this.rows.length;
    const rem = parseFloat(document.documentElement.style.fontSize) || 16;
    const s = rem / 16;
    g.clearRect(0, 0, W, H);
    const compact = this.compact;
    const rowH = H / n;
    const font = (w, px) => `${w} ${Math.round(px * s * 10) / 10}px Inter, "Liberation Sans", "DejaVu Sans", sans-serif`;
    // label column: the widest label at these fonts, so nothing overflows
    if (!this.labW) {
      let w = 0;
      for (const row of this.rows) {
        g.font = font(700, compact ? 12.5 : 13);
        const wn = g.measureText(row.label).width;
        g.font = font(500, compact ? 11.5 : 10.6);
        const ws = g.measureText(compact && !this.compactLabels ? row.short : row.sub).width;
        w = Math.max(w, compact ? wn + 6 * s + ws : Math.max(wn, ws));
      }
      this.labW = w + 14 * s;
    }
    const x0 = this.labW, x1 = W - 4 * s;
    g.textBaseline = 'middle';
    this.rows.forEach((row, r) => {
      const yc = rowH * (r + 0.5);
      const isMN9 = row.label === 'MN9';
      const dim = hl > 0 && !isMN9 ? 1 - 0.55 * hl : 1;
      if (hl > 0 && isMN9) {
        g.fillStyle = `rgba(255,201,74,${(0.16 * hl).toFixed(3)})`;
        roundRect(g, 1 * s, yc - rowH * 0.48, W - 2 * s, rowH * 0.96, 6 * s);
        g.fill();
        g.strokeStyle = `rgba(255,214,120,${(0.75 * hl).toFixed(3)})`;
        g.lineWidth = 1.5 * s;
        g.stroke();
      }
      g.globalAlpha = dim;
      g.fillStyle = 'rgba(255,255,255,0.06)';
      g.fillRect(x0, yc - rowH * 0.38, x1 - x0, rowH * 0.76);
      if (compact) {
        g.font = font(700, 12.5);
        g.fillStyle = row.colour;
        g.fillText(row.label, 6 * s, yc);
        const wn = g.measureText(row.label).width;
        g.font = font(500, 11.5);
        g.fillStyle = 'rgba(244,247,251,0.78)';
        g.fillText(this.compactLabels ? row.sub : row.short, 6 * s + wn + 6 * s, yc);
      } else {
        g.font = font(700, 13);
        g.fillStyle = row.colour;
        g.fillText(row.label, 6 * s, yc - 0.2 * rowH);
        g.font = font(500, 10.6);
        g.fillStyle = 'rgba(244,247,251,0.74)';
        g.fillText(row.sub, 6 * s, yc + 0.24 * rowH);
      }
      g.globalAlpha = 1;
      const hh = rowH * (row.thin ? 0.56 : 0.66), ww = (row.thin ? 1.5 : 3.0) * s;
      for (const ch of row.chs) {
        for (const ts of this.rec.spikesIn(ch, t - WINDOW_S, t)) {
          const x = x0 + (x1 - x0) * (1 - (t - ts) / WINDOW_S);
          const age = (t - ts) / WINDOW_S;
          g.globalAlpha = (0.35 + 0.65 * (1 - age)) * dim;
          g.fillStyle = row.colour;
          const jitter = row.thin ? ((hashf(ts) - 0.5) * rowH * 0.16) : 0;
          g.fillRect(x - ww / 2, yc - hh / 2 + jitter, ww, hh);
        }
      }
      g.globalAlpha = 1;
    });
    g.strokeStyle = 'rgba(255,255,255,0.55)';
    g.lineWidth = 1.4 * s;
    g.beginPath(); g.moveTo(x1, 2 * s); g.lineTo(x1, H - 2 * s); g.stroke();
  }

  // quiet: during a coin moment the moment labels say what the tongue neuron does, so its callout stays off.
  // (Wording: test T's "never say" list rules out claiming the fly tastes the coin, so no "tasting".)
  // hit (run-1 pass): {geom, a} for a recorded hit just now (a red callout over the fly; ours)
  // contact (run-3 pass): {part, a} = the touching part's callout (run3.js ContactCallouts), shown unless a hit callout
  // is on, before the escape / tongue neuron ones (one callout at a time); headTop (screen px): the head's top, so in a
  // close-up the callout sits above the head, not over it
  updateCallout(t, p, viewH, quiet = false, hit = null, contact = null, headTop = undefined) {
    const el = this.callout;
    const game = this.ctx.game;
    const gfs = this.rec.spikesIn('GF_R', t - 0.14, t).concat(this.rec.spikesIn('GF_L', t - 0.14, t));
    // no pill for a no-enemy spike, nor (fix1, gfrepeat=line) for a spike that starts no jump: their line is above the raster
    const quietGf = (ts) => (game && game.isQuietGf ? game.isQuietGf(ts) : game && game.isNoEnemySpike && game.isNoEnemySpike(ts));
    const gf = gfs.filter((ts) => !quietGf(ts)).length;
    const mn9 = this.rec.trace(['MN9_R', 'MN9_L'], t, 0.06);
    let html = null, cls = '';
    const tail = this.synth ? '<small>(synthetic)</small>' : '';
    const cOn = !hit && contact && contact.a > 0.003 && CONTACT_TXT[contact.part];
    if (hit) {
      const part = /thorax/.test(hit.geom) ? 'thorax' : /head|eye|rostrum|haustellum/.test(hit.geom) ? 'head' : '';
      html = `<span class="dot" style="background:#ff4d3d"></span>Hit${part ? `<small>(${part})</small>` : ''}`;
      cls = 'callout-hit';
    } else if (cOn) {
      html = `<span class="dot" style="background:${CONTACT_DOT[contact.part]}"></span>${esc(CONTACT_TXT[contact.part])}`;
      cls = 'callout-contact';
    } else if (gf > 0) html = `<span class="dot" style="background:#ff6b5b"></span>Escape neuron fired${tail}`;
    else if (mn9 > 1.5 && !quiet) html = `<span class="dot" style="background:#ffc94a"></span>Tongue neuron (MN9) firing${tail}`;
    if (!html || !p) { el.hidden = true; return; }
    if (el.dataset.html !== html) { el.innerHTML = html; el.dataset.html = html; }
    // above the fly, unless that would reach the labels at the top (a high jump): then below it. Run 3: a contact callout
    // keeps above the head's top too (in a close-up the head is ~260 px tall)
    const rem = parseFloat(document.documentElement.style.fontSize) || 16;
    const limit = (this.labelsOn ? this.labelsBottom || 0 : (this.el('tag-synth').hidden ? 0 : 4.2 * rem)) + 0.5 * rem;
    let yAbove = p.y - viewH * 0.06;
    if (cOn && Number.isFinite(headTop)) yAbove = Math.min(yAbove, headTop - viewH * 0.014);
    const below = yAbove - 2.2 * rem < limit;
    el.className = 'callout' + (cls ? ' ' + cls : '') + (below ? ' callout-below' : '');
    el.style.opacity = hit ? hit.a.toFixed(3) : cOn ? contact.a.toFixed(3) : '';
    el.hidden = false;
    el.style.left = `${p.x}px`;
    el.style.top = `${below ? p.y + viewH * 0.075 : yAbove}px`;
  }
}

function slotHtml(key, dyn = null) {
  const dot = `<span class="dot" style="background:${SLOT_DOT[key] || (/^r3Graze/.test(key) ? '#ffc94a' : '#ffffff')}"></span>`;
  // run-3 pass: the hit line with our hit flash and pop named; arm F's coin line with the tongue disclosure; a graze line
  // (its text built from the recording: run3.js grazeText)
  if (key === 'r3Hit') return dot + esc(TXT.r3Hit) + '<span class="sep">|</span>' + esc(TXT.hitPop);
  if (key === 'r3CoinF') return dot + esc(TXT.r3CoinF) + '<span class="sep">|</span>' + esc(TXT.r3TongueTag);
  if (/^r3Graze_/.test(key)) return dot + esc((dyn && dyn[key]) || '');
  if (key === 'tongue') {
    return dot + '<b>Tongue movement, aim and coin effect:</b>&nbsp;our animation<span class="sep">|</span>' +
      '<b>when it moves:</b>&nbsp;set by its tongue neuron (MN9)';
  }
  if (key === 'r2Tongue') {
    // label 7's last sentence, with the tongue animation named as ours (as in run 1)
    return dot + esc(TXT.r2Tongue) + '<span class="sep">|</span><b>Tongue movement, aim and coin effect:</b>&nbsp;our animation' +
      '<span class="sep">|</span><b>when it moves:</b>&nbsp;set by its tongue neuron (MN9)';
  }
  if (key === 'c2StopTongue') {
    // fix1 (compactlabels): label 7's last two sentences with the tongue disclosure, in one row of the split screen
    return dot + '<span class="lab-text">' + esc(TXT.c2StopTongue) + '<span class="sep">|</span><b>Tongue movement, aim and coin effect:</b>' +
      '&nbsp;our animation<span class="sep">|</span><b>when it moves:</b>&nbsp;set by its tongue neuron (MN9)</span>';
  }
  return dot + esc(TXT[key] || key);
}
// fix1: the raster callout's text: the no-enemy line (one line), the "fired again" line (two lines, so the pill stays
// left of the walking fly)
function rcHtml(key) {
  const dot = '<span class="dot" style="background:#ff6b5b"></span>';
  if (key === 'r2GfAgain') return dot + `<span class="rc-text">${esc(TXT.r2GfAgain1)}<br>${esc(TXT.r2GfAgain2)}</span>`;
  return dot + esc(TXT[key] || key);
}
function smooth01(x) { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); }
function clamp01(x) { return Math.min(1, Math.max(0, x)); }
// the synthetic recording's two moment pills: visibility (not the hidden attribute) keeps both rows in the layout, so
// the tongue pill never snaps up a row when the touch pill fades (CHECK_tongue T4)
function setLabel(el, a) {
  el.hidden = false;
  if (!(a > 0.003)) { el.style.visibility = 'hidden'; return; }
  el.style.visibility = 'visible';
  el.style.opacity = a.toFixed(3);
  el.style.transform = `translateY(${((1 - a) * 0.35).toFixed(3)}rem)`;
}
function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y);
  g.arcTo(x + w, y, x + w, y + h, r);
  g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r);
  g.arcTo(x, y, x + w, y, r);
  g.closePath();
}
function place(el, x, y, r, a) {
  el.hidden = false;
  el.style.left = `${x.toFixed(1)}px`;
  el.style.top = `${y.toFixed(1)}px`;
  el.style.width = el.style.height = `${(2 * r).toFixed(1)}px`;
  el.style.opacity = a.toFixed(3);
}
function fmt(v) { return Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : v.toFixed(1); }
function hashf(x) { const s = Math.sin(x * 12.9898e3) * 43758.5453; return s - Math.floor(s); }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
