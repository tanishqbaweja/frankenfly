// The timeline: the run's spike raster (its neurons) under our code's inputs, with game events. Click or drag to seek.
import { simToX, xToSim, lowerBound } from './clock.js';

const C = { fly: '#5fe3c6', ours: '#ffb020', go: '#7fd59b', stop: '#c49af2', jump: '#ef7462', tongue: '#f6c34e',
  input: '#7bc7ec', text: '#a3b0bd', text3: '#6c7a88', line: '#1d2631', bg: '#0a0e13' };

function rowsFor(neuro, walkPlugged) {
  const ch = neuro.channels || {}, I = neuro.inputs || {};
  const pick = (names) => names.filter((n) => ch[n]).map((n) => ch[n]);
  const rows = [];
  if (I.sky && I.sky.length) rows.push({ label: 'Moving sky stripes', owner: 'ours', bands: I.sky, colour: C.ours });
  const danger = [...(I.danger_L || []), ...(I.danger_R || [])];
  if (danger.length) rows.push({ label: 'Danger-cell shortcut', owner: 'ours', bands: danger.sort((a, b) => a[0] - b[0]), colour: C.ours });
  const sugar = [...(I.sugar_mouth || []), ...(I.sugar_leg || [])];
  rows.push({ label: 'Sugar input (coin rule)', owner: 'ours', bands: sugar.sort((a, b) => a[0] - b[0]), colour: C.ours });
  rows.push({ label: 'Danger cells LC4/LPLC2', owner: 'fly', spikes: pick(['LPLC2_L', 'LPLC2_R', 'LC4_L', 'LC4_R']), colour: C.input, dense: true });
  rows.push({ label: 'Escape neuron GF', owner: 'fly', spikes: pick(['GF_L', 'GF_R']), colour: C.jump, tall: true });
  rows.push({ label: 'Walking DNg100', owner: 'fly', spikes: pick(['DNg100_L', 'DNg100_R']), colour: C.go, dense: true });
  rows.push({ label: 'Stop candidates', owner: 'fly', spikes: pick(['Foxglove_L', 'Foxglove_R', 'Bluebell_L', 'Bluebell_R', 'BRK_L1', 'BRK_L2', 'BRK_L3', 'BRK_R1', 'BRK_R2', 'BRK_R3']), colour: C.stop, dense: true });
  rows.push({ label: 'Tongue neuron MN9', owner: 'fly', spikes: pick(['MN9_L', 'MN9_R']), colour: C.tongue, dense: true });
  const wc = neuro.walk_command;
  if (wc && !walkPlugged) {
    const bands = [];
    let a = null;
    for (let i = 0; i < wc.t.length; i++) {
      const on = wc.mode[i] !== 0;
      if (on && a === null) a = wc.t[i] - 0.01;
      if (!on && a !== null) { bands.push([a, wc.t[i] - 0.01]); a = null; }
    }
    if (a !== null) bands.push([a, neuro.t1]);
    rows.push({ label: 'Walking program (on its say)', owner: 'ours', bands, colour: '#c78a1a' });
  } else {
    rows.push({ label: 'Walking program (always on)', owner: 'ours', bands: [[neuro.t0, neuro.t1]], colour: '#c78a1a' });
  }
  return rows;
}

export class Timeline {
  constructor(canvas, onSeek) {
    this.canvas = canvas;
    this.onSeek = onSeek;
    this.neuro = null;
    this.t = null;
    this.gutter = 196;
    this.static = document.createElement('canvas');
    this._drag = false;
    const seekAt = (ev) => {
      if (!this.neuro) return;
      const b = canvas.getBoundingClientRect();
      const x = ev.clientX - b.left;
      if (x < this.gutter - 4) return;
      this.onSeek(xToSim(x, this.neuro.t0, this.neuro.t1, this.gutter, b.width - this.gutter - 12));
    };
    canvas.addEventListener('pointerdown', (ev) => { this._drag = true; canvas.setPointerCapture(ev.pointerId); seekAt(ev); });
    canvas.addEventListener('pointermove', (ev) => { if (this._drag) seekAt(ev); });
    canvas.addEventListener('pointerup', () => { this._drag = false; });
    new ResizeObserver(() => this.redraw()).observe(canvas);
  }

  /** empty: the line shown with no run (while the next run loads, say). */
  setRun(neuro, walkPlugged, empty) {
    this.neuro = neuro;
    this.rows = neuro ? rowsFor(neuro, walkPlugged) : [];
    this.emptyText = empty || 'Reanimate a run to see its neurons fire.';
    this.redraw();
  }

  redraw() {
    const cv = this.canvas, dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) return;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    const s = this.static;
    s.width = cv.width; s.height = cv.height;
    const g = s.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    if (!this.neuro) {
      g.fillStyle = C.text3; g.font = '13px "Space Grotesk", sans-serif';
      g.fillText(this.emptyText || 'Reanimate a run to see its neurons fire.', 16, h / 2);
      this.draw(this.t);
      return;
    }
    const { t0, t1 } = this.neuro;
    // the label column fits the longest lane label (on a phone 116 px cut "Walking program (on its say)" into the plot)
    g.font = `${w < 600 ? 9.5 : 11.5}px "Space Grotesk", sans-serif`;
    const longest = Math.max(0, ...this.rows.map((r) => g.measureText(r.label).width));
    this.gutter = Math.min(Math.round(w * 0.45), Math.max(w < 600 ? 116 : 196, Math.ceil(22 + longest + 10)));
    const x0 = this.gutter, pw = w - this.gutter - 12;
    const top = 24, rowH = Math.max(13, Math.min(56, (h - top - 10) / this.rows.length));   // the lanes fill the panel (the switchboard sets its height)
    // time axis
    g.font = '10.5px "JetBrains Mono", monospace'; g.fillStyle = C.text3; g.textBaseline = 'middle';
    const pxPerS = pw / Math.max(1e-6, t1 - t0);                // ticks at least 44 px apart (a phone's plot is narrow)
    const stepS = [1, 2, 5, 10, 20].find((s) => s * pxPerS >= 44) || 30;
    for (let s0 = Math.ceil(t0); s0 <= t1; s0 += stepS) {
      const x = simToX(s0, t0, t1, x0, pw);
      g.fillStyle = C.line; g.fillRect(x, top - 4, 1, h - top);
      g.fillStyle = C.text3; g.fillText(`${s0}s`, x + 3, 9);
    }
    // events
    for (const e of this.neuro.events || []) {
      const x = simToX(e.t, t0, t1, x0, pw);
      if (e.type === 'coin_touch') { g.fillStyle = C.tongue; g.beginPath(); g.arc(x, 15, 3.2, 0, 7); g.fill(); }
      else if (e.type === 'hit') { g.strokeStyle = C.jump; g.lineWidth = 1.6; g.beginPath(); g.moveTo(x - 3, 12); g.lineTo(x + 3, 18); g.moveTo(x + 3, 12); g.lineTo(x - 3, 18); g.stroke(); }
      else if (e.type === 'jump_start') { g.strokeStyle = C.jump; g.lineWidth = 1.6; g.beginPath(); g.arc(x, 18, 4, Math.PI, 2 * Math.PI); g.stroke(); }
      else if (e.type === 'finish') { g.fillStyle = C.fly; g.fillRect(x, 8, 1.5, 12); g.fillRect(x, 8, 7, 5); }
    }
    // rows
    this.rows.forEach((r, i) => {
      const y = top + i * rowH;
      g.fillStyle = i % 2 ? 'rgba(255,255,255,0.015)' : 'rgba(255,255,255,0.03)';
      g.fillRect(x0, y, pw, rowH - 1);
      // label + owner mark
      g.fillStyle = r.owner === 'fly' ? C.fly : C.ours;
      g.fillRect(8, y + rowH / 2 - 4, 8, 8);
      g.fillStyle = C.text; g.font = `${w < 600 ? 9.5 : 11.5}px "Space Grotesk", sans-serif`;
      g.fillText(r.label, 22, y + rowH / 2);
      if (r.bands) {
        g.fillStyle = r.colour; g.globalAlpha = 0.75;
        for (const [a, b] of r.bands) {
          const xa = simToX(Math.max(a, t0), t0, t1, x0, pw), xb = simToX(Math.min(b, t1), t0, t1, x0, pw);
          g.fillRect(xa, y + 3, Math.max(1.5, xb - xa), rowH - 7);
        }
        g.globalAlpha = 1;
      }
      if (r.spikes) {
        g.fillStyle = r.colour;
        const hh = r.tall ? rowH - 4 : rowH - 8;
        for (const arr of r.spikes) for (const sp of arr) {
          if (sp < t0 || sp > t1) continue;
          const x = simToX(sp, t0, t1, x0, pw);
          g.globalAlpha = r.dense ? 0.55 : 1;
          g.fillRect(x, y + (rowH - hh) / 2, r.tall ? 2 : 1, hh);
        }
        g.globalAlpha = 1;
      }
    });
    this.layout = { x0, pw, top, rowH, h };
    this.draw(this.t);
  }

  draw(t) {
    this.t = t;
    const cv = this.canvas, g = cv.getContext('2d');
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, cv.width, cv.height);
    g.drawImage(this.static, 0, 0);
    if (!this.neuro || t === null || t === undefined || !this.layout) return;
    const dpr = cv.width / cv.clientWidth;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const { x0, pw, h } = this.layout;
    const x = simToX(Math.max(this.neuro.t0, Math.min(this.neuro.t1, t)), this.neuro.t0, this.neuro.t1, x0, pw);
    g.fillStyle = 'rgba(198,255,74,0.07)'; g.fillRect(x0, 0, x - x0, h);
    g.fillStyle = '#c6ff4a'; g.fillRect(x - 0.75, 0, 1.5, h);
  }

  /** Next interesting event after t (coin touch, enemy, finish). */
  nextEventAfter(t) {
    if (!this.neuro) return null;
    const ev = (this.neuro.events || []).filter((e) => ['coin_touch', 'jump_start', 'hit', 'enemy_start', 'finish'].includes(e.type));
    const times = ev.map((e) => e.t).sort((a, b) => a - b);
    const i = lowerBound(times, t + 0.05);
    return i < times.length ? times[i] : null;
  }
}
