// Live read-outs: the firing rate of the neurons the recorded runs read, as rolling traces (one lane each).
// Rates are spikes per window / window length, smoothed with a 100 ms (brain time) exponential average.
const LANE_MAX_HZ = 200;

export class Scope {
  /** channels: [{ key, label, sub, colour, idx: [graph indices] }] */
  constructor(canvas, channels, { spanMs = 4000 } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.channels = channels;
    this.spanMs = spanMs;
    this.clear();
    new ResizeObserver(() => this._resize()).observe(canvas);
    this._resize();
  }

  clear() {
    this.t = 0;
    this.data = this.channels.map(() => []);     // [tMs, smoothed Hz]
    this.ema = this.channels.map(() => 0);
    this.dirty = true;
  }

  _resize() {
    const r = Math.min(2, window.devicePixelRatio || 1);
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.canvas.width = Math.round(w * r); this.canvas.height = Math.round(h * r);
    this.dpr = r;
    this.dirty = true;
    // repaint now: a resize clears the canvas after the frame's draw, so a resize on every frame (the lanes making room
    // for a note) painted it blank until the size settled
    this.draw();
  }

  /** counts: spikes per neuron in a window of `ms` brain milliseconds ending at brain time tMs. */
  push(tMs, counts, ms) {
    if (ms <= 0) return;
    const a = 1 - Math.exp(-ms / 100);
    this.channels.forEach((c, j) => {
      let s = 0;
      for (const i of c.idx) s += counts[i];
      const hz = c.idx.length ? s / c.idx.length / (ms / 1000) : 0;
      this.ema[j] += (hz - this.ema[j]) * a;
      const d = this.data[j];
      d.push([tMs, this.ema[j]]);
      while (d.length > 2 && d[0][0] < tMs - this.spanMs - 200) d.shift();
    });
    this.t = tMs;
    this.dirty = true;
  }

  current(key) { const j = this.channels.findIndex((c) => c.key === key); return j < 0 ? 0 : this.ema[j]; }

  /** Change one lane (label, sub, idx) and clear its trace. */
  setChannel(key, patch) {
    const j = this.channels.findIndex((c) => c.key === key);
    if (j < 0) return;
    Object.assign(this.channels[j], patch);
    this.data[j] = [];
    this.ema[j] = 0;
    this.dirty = true;
  }

  /** Change only a lane's second line (its trace is kept): the Disconnect boxes mark a read-out as disconnected. */
  setSub(key, sub) {
    const c = this.channels.find((x) => x.key === key);
    if (!c || c.sub === sub) return;
    c.sub = sub;
    this.dirty = true;
  }

  draw() {
    if (!this.dirty) return;
    this.dirty = false;
    const { ctx } = this, r = this.dpr || 1;
    const W = this.canvas.width / r, H = this.canvas.height / r;
    if (!W || !H) return;
    ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const gutter = W < 520 ? 118 : 176, right = 54, n = this.channels.length, axisH = 15, lh = (H - axisH) / n;
    const x0 = gutter, x1 = W - right, t1 = Math.max(this.t, this.spanMs), t0 = t1 - this.spanMs;
    const X = (t) => x0 + (t - t0) / this.spanMs * (x1 - x0);
    ctx.font = '600 11px "Space Grotesk", system-ui, sans-serif';
    // time grid: one line per brain second
    ctx.strokeStyle = 'rgba(255,255,255,0.06)'; ctx.lineWidth = 1;
    for (let s = Math.ceil(t0 / 1000) * 1000; s <= t1; s += 1000) {
      const x = Math.round(X(s)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
      ctx.fillStyle = 'rgba(200,210,225,0.38)'; ctx.fillText(`${(s / 1000).toFixed(0)} s`, x + 3, H - 4);
    }
    this.channels.forEach((c, j) => {
      const y0 = j * lh, base = y0 + lh - 6, top = y0 + 8;
      if (!c.idx.length) {                     // an empty lane ("your pick" before a type is chosen)
        ctx.fillStyle = c.colour; ctx.fillText(c.label, 10, y0 + lh / 2 - 1);
        ctx.fillStyle = 'rgba(200,210,225,0.42)';
        ctx.fillText(c.empty || '', x0 + 6, y0 + lh / 2 + 4);
        return;
      }
      const Y = (hz) => base - Math.min(1, hz / LANE_MAX_HZ) * (base - top);
      ctx.strokeStyle = 'rgba(255,255,255,0.07)';
      ctx.beginPath(); ctx.moveTo(x0, Math.round(base) + 0.5); ctx.lineTo(x1, Math.round(base) + 0.5); ctx.stroke();
      const d = this.data[j];
      if (d.length > 1) {
        ctx.beginPath();
        ctx.moveTo(X(Math.max(t0, d[0][0])), base);
        for (const [t, hz] of d) if (t >= t0) ctx.lineTo(X(t), Y(hz));
        ctx.lineTo(X(d[d.length - 1][0]), base);
        ctx.closePath();
        ctx.fillStyle = c.colour + '33';
        ctx.fill();
        ctx.beginPath();
        let first = true;
        for (const [t, hz] of d) { if (t < t0) continue; if (first) { ctx.moveTo(X(t), Y(hz)); first = false; } else ctx.lineTo(X(t), Y(hz)); }
        ctx.strokeStyle = c.colour; ctx.lineWidth = 1.6; ctx.stroke();
      }
      ctx.fillStyle = c.colour;
      ctx.fillText(c.label, 10, y0 + lh / 2 - 1);
      if (c.sub && W >= 520) { ctx.fillStyle = 'rgba(200,210,225,0.5)'; ctx.font = '500 10.5px "Space Grotesk", system-ui, sans-serif'; ctx.fillText(c.sub, 10, y0 + lh / 2 + 13); ctx.font = '600 11px "Space Grotesk", system-ui, sans-serif'; }
      const v = this.ema[j];
      ctx.fillStyle = v >= 1 ? c.colour : 'rgba(200,210,225,0.4)';
      ctx.font = '600 12px "JetBrains Mono", ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(`${v >= 1 ? Math.round(v) : 0} Hz`, W - 8, y0 + lh / 2 + 4);
      ctx.textAlign = 'left';
      ctx.font = '600 11px "Space Grotesk", system-ui, sans-serif';
    });
  }
}
