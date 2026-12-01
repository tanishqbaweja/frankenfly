// The Reanimate effect: a few branching lightning bolts over the arena while the run loads (skipped under reduced
// motion). Pure canvas 2D; stops by itself.
export function bolts(canvas, { duration = 1400, reduced = false } = {}) {
  if (reduced || !canvas) return;
  const g = canvas.getContext('2d');
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const t0 = performance.now();
  const strike = (x0, y0, x1, y1, depth) => {
    const pts = [[x0, y0]];
    const n = 14;
    for (let i = 1; i < n; i++) {
      const f = i / n;
      pts.push([x0 + (x1 - x0) * f + (Math.random() - 0.5) * w * 0.07, y0 + (y1 - y0) * f + (Math.random() - 0.5) * 18]);
    }
    pts.push([x1, y1]);
    g.beginPath();
    pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.stroke();
    if (depth > 0) {
      const k = 3 + Math.floor(Math.random() * 6);
      const [bx, by] = pts[k];
      strike(bx, by, bx + (Math.random() - 0.3) * w * 0.25, by + h * (0.15 + Math.random() * 0.25), depth - 1);
    }
  };
  const frame = (now) => {
    const e = now - t0;
    g.clearRect(0, 0, w, h);
    if (e > duration) return;
    if (Math.random() < 0.55) {
      g.lineCap = 'round';
      g.shadowColor = '#c6ff4a'; g.shadowBlur = 18;
      g.strokeStyle = 'rgba(214,255,140,0.95)'; g.lineWidth = 2.2;
      const x0 = w * (0.15 + Math.random() * 0.7);
      strike(x0, -10, x0 + (Math.random() - 0.5) * w * 0.3, h * (0.55 + Math.random() * 0.4), 2);
      g.shadowBlur = 0;
      g.fillStyle = `rgba(198,255,74,${0.05 + Math.random() * 0.06})`;
      g.fillRect(0, 0, w, h);
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
