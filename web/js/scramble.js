// The scramble explainer (Evidence view): the right-side danger cells and the escape neuron, real links against the
// same links after a degree-preserving shuffle. The drawing is an illustration of the method; the counts in the
// caption are the whole-brain counts from the real and scrambled MaleCNS graphs.
import { shuffleTargets, degrees } from './shuffle.js';

export function renderScramble(canvas, capEl, groups) {
  const L = groups.lplc2_gf_links;
  const sum = (blk) => Object.entries(blk).reduce((a, [, v]) => ({ c: a.c + v.connections, s: a.s + v.synapses }), { c: 0, s: 0 });
  const real = sum(L.real), scr = sum(L.scrambled);
  const fmt = (n) => n.toLocaleString('en-US');
  capEl.innerHTML = `Whole brain, danger cells (LPLC2 + LC4, both sides) to the two escape neurons: <b>${fmt(real.c)} connections, ${fmt(real.s)} synapses</b> in the real wiring; <b>${fmt(scr.c)} connections, ${fmt(scr.s)} synapses</b> after the shuffle. Drawing: 146 right-side danger cells, 140 other neurons and the right escape neuron; each link keeps its source, the targets are shuffled.`;

  // nodes: 0 = GF, 1..146 = danger cells, then 140 "other" neurons
  const nDanger = 146, nOther = 140;
  const per = (L.LPLC2_R_to_GF_R_per_cell || []).map((x) => x.synapses_to_GF_R);
  const links = [];
  for (let i = 0; i < nDanger; i++) links.push([1 + i, 0, per[i] || 30]);
  for (let i = 0; i < 260; i++) {
    const a = 1 + nDanger + ((i * 37) % nOther), b = 1 + nDanger + ((i * 53 + 11) % nOther);
    if (a !== b) links.push([a, b, 8]);
  }
  for (let i = 0; i < 90; i++) links.push([1 + ((i * 29) % nDanger), 1 + nDanger + ((i * 17) % nOther), 6]);
  let seed = 99301;
  let shuffled = shuffleTargets(links, seed);
  let mode = 'real', mix = 0, target = 0;

  const ctx = canvas.getContext('2d');
  const btn = document.createElement('button');
  btn.className = 'btn'; btn.type = 'button'; btn.textContent = 'Scramble the wiring';
  canvas.insertAdjacentElement('afterend', btn);
  const deg = document.createElement('p');
  deg.style.fontSize = '12.5px';
  canvas.parentElement.appendChild(deg);
  const checkDegrees = () => {
    const a = degrees(links), b = degrees(shuffled);
    let same = true;
    for (const [k, v] of a.out) if (b.out.get(k) !== v) same = false;
    for (const [k, v] of a.inn) if (b.inn.get(k) !== v) same = false;
    deg.textContent = same ? 'Check: every neuron keeps its number of links in and out after the shuffle.' : 'Degree check failed.';
  };
  checkDegrees();
  btn.addEventListener('click', () => {
    if (mode === 'real') { mode = 'scr'; target = 1; btn.textContent = 'Back to the real wiring'; }
    else { mode = 'real'; target = 0; btn.textContent = 'Scramble again'; seed += 1; shuffled = shuffleTargets(links, seed); checkDegrees(); }
  });

  const pos = (i, w, h) => {
    if (i === 0) return [w * 0.82, h * 0.5];
    if (i <= nDanger) { const f = (i - 1) / (nDanger - 1); const a = -1.15 + f * 2.3; return [w * 0.12 + Math.cos(a) * 30, h * 0.5 + Math.sin(a) * h * 0.42]; }
    const j = i - nDanger - 1; const f = j / nOther;
    return [w * (0.42 + 0.22 * ((j * 7919) % 97) / 97), h * (0.08 + 0.84 * f)];
  };

  const draw = () => {
    const dpr = Math.min(2, window.devicePixelRatio || 1), w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    mix += (target - mix) * 0.08;
    for (let k = 0; k < links.length; k++) {
      const [s, d0, wgt] = links[k], d1 = shuffled[k][1];
      const [x0, y0] = pos(s, w, h);
      const [ax, ay] = pos(d0, w, h), [bx, by] = pos(d1, w, h);
      const x1 = ax + (bx - ax) * mix, y1 = ay + (by - ay) * mix;
      const toGF = (mix < 0.5 ? d0 : d1) === 0;
      const fromDanger = s <= nDanger;
      ctx.strokeStyle = toGF && fromDanger ? 'rgba(239,116,98,0.55)' : toGF ? 'rgba(239,116,98,0.3)' : fromDanger ? 'rgba(123,199,236,0.22)' : 'rgba(147,162,181,0.14)';
      ctx.lineWidth = toGF ? Math.max(0.6, Math.min(2.4, wgt / 22)) : 0.6;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo((x0 + x1) / 2, y0, (x0 + x1) / 2, y1, x1, y1); ctx.stroke();
    }
    for (let i = 1; i <= nDanger + nOther; i++) {
      const [x, y] = pos(i, w, h);
      ctx.fillStyle = i <= nDanger ? '#7bc7ec' : '#56606c';
      ctx.beginPath(); ctx.arc(x, y, i <= nDanger ? 2.2 : 1.8, 0, 7); ctx.fill();
    }
    const [gx, gy] = pos(0, w, h);
    ctx.fillStyle = '#ef7462'; ctx.shadowColor = '#ef7462'; ctx.shadowBlur = 16;
    ctx.beginPath(); ctx.arc(gx, gy, 9, 0, 7); ctx.fill(); ctx.shadowBlur = 0;
    ctx.font = '12px "Space Grotesk", sans-serif'; ctx.fillStyle = '#e7eef5';
    ctx.fillText('escape neuron (GF)', gx - 50, gy + 26);
    ctx.fillStyle = '#7bc7ec'; ctx.fillText('danger cells', 10, 18);
    ctx.fillStyle = '#8a96a3'; ctx.fillText('other neurons', w * 0.46, 18);
    ctx.fillStyle = mode === 'real' ? '#7fd59b' : '#c49af2';
    ctx.fillText(mode === 'real' ? 'REAL WIRING' : 'SCRAMBLED: same link counts, random partners', w - 330, h - 14);
    requestAnimationFrame(draw);
  };
  requestAnimationFrame(draw);
}
