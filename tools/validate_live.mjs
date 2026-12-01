// Browser side of the live-engine check (tools/validate_live_ref.py is the reference side).
// Runs the same protocols in the WebGPU engine with the same Poisson kicks, compares every neuron's spike count per
// 50.4 ms window with the reference simulator of the recorded runs, and writes web/data/live/validation.json.
// Needs Playwright and a WebGPU-capable Chrome:  node tools/validate_live.mjs <reference json>
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PORT = 8798;
const refPath = process.argv[2];
if (!refPath) { console.error('usage: node tools/validate_live.mjs <reference json from validate_live_ref.py>'); process.exit(2); }
const REF = JSON.parse(fs.readFileSync(refPath, 'utf8'));
let chromium;
try { ({ chromium } = await import('playwright')); } catch (e) {
  try { ({ chromium } = await import(process.env.PLAYWRIGHT_PATH || 'playwright')); } catch (e2) {
    console.error('Playwright is not installed: npm i -D playwright && npx playwright install chromium');
    process.exit(2);
  }
}
const server = spawn(process.execPath, [path.join(ROOT, 'tools', 'serve.mjs'), String(PORT)], { stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 700));
const browser = await chromium.launch({ headless: false, args: ['--ignore-gpu-blocklist', '--enable-unsafe-webgpu'] });
try {
  const page = await browser.newPage();
  await page.goto(`http://localhost:${PORT}/`);
  const protos = Object.values(REF.protocols).map((p) => ({ name: p.name, electrode: p.electrode, hz: p.hz, seed: p.seed,
    windows: p.windows.length }));
  const live = await page.evaluate(async ({ protos, W }) => {
    const meta = await (await fetch('data/live/live.json')).json();
    const { rowptr, edges } = await new Promise((res, rej) => {
      const w = new Worker('js/live/decode.worker.js', { type: 'module' });
      w.onmessage = (ev) => { if (ev.data.type === 'done') res(ev.data); else if (ev.data.type === 'error') rej(new Error(ev.data.message)); };
      w.postMessage({ base: new URL('data/live/', location.href).href, meta });
    });
    const { LiveBrain } = await import('./js/live/engine.js');
    const brain = await LiveBrain.create(meta, rowptr, edges);
    const out = { adapter: [brain.info.vendor, brain.info.architecture].filter(Boolean).join(' ') || '?', protocols: {} };
    for (const p of protos) {
      brain.reset();
      brain.setSeed(p.seed);
      for (const k of Object.keys(brain.electrodes)) brain.setElectrode(k, 0);
      brain.setElectrode(p.electrode, p.hz);
      const windows = [];
      for (let k = 0; k < p.windows; k++) {
        const st = brain.run(W);
        const { counts } = await brain.read(st);
        const d = {};
        for (let i = 0; i < counts.length; i++) if (counts[i]) d[i] = counts[i];
        windows.push(d);
      }
      out.protocols[p.name] = { windows };
    }
    brain.destroy();
    return out;
  }, { protos, W: 28 });

  const meta = JSON.parse(fs.readFileSync(path.join(ROOT, 'web/data/live/live.json'), 'utf8'));
  const summary = { graph_hash: REF.graph_hash, window_ms: REF.window_ms, adapter: live.adapter,
    reference: 'engine/sim/sim.py (the recorded runs\' simulator), PyTorch, CPU, the same Poisson kicks', protocols: {} };
  for (const p of Object.values(REF.protocols)) {
    const L = live.protocols[p.name].windows, R = p.windows;
    let firstDiff = null, same = 0, total = 0;
    const perWin = [];
    const totR = new Map(), totL = new Map();
    for (let k = 0; k < R.length; k++) {
      const keys = new Set([...Object.keys(R[k]), ...Object.keys(L[k])]);
      let differ = 0, matched = 0, all = 0;
      for (const i of keys) {
        const a = R[k][i] || 0, b = L[k][i] || 0;
        matched += Math.min(a, b); all += Math.max(a, b);
        if (a !== b) differ++;
        totR.set(i, (totR.get(i) || 0) + a); totL.set(i, (totL.get(i) || 0) + b);
      }
      if (differ && firstDiff === null) firstDiff = k;
      same += matched; total += all;
      perWin.push({ ref: Object.values(R[k]).reduce((x, y) => x + y, 0), live: Object.values(L[k]).reduce((x, y) => x + y, 0), neurons_differ: differ });
    }
    const rate = (m, idx) => idx.reduce((a, i) => a + (m.get(String(i)) || 0), 0) / idx.length / (R.length * REF.window_ms / 1000);
    const readouts = {};
    for (const [k, g] of Object.entries(meta.readouts)) {
      const a = rate(totR, g.idx), b = rate(totL, g.idx);
      if (a || b) readouts[k] = { ref_hz: +a.toFixed(1), live_hz: +b.toFixed(1) };
    }
    summary.protocols[p.name] = {
      electrode: p.electrode, hz: p.hz, ms: +(R.length * REF.window_ms).toFixed(1),
      spikes_ref: perWin.reduce((a, w) => a + w.ref, 0), spikes_live: perWin.reduce((a, w) => a + w.live, 0),
      identical_windows: firstDiff === null ? R.length : firstDiff,
      identical_ms: +((firstDiff === null ? R.length : firstDiff) * REF.window_ms).toFixed(1),
      matched_spike_fraction: +(same / Math.max(1, total)).toFixed(4),
      readouts, windows: perWin,
    };
  }
  fs.writeFileSync(path.join(ROOT, 'web/data/live/validation.json'), JSON.stringify(summary, null, 1));
  for (const [k, s] of Object.entries(summary.protocols)) {
    console.log(`${k}: ref ${s.spikes_ref} vs live ${s.spikes_live} spikes; identical for the first ${s.identical_ms} ms; `
      + `matched ${(100 * s.matched_spike_fraction).toFixed(2)}% of spikes; ` + Object.entries(s.readouts).map(([r, v]) => `${r} ${v.ref_hz}/${v.live_hz} Hz`).join(', '));
  }
} finally {
  await browser.close();
  server.kill();
}
