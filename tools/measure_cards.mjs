// The Operating table's eight experiment cards (and the stripes alone on scrambled wiring), measured on the live engine: 4 seeds each, 1 s runs (1.5 s with the
// stripes, 2 s for bitter). It prints the read-out rates, the walking neurons' spikes and first spike, and when
// network activity first passes 100,000 spikes/s (the bitter runaway). Every number on the cards comes from this.
// Needs Playwright with WebGPU (npm i -D playwright, or PLAYWRIGHT_PATH). Run: npm run cards
//   env: BASE (default: the live site)
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const BASE = process.env.BASE || 'https://tanishqbaweja.github.io/frankenfly/';
let chromium;
try {
  const spec = process.env.PLAYWRIGHT_PATH ? pathToFileURL(path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')).href : 'playwright';
  ({ chromium } = await import(spec));
} catch (e) {
  console.error('Playwright is not installed: npm i -D playwright && npx playwright install chromium (or set PLAYWRIGHT_PATH)');
  process.exit(2);
}
const browser = await chromium.launch({ headless: false, args: ['--ignore-gpu-blocklist', '--enable-unsafe-webgpu'] });
try {
  const page = await browser.newPage({ viewport: { width: 800, height: 500 } });
  await page.goto(BASE + '#evidence');
  const rows = await page.evaluate(async () => {
    const meta = await (await fetch('data/live/live.json')).json();
    const { rowptr, edges, stripes } = await new Promise((res, rej) => {
      const w = new Worker('js/live/decode.worker.js', { type: 'module' });
      w.onmessage = (ev) => { if (ev.data.type === 'done') res(ev.data); else if (ev.data.type === 'error') rej(new Error(ev.data.message)); };
      w.postMessage({ base: new URL('data/live/', location.href).href, meta });
    });
    const { LiveBrain } = await import('./js/live/engine.js');
    const brain = await LiveBrain.create(meta, rowptr, edges, stripes);
    const danger = [...meta.electrodes.danger_L.idx, ...meta.electrodes.danger_R.idx];
    const ro = meta.readouts;
    const walk = [...ro.DNg100_L.idx, ...ro.DNg100_R.idx];
    // the cards' own setups (web/js/live/table.js EXPERIMENTS)
    const EXPS = [
      { id: 'sugar', on: { sugar_mouth: 200 } },
      { id: 'stripes', on: {}, stripes: true },
      { id: 'both', on: { sugar_mouth: 200 }, stripes: true },
      { id: 'who', on: { sugar_mouth: 200 }, stripes: true, silence: ['stop'] },
      { id: 'loom', on: { danger_L: 8 } },
      { id: 'snip', on: { danger_L: 8 }, snip: true },
      { id: 'scramble', on: { sugar_mouth: 200 }, stripes: true, scramble: true },
      { id: 'bitter', on: { bitter: 200 } },
      // not a card: backs "Scrambled: never" for the stripes alone (README, Devpost), which the scramble card measures with sugar on too
      { id: 'stripes-scrambled', on: {}, stripes: true, scramble: true },
    ];
    const CH = 1.8;
    const out = [];
    for (const x of EXPS) {
      const ms = x.id === 'bitter' ? 2000 : x.stripes ? 1500 : 1000, chunks = Math.round(ms / CH);
      const sum = {}, runs = [];
      for (const seed of [1, 2, 3, 4]) {
        brain.scramble(x.scramble ? 7 : null);
        brain.snip('danger_gf', danger, meta.silence.GF.idx, !!x.snip);
        for (const k of Object.keys(meta.silence)) brain.setSilenced(k, (x.silence || []).includes(k));
        brain.reset(); brain.setSeed(seed);
        for (const k of Object.keys(meta.electrodes)) brain.setElectrode(k, x.on[k] || 0);
        if (x.stripes) brain.setStripes(true);
        const tot = new Float64Array(meta.n);
        let done = 0, walkN = 0, walkFirst = null, runaway = null;
        while (done < chunks) {
          const st = brain.run(1);
          done += 1;
          const r = st ? await brain.read(st) : null;
          if (!r) { await brain.done(); continue; }
          let all = 0, w = 0;
          for (let i = 0; i < meta.n; i++) if (r.counts[i]) { tot[i] += r.counts[i]; all += r.counts[i]; }
          for (const i of walk) w += r.counts[i];
          if (w) { walkN += w; if (walkFirst === null) walkFirst = Math.round(done * CH); }
          if (runaway === null && all / (CH / 1000) > 100000) runaway = Math.round(done * CH);
        }
        for (const [k, g] of Object.entries(ro)) sum[k] = (sum[k] || 0) + g.idx.reduce((a, i) => a + tot[i], 0) / g.idx.length / (done * CH / 1000);
        runs.push({ seed, walkSpikes: walkN, walkFirstMs: walkFirst, over100kAtMs: runaway });
      }
      const hz = {};
      for (const [k, v] of Object.entries(sum)) { const m = v / 4; if (m >= 0.5) hz[k] = +m.toFixed(1); }
      out.push({ id: x.id, meanHz: hz, runs });
    }
    brain.destroy();
    return out;
  });
  for (const r of rows) console.log(JSON.stringify(r));
} finally {
  await browser.close();
}
