// The Operating table's eight experiment cards, measured on the live engine: 4 seeds each, 1 s runs (1.5 s with the
// stripes, 2 s for bitter). Two more rows back claims made elsewhere: the stripes alone on scrambled wiring, and what
// outlives the stripes (2 to 6 s). Each row prints the read-out rates, the walking neurons' spikes and first spike, and
// when network activity first passes 100,000 spikes/s (the bitter runaway). Every number on the cards comes from this.
// Needs Playwright with WebGPU (npm i -D playwright, or PLAYWRIGHT_PATH). Run: npm run cards
//   env: BASE (default: the live site); CARDS=id,id to measure only those rows (rows print as they finish);
//        OUT=engine/live_cards.jsonl also writes the rows there (the committed copy every card number is checked against)
import fs from 'node:fs';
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
  // each row prints as soon as it is measured (a long run that is stopped keeps what it has)
  const OUT = process.env.OUT || '';
  if (OUT) fs.writeFileSync(OUT, '');
  page.on('console', (m) => {
    if (!m.text().startsWith('ROW ')) return;
    const row = m.text().slice(4);
    console.log(row);
    if (OUT) fs.appendFileSync(OUT, row + '\n');
  });
  const ONLY = (process.env.CARDS || '').split(',').filter(Boolean);   // e.g. CARDS=stripes,stripes-after
  await page.goto(BASE + '#evidence');
  await page.evaluate(async (ONLY) => {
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
      // not a card's run: what outlives the stripes (the note under the read-outs, the stripes card). 6 s, read back every
      // 60 chunks; the window is 2 to 6 s, from a second after the 1 s of stripes ends
      { id: 'stripes-after', on: {}, stripes: true, ms: 6000, batch: 60, window: [2000, 6000] },
    ];
    const CH = 1.8;
    for (const x of EXPS.filter((e) => !ONLY.length || ONLY.includes(e.id))) {
      const ms = x.ms || (x.id === 'bitter' ? 2000 : x.stripes ? 1500 : 1000), chunks = Math.round(ms / CH), step = x.batch || 1;
      const sum = {}, runs = [];
      for (const seed of [1, 2, 3, 4]) {
        brain.scramble(x.scramble ? 0x5eed0001 : null);   // the shuffle the experiment button gives visitors (table.js)
        brain.snip('danger_gf', danger, meta.silence.GF.idx, !!x.snip);
        for (const k of Object.keys(meta.silence)) brain.setSilenced(k, (x.silence || []).includes(k));
        brain.reset(); brain.setSeed(seed);
        for (const k of Object.keys(meta.electrodes)) brain.setElectrode(k, x.on[k] || 0);
        if (x.stripes) brain.setStripes(true);
        const tot = new Float64Array(meta.n);
        let done = 0, walkN = 0, walkFirst = null, runaway = null, winWalk = 0, winAll = 0, winMs = 0;
        while (done < chunks) {
          const k = Math.min(step, chunks - done);
          const st = brain.run(k);
          done += k;
          const r = st ? await brain.read(st) : null;
          if (!r) { await brain.done(); continue; }
          let all = 0, w = 0;
          for (let i = 0; i < meta.n; i++) if (r.counts[i]) { tot[i] += r.counts[i]; all += r.counts[i]; }
          for (const i of walk) w += r.counts[i];
          if (w) { walkN += w; if (walkFirst === null) walkFirst = Math.round(done * CH); }
          if (runaway === null && all / (k * CH / 1000) > 100000) runaway = Math.round(done * CH);
          if (x.window && done * CH > x.window[0] && done * CH <= x.window[1]) { winWalk += w; winAll += all; winMs += k * CH; }
        }
        for (const [k, g] of Object.entries(ro)) sum[k] = (sum[k] || 0) + g.idx.reduce((a, i) => a + tot[i], 0) / g.idx.length / (done * CH / 1000);
        const win = x.window && winMs ? { windowMs: x.window, walkHz: +(winWalk / walk.length / (winMs / 1000)).toFixed(1), spikesPerS: Math.round(winAll / (winMs / 1000)) } : {};
        runs.push({ seed, walkSpikes: walkN, walkFirstMs: walkFirst, over100kAtMs: runaway, ...win });
      }
      const hz = {};
      for (const [k, v] of Object.entries(sum)) { const m = v / 4; if (m >= 0.5) hz[k] = +m.toFixed(1); }
      console.log('ROW ' + JSON.stringify({ id: x.id, meanHz: hz, runs }));
    }
    brain.destroy();
  }, ONLY);
} finally {
  await browser.close();
}
