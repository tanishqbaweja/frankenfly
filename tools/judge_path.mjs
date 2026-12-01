// The whole judge path (spec 9.5), the way the end cards lead it, on a 1366x768 laptop screen:
//   landing -> Reanimate -> Next x3 (SENSES cut, WALK cut, scrambled) -> the live brain (assemble) -> the stripes ->
//   "Play the stripes again". Prints when each step happened; any page error fails it.
// Needs Playwright (not a runtime dependency): npm i -D playwright, or point PLAYWRIGHT_PATH at an installed package.
// Run: npm run judge      env: BASE (default: the live site)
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
let failed = false;
try {
  const p = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const errors = [];
  p.on('pageerror', (e) => errors.push(e.message));
  p.on('console', (m) => { if (m.type() === 'error') errors.push(m.text().slice(0, 160)); });
  const steps = [];
  const t0 = Date.now();
  const mark = (step, extra = {}) => steps.push({ step, at_s: +((Date.now() - t0) / 1000).toFixed(1), ...extra });
  const playing = () => p.waitForFunction(() => document.getElementById('loading').hidden && !document.getElementById('arena').hidden, null, { timeout: 120000 });
  const endCard = () => p.waitForFunction(() => !document.getElementById('endCard').hidden, null, { timeout: 120000 });

  await p.goto(BASE);
  await p.waitForFunction(() => document.getElementById('reanimateIntro').offsetParent !== null);
  mark('landing');
  await p.waitForTimeout(4000);                                   // the visitor reads the intro
  await p.click('#reanimateIntro'); await playing(); mark('run 1 playing');
  for (let i = 2; i <= 4; i++) {
    await endCard(); mark(`end card ${i - 1}`, { next: await p.textContent('#endNext') });
    await p.click('#endNext'); await p.waitForTimeout(500); await playing();
    mark(`run ${i} playing`, { run: await p.textContent('#runLabel') });
  }
  await endCard(); mark('end card 4', { next: await p.textContent('#endNext') });
  await p.click('#endNext');
  await p.waitForFunction(() => location.hash.startsWith('#table'), null, { timeout: 10000 });
  await p.waitForTimeout(1500);
  if (await p.$eval('#assemble', (b) => b.disabled)) {
    mark('table gate: no WebGPU here, the recording plays');
  } else {
    await p.click('#assemble');
    await p.waitForFunction(() => !document.getElementById('tableLive').classList.contains('assembling'), null, { timeout: 240000 });
    mark('assembled', { experiment: await p.evaluate(() => document.querySelector('#expGrid .exp.active')?.dataset.id) });
    await p.waitForFunction(() => !document.getElementById('stripesAgain').hidden, null, { timeout: 30000 });
    mark('stripes over, replay offered');
    await p.click('#stripesAgainBtn'); await p.waitForTimeout(3000);
    mark('stripes replayed', { stats: (await p.textContent('#tstats')).replace(/\s+/g, ' ') });
    // the escape screen after the Lab: a hidden Lab that keeps drawing once made this take 17 minutes instead of 20 s
    await p.waitForSelector('#scrPick .scr-card[data-id="escape"]:not([disabled])', { timeout: 120000 });
    await p.click('#scrPick .scr-card[data-id="escape"]');
    await p.waitForFunction(() => /^(Done|Stopped|The screen)/.test(document.getElementById('scrMsg').textContent), null, { timeout: 180000 });
    const scr = await p.textContent('#scrMsg');
    mark('escape screen', { result: scr });
    const s = +((scr.match(/in (\d+) s/) || [])[1] || 999);
    if (s > 60) errors.push(`the escape screen took ${s} s after the Lab (expected about 20)`);
  }
  failed = errors.length > 0;
  console.log(JSON.stringify({ steps, errors }, null, 1));
} catch (e) {
  failed = true;
  console.error('FAILED', e.message);
} finally {
  await browser.close();
}
process.exit(failed ? 1 : 0);
