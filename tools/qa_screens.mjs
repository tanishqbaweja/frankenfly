// Screenshot QA: serves web/ and captures every view at three sizes into qa/out/ for review at full size.
// Needs Playwright (not a runtime dependency):  npm i -D playwright && npx playwright install chromium
//   or point PLAYWRIGHT_PATH at an installed playwright package folder.
// Run: npm run qa            (headful Chrome with the GPU: WebGL and WebGPU render properly; headless is too slow)
// Covers: the Lab (landing + the 4 setups replaying), the tour, the Operating table gate, Evidence, How it works, and
// the live Operating table (assembled once, an experiment and the escape screen, at each size).
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const OUT = path.join(ROOT, 'qa', 'out');
const PORT = 8799;
const SIZES = [[1920, 1080], [1366, 768], [390, 844]];
const SETUPS = ['walk-plugged/senses-plugged', 'walk-cut/senses-plugged', 'walk-plugged/senses-cut', 'walk-cut/senses-cut'];

let chromium;
try {
  const spec = process.env.PLAYWRIGHT_PATH ? pathToFileURL(path.join(process.env.PLAYWRIGHT_PATH, 'index.mjs')).href : 'playwright';
  ({ chromium } = await import(spec));
} catch (e) {
  console.error('Playwright is not installed: npm i -D playwright && npx playwright install chromium (or set PLAYWRIGHT_PATH)');
  process.exit(2);
}
fs.mkdirSync(OUT, { recursive: true });
const server = spawn(process.execPath, [path.join(ROOT, 'tools', 'serve.mjs'), String(PORT)], { stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 800));
const base = `http://localhost:${PORT}/`;
const browser = await chromium.launch({ headless: false, args: ['--ignore-gpu-blocklist', '--enable-unsafe-webgpu'] });
const problems = [];
const watch = (page, tag) => {
  page.on('pageerror', (e) => problems.push(`${tag} pageerror: ${e.message}`));
  page.on('response', (r) => { if (r.status() >= 400) problems.push(`${tag} HTTP ${r.status()} ${r.url()}`); });
};
try {
  for (const [w, h] of SIZES) {
    const page = await browser.newPage({ viewport: { width: w, height: h } });
    watch(page, `${w}x${h}`);
    const shot = (name) => page.screenshot({ path: path.join(OUT, `${w}x${h}_${name}.png`), fullPage: true });
    await page.goto(base + '#lab');
    await page.waitForTimeout(4000);
    await shot('lab_landing');
    for (const s of SETUPS) {
      await page.goto(`${base}#lab/brain-real/${s}`);
      await page.waitForTimeout(2500);
      await page.click('#reanimate');
      await page.waitForFunction(() => document.getElementById('loading').hidden, null, { timeout: 90000 });
      await page.waitForTimeout(6000);
      await shot(`lab_${s.replace('/', '_')}`);
    }
    for (const v of ['tour', 'table', 'evidence', 'how']) {
      await page.goto(`${base}#${v}`);
      await page.waitForTimeout(2500);
      await shot(v === 'table' ? 'table_gate' : v);
    }
    await page.close();
  }
  // the live table: assemble once (about 40 MB), then each size by resizing the same page
  const page = await browser.newPage({ viewport: { width: SIZES[0][0], height: SIZES[0][1] } });
  watch(page, 'live');
  await page.goto(base + '#table/both');
  await page.waitForTimeout(1500);
  if (await page.$eval('#assemble', (b) => b.disabled)) {
    problems.push('live: no WebGPU in this browser, the live table was not captured');
  } else {
    await page.click('#assemble');
    await page.waitForFunction(() => !document.getElementById('tableLive').classList.contains('assembling'), null, { timeout: 240000 });
    await page.waitForTimeout(6000);
    for (const [w, h] of SIZES) {
      await page.setViewportSize({ width: w, height: h });
      await page.waitForTimeout(1500);
      await page.screenshot({ path: path.join(OUT, `${w}x${h}_table_live.png`), fullPage: true });
    }
    await page.setViewportSize({ width: SIZES[1][0], height: SIZES[1][1] });
    await page.evaluate(() => { location.hash = '#table/screen-escape'; });
    await page.waitForFunction(() => /^Done/.test(document.getElementById('scrMsg').textContent), null, { timeout: 300000 });
    await page.evaluate(() => document.getElementById('tscreen').scrollIntoView({ block: 'start' }));
    await page.waitForTimeout(800);
    await page.screenshot({ path: path.join(OUT, `${SIZES[1][0]}x${SIZES[1][1]}_table_screen.png`) });
  }
  await page.close();
} finally {
  await browser.close();
  server.kill();
}
console.log(`screenshots in ${path.relative(ROOT, OUT)}${problems.length ? `\nproblems:\n  ${problems.join('\n  ')}` : ''}`);
