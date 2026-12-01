// Screenshot QA: serves web/ and captures every view at three sizes into qa/out/ for review at full size.
// Needs Playwright (not a runtime dependency):  npm i -D playwright && npx playwright install chromium
// Run: npm run qa            (headful Chrome with the GPU: WebGL renders properly; headless software GL is too slow)
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const OUT = path.join(ROOT, 'qa', 'out');
const PORT = 8799;
const SIZES = [[1920, 1080], [1366, 768], [390, 844]];
const SETUPS = ['walk-plugged/senses-plugged', 'walk-cut/senses-plugged', 'walk-plugged/senses-cut', 'walk-cut/senses-cut'];

let chromium;
try { ({ chromium } = await import('playwright')); } catch (e) {
  console.error('Playwright is not installed: npm i -D playwright && npx playwright install chromium');
  process.exit(2);
}
fs.mkdirSync(OUT, { recursive: true });
const server = spawn(process.execPath, [path.join(ROOT, 'tools', 'serve.mjs'), String(PORT)], { stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 800));
const base = `http://localhost:${PORT}/`;
const browser = await chromium.launch({ headless: false, args: ['--ignore-gpu-blocklist'] });
const problems = [];
try {
  for (const [w, h] of SIZES) {
    const page = await browser.newPage({ viewport: { width: w, height: h } });
    page.on('pageerror', (e) => problems.push(`${w}x${h} pageerror: ${e.message}`));
    page.on('response', (r) => { if (r.status() >= 400) problems.push(`${w}x${h} HTTP ${r.status()} ${r.url()}`); });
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
    for (const v of ['evidence', 'how']) {
      await page.goto(`${base}#${v}`);
      await page.waitForTimeout(2500);
      await shot(v);
    }
    await page.close();
  }
} finally {
  await browser.close();
  server.kill();
}
console.log(`screenshots in ${path.relative(ROOT, OUT)}${problems.length ? `\nproblems:\n  ${problems.join('\n  ')}` : ''}`);
