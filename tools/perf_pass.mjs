// Performance pass (spec 7.3): a first visit with a cold cache on a throttled connection, then frame times.
//   load:   intro + Reanimate visible, brain jar drawn (R1.1: 4 s), Reanimate -> playing (R1.2: 5 s)
//   frames: the Lab replay and the Operating table (live, the "both" experiment), median and 95th percentile
// Needs Playwright (not a runtime dependency): npm i -D playwright, or point PLAYWRIGHT_PATH at an installed package.
// Run: npm run perf      env: BASE (default: the live site), MBPS (default 20), READ (ms on the intro before
//                        Reanimate, default 6000: the visitor reads first, and the page warms the replay's files)
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const BASE = process.env.BASE || 'https://tanishqbaweja.github.io/frankenfly/';
const MBPS = Number(process.env.MBPS || 20);
const READ = Number(process.env.READ ?? 6000);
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
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Network.enable');
  await cdp.send('Network.emulateNetworkConditions', { offline: false, latency: 40, downloadThroughput: MBPS * 125000, uploadThroughput: 5 * 125000 });
  const reqs = new Map();
  let bytes = 0;
  cdp.on('Network.responseReceived', (e) => { reqs.set(e.requestId, { url: e.response.url }); });
  cdp.on('Network.loadingFinished', (e) => { bytes += e.encodedDataLength; const r = reqs.get(e.requestId); if (r) r.done = Date.now(); });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const sec = (t) => +((Date.now() - t) / 1000).toFixed(2);

  const t0 = Date.now();
  await page.goto(BASE, { waitUntil: 'commit' });
  await page.waitForFunction(() => { const b = document.getElementById('reanimateIntro'); return b && b.offsetParent !== null; }, null, { timeout: 60000 });
  const intro = sec(t0);
  const packs = ['somata.brp', 'shells.brp', 'readouts.brp'];
  while (!packs.every((p) => [...reqs.values()].some((r) => r.url.endsWith(p) && r.done)) && Date.now() - t0 < 60000) await page.waitForTimeout(50);
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const jar = sec(t0);
  const landingMB = +(bytes / 1e6).toFixed(2);

  if (READ > 0) await page.waitForTimeout(READ);
  bytes = 0;
  const t1 = Date.now();
  await page.click('#reanimateIntro');
  await page.waitForFunction(() => document.getElementById('loading').hidden && !document.getElementById('arena').hidden, null, { timeout: 120000 });
  const play = sec(t1);
  const runMB = +(bytes / 1e6).toFixed(2);

  await cdp.send('Network.emulateNetworkConditions', { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 });
  const frames = (ms) => page.evaluate((ms) => new Promise((res) => {
    const d = []; let last = performance.now(); const end = last + ms;
    const f = (t) => { d.push(t - last); last = t; if (t < end) requestAnimationFrame(f); else { d.sort((a, b) => a - b); res({ median_ms: +d[d.length >> 1].toFixed(1), p95_ms: +d[Math.floor(d.length * 0.95)].toFixed(1) }); } };
    requestAnimationFrame(f);
  }), ms);
  await page.waitForTimeout(1500);
  const labFrames = await frames(5000);
  await page.goto(BASE + '#table/both');
  await page.waitForTimeout(1500);
  let tableFrames = 'no WebGPU here';
  if (!(await page.$eval('#assemble', (b) => b.disabled))) {
    await page.click('#assemble');
    await page.waitForFunction(() => !document.getElementById('tableLive').classList.contains('assembling'), null, { timeout: 240000 });
    await page.waitForTimeout(3000);
    tableFrames = await frames(5000);
  }
  console.log(JSON.stringify({
    connection: `${MBPS} Mbps, 40 ms, cold cache`, read_before_reanimate_ms: READ,
    load_s: { intro_and_reanimate: intro, brain_jar_drawn: jar, reanimate_to_playing: play },
    download_MB: { landing: landingMB, after_reanimate: runMB },
    frames: { lab_replay: labFrames, live_table: tableFrames }, errors,
  }, null, 1));
} finally {
  await browser.close();
}
