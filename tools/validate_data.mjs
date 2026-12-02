// Validates web/data against engine/runs. Run: node tools/validate_data.mjs
// 1. setups.json: schema, 4 setups x 2 brains, every run's files present.
// 2. Every run's neuro.json: spike arrays sorted and inside [t0, t1], windows well-formed.
// 3. Every scoreboard k/n recomputed here, independently of tools/export_data.py, from the per-fly records in the run
//    summaries, and compared with setups.json (design.md property P4).
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DATA = path.join(ROOT, 'web', 'data');
const RUNS = path.join(ROOT, 'engine', 'runs');
const SETUP_SOURCE = {
  'walk-plugged_senses-plugged': ['run1', null],
  'walk-cut_senses-plugged': ['run2', 'A'],
  'walk-plugged_senses-cut': ['run3', 'F'],
  'walk-cut_senses-cut': ['run3', 'E'],
};

const gz = (p) => JSON.parse(zlib.gunzipSync(fs.readFileSync(p)).toString('utf8'));
const kn = (k, n) => ({ k, n });
const count = (xs, f) => xs.filter(f).length;

export async function loadSetups() {
  return JSON.parse(fs.readFileSync(path.join(DATA, 'setups.json'), 'utf8'));
}

function recompute(run, arm, summary) {
  const out = {};
  for (const brain of ['real', 'scrambled']) {
    const rs = summary.runs.filter((r) => r.wiring === brain && (arm === null || r.arm === arm));
    const R = {};
    if (run === 'run1') {
      const en = rs.flatMap((r) => r.enemies).filter((e) => e.triggered);
      const coins = rs.flatMap((r) => r.coins).filter((c) => c.eaten);
      R.flag = kn(count(rs, (r) => r.finished), rs.length);
      R.tongue = kn(count(coins, (c) => (c.mn9_l_spikes || 0) > 0), coins.length);
      R.escape = kn(count(en, (e) => e.gf_lead_ms !== null && e.gf_lead_ms !== undefined && e.gf_lead_ms > 0), en.length);
      R.cleared = kn(count(en, (e) => e.dodged), en.length);
      R.walk_started = null; R.coin_stop = null;
    } else if (run === 'run2') {
      const touched = rs.flatMap((r) => r.coins).filter((c) => c.touched);
      const en = rs.flatMap((r) => r.enemies).filter((e) => e.triggered);
      R.walk_started = kn(count(rs, (r) => r.walk_start_ms !== null && r.walk_start_ms !== undefined), rs.length);
      R.flag = kn(count(rs, (r) => r.finished), rs.length);
      R.coin_stop = touched.length ? kn(count(touched, (c) => c.stopped), touched.length) : null;
      R.tongue = touched.length ? kn(count(touched, (c) => (c.mn9_l_spikes_sugar_on || 0) > 0), touched.length) : null;
      R.escape = en.length ? kn(count(en, (e) => e.gf_before_contact), en.length) : null;
      R.cleared = en.length ? kn(count(en, (e) => e.dodged), en.length) : null;
    } else {
      const walkCut = arm === 'E';
      const tasted = rs.flatMap((r) => r.coins).filter((c) => c.tasted);
      const mouth = tasted.filter((c) => c.mouthpart_coin);
      const en = rs.flatMap((r) => r.enemies).filter((e) => e.triggered && e.in_run && e.reached);
      R.walk_started = walkCut ? kn(count(rs, (r) => r.walk_start_ms !== null && r.walk_start_ms !== undefined), rs.length) : null;
      R.flag = kn(count(rs, (r) => r.finished), rs.length);
      R.coin_stop = walkCut && tasted.length ? kn(count(tasted, (c) => c.stopped), tasted.length) : null;
      R.tongue = mouth.length ? kn(count(mouth, (c) => c.mn9_fired), mouth.length) : null;
      R.escape = en.length ? kn(count(en, (e) => e.cls === 'warned'), en.length) : null;
      R.cleared = en.length ? kn(count(en, (e) => e.clear && e.cls === 'warned'), en.length) : null;
      R.luck = en.length ? kn(count(en, (e) => e.clear && e.cls !== 'warned'), en.length) : null;
    }
    out[brain] = R;
  }
  return out;
}

export async function recomputeAll() {
  const cache = {};
  const out = {};
  for (const [id, [run, arm]] of Object.entries(SETUP_SOURCE)) {
    cache[run] = cache[run] || gz(path.join(RUNS, run, 'summary.json.gz'));
    out[id] = recompute(run, arm, cache[run]);
  }
  return out;
}

function checkSorted(name, arr, t0, t1, errs) {
  for (let i = 0; i < arr.length; i++) {
    if (i && arr[i] < arr[i - 1]) { errs.push(`${name}: not sorted at ${i}`); return; }
    if (arr[i] < t0 - 1e-9 || arr[i] > t1 + 1e-6) { errs.push(`${name}: ${arr[i]} outside [${t0}, ${t1}]`); return; }
  }
}

export async function validate() {
  const errs = [];
  const setups = await loadSetups();
  if (setups.version !== 1) errs.push('setups.json: version');
  if (setups.setups.length !== 4) errs.push(`setups.json: ${setups.setups.length} setups, expected 4`);
  const combos = new Set(setups.setups.map((s) => `${s.walk}/${s.senses}`));
  for (const c of ['plugged/plugged', 'cut/plugged', 'plugged/cut', 'cut/cut']) if (!combos.has(c)) errs.push(`missing setup ${c}`);
  for (const s of setups.setups) {
    for (const brain of ['real', 'scrambled']) {
      const run = s.runs[brain];
      if (!run) { errs.push(`${s.id}: no ${brain} run`); continue; }
      for (const f of ['rec.json', 'level.json', 'neuro.json']) {
        if (!fs.existsSync(path.join(DATA, run.dir, f))) errs.push(`${run.id}: missing ${f}`);
      }
      const neuro = JSON.parse(fs.readFileSync(path.join(DATA, run.dir, 'neuro.json'), 'utf8'));
      for (const [ch, arr] of Object.entries(neuro.channels)) checkSorted(`${run.id} ${ch}`, arr, neuro.t0, neuro.t1, errs);
      for (const [k, wins] of Object.entries(neuro.inputs || {})) for (const [a, b] of wins) if (!(b >= a)) errs.push(`${run.id} ${k}: bad window [${a}, ${b}]`);
    }
    for (const row of s.rows) {
      if (!['fly', 'ours', 'both', 'luck'].includes(row.owner)) errs.push(`${s.id} ${row.key}: owner ${row.owner}`);
      for (const b of ['real', 'scrambled']) {
        const v = row[b];
        if (v !== null && !(Number.isInteger(v.k) && Number.isInteger(v.n) && v.k >= 0 && v.k <= v.n)) errs.push(`${s.id} ${row.key} ${b}: bad k/n`);
        if (v === null && !row[`why_${b}`]) errs.push(`${s.id} ${row.key} ${b}: no value and no reason`);
      }
    }
  }
  const rec = await recomputeAll();
  let checked = 0, counts = 0;
  for (const s of setups.setups) {
    for (const row of s.rows) {
      for (const b of ['real', 'scrambled']) {
        const want = rec[s.id][b][row.key];
        if (want === undefined) continue;
        checked++;
        if (want && typeof want === 'object' && Number.isInteger(want.k)) counts++;   // a k/n count; the rest do not apply
        if (JSON.stringify(want) !== JSON.stringify(row[b])) errs.push(`${s.id} ${b} ${row.key}: setups.json ${JSON.stringify(row[b])} vs recomputed ${JSON.stringify(want)}`);
      }
    }
  }
  return { errs, checked, counts };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { errs, checked, counts } = await validate();
  if (errs.length) {
    console.error(`validate_data: ${errs.length} problem(s)`);
    for (const e of errs) console.error('  - ' + e);
    process.exit(1);
  }
  console.log(`validate_data: OK (4 setups x 2 brains, files present, spikes sorted, ${counts} scoreboard counts recomputed and equal, and the other ${checked - counts} entries, which do not apply, agree)`);
}
