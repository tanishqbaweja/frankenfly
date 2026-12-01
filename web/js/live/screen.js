// The silencing screen: rerun one experiment with each of a read-out neuron's strongest input types silenced, one cell
// type at a time (Shiu et al.'s silencing: the cells still fire, but their spikes reach no one), and rank what each
// does to the read-out. It runs on the visitor's GPU (engine.js) as fast as the GPU allows.

export const SCREENS = [
  { id: 'escape', title: "The escape's backup route", target: ['GF_R'], targetLabel: 'right escape neuron', colour: '#ef7462',
    stim: { on: { danger_L: 8 }, snip: true }, ms: 500, top: 40,
    what: 'Looming on the left with every direct danger-to-escape connection snipped. The right escape neuron still fires, through longer routes. Which cells carry it?' },
  { id: 'tongue', title: 'What the tongue neuron needs', target: ['MN9_L'], targetLabel: 'tongue neuron', colour: '#f6c34e',
    stim: { on: { sugar_mouth: 200 } }, ms: 500, top: 30,
    what: 'Sugar on the mouthparts at 200 Hz drives the tongue neuron. Which cells does that run through?' },
  { id: 'walk', title: 'What switches on walking', target: ['DNg100_L', 'DNg100_R'], targetLabel: 'walking neurons', colour: '#7fd59b',
    stim: { on: {}, stripes: true }, ms: 800, top: 30,
    what: 'The moving stripes switch on the walking neurons. Which cells carry the motion to them?' },
];
export const SEEDS = [31, 32];
const CHUNK_MS = 1.8;

/** The cell types with the most excitatory synapses onto the target neurons, from the real wiring. code: Uint16Array
 * per neuron (type number + 1). Returns [{ ty, name, syn, cells }], strongest first. */
export function candidates(brain, code, names, targets, top) {
  const rp = brain.rowptrCPU, ed = brain.edgesCPU, n = brain.n;
  const T = new Set(targets);
  const syn = new Map();
  for (let i = 0; i < n; i++) {
    const ty = code[i];
    if (!ty) continue;
    for (let e = rp[i]; e < rp[i + 1]; e++) if (T.has(ed[e] & 0x3ffff)) syn.set(ty, (syn.get(ty) || 0) + ((ed[e] >>> 18) - 8192));
  }
  const list = [...syn.entries()].filter(([, c]) => c > 0).sort((a, b) => b[1] - a[1]).slice(0, top);
  const members = new Map(list.map(([ty]) => [ty, []]));
  for (let i = 0; i < n; i++) { const m = members.get(code[i]); if (m) m.push(i); }
  return list.map(([ty, s]) => ({ ty, name: names[ty - 1], syn: s, cells: members.get(ty) }));
}

/** A screen's wiring, once per screen (one 100 MB upload): the real wiring plus its snip, nothing disconnected. */
export function setWiring(brain, meta, screen) {
  const danger = [...meta.electrodes.danger_L.idx, ...meta.electrodes.danger_R.idx];
  brain.scrambleSeed = null;
  const cut = brain.snip('danger_gf', danger, meta.silence.GF.idx, !!screen.stim.snip);
  for (const k of Object.keys(meta.silence)) if (brain.silenced.has(k)) brain.setSilenced(k, false);
  // a screen on the visitor's own pick may keep their "any cell type" drive as part of its input
  if (screen.stim.custom) brain.setCustom(screen.stim.custom.idx, screen.stim.custom.hz); else brain.setCustom([], 0);
  return cut;
}

/** A fresh start in a screen's condition (after setWiring): its input, with these cells silenced. */
export function setCondition(brain, meta, screen, silenceCells = []) {
  brain.setSilencedCells(silenceCells);
  brain.reset();
  for (const k of Object.keys(brain.electrodes)) brain.setElectrode(k, screen.stim.on[k] || 0);
  if (screen.stim.stripes) brain.setStripes(true);
}

/** Run the screen: a baseline, then every candidate silenced, SEEDS.length runs each. onResult(row) after each. */
export async function runScreen(brain, meta, screen, cands, { onResult, onBaseline, onCounts, aborted }) {
  const tg = screen.targetIdx || screen.target.flatMap((k) => meta.readouts[k].idx);   // a read-out, or any cell type's cells
  const chunks = Math.round(screen.ms / CHUNK_MS);
  const trial = async (cells, seed) => {
    setCondition(brain, meta, screen, cells);
    brain.setSeed(seed);
    let left = chunks, spikes = 0;
    const take = (r) => { for (const i of tg) spikes += r.counts[i]; if (onCounts) onCounts(r.counts); };
    while (left > 0) {
      const k = Math.min(60, left);
      const st = brain.run(k);
      left -= k;
      if (st) take(await brain.read(st)); else await brain.done();
    }
    const st = brain.run(0);
    if (st) take(await brain.read(st));
    return spikes / tg.length / (chunks * CHUNK_MS / 1000);
  };
  const mean = async (cells) => { let s = 0; for (const seed of SEEDS) s += await trial(cells, seed); return s / SEEDS.length; };
  setWiring(brain, meta, screen);
  const base = await mean([]);
  onBaseline(base);
  const inputCells = new Set([...Object.keys(screen.stim.on).flatMap((k) => meta.electrodes[k].idx),
    ...(screen.stim.stripes && meta.stripes ? meta.stripes.idx : []), ...(screen.stim.custom ? screen.stim.custom.idx : [])]);
  const tset = new Set(tg);
  for (const c of cands) {
    if (aborted()) return base;
    const hz = await mean(c.cells);
    onResult({ ...c, hz, input: c.cells.some((i) => inputCells.has(i)), self: c.cells.some((i) => tset.has(i)) });
  }
  return base;
}
