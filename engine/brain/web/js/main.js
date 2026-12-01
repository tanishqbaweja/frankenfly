// Brain renderer page: builds one take from its spec (takes/<id>.json) and draws any frame with window.renderAt(t).
// Contract (as project/mograph2): window.ready (Promise), window.renderAt(t) (synchronous, depends on t only),
// window.SCENE_INFO, window.trackAt(t) (screen positions of the take's named points, for the graphics kit).
// URL: brain.html?take=takes/A2.json [&w=1920&h=1080&ss=2&assets=../assets/&t=2.5&alpha=0|1&preview=1]
import * as THREE from 'three';
import { loadBRP } from './brp.js';
import { env, lin, TimeMap, CameraRig, clamp, smoothstep, hash01 } from './util.js';
import { Run, somaFlash } from './activity.js';
import { COMMON, ShellLayer, FibreLayer, SomaLayer, MeshNeuron, SynapseLayer } from './layers.js';
import { Post } from './post.js';
import { WireLayer, GraphLayer, Overlay } from './extras.js';

const Q = new URLSearchParams(location.search);
const W = +(Q.get('w') || 1920), H = +(Q.get('h') || 1080);
const ASSETS = Q.get('assets') || '../assets/';
// the semantic colours (project/mograph2/DESIGN.md, direction B = the replay HUD's row colours)
export const COL = { go: '#7FD59B', stop: '#C49AF2', jump: '#EF7462', tongue: '#F6C34E', input: '#7BC7EC', map: '#93A2B5',
  white: '#EEF2F6', warm: '#F3E6D2', ink3: '#6E7987', signal: '#8CCBF2',
  // fix round 1: an idle read-out neuron (neutral grey, the kit's unlit cap) and the pre-controller "lit" tone (a warm
  // white: before the four buttons are introduced at 2:41.8 no read-out neuron wears a button colour)
  idle: '#A9B1BC', lit: '#F5EADB', pearl: '#EED9BE' };
const C_EM = [385, 295, 570];          // the world origin in EM um (about the middle of the whole CNS)
const toWorldM = new THREE.Matrix4().set(1, 0, 0, -C_EM[0], 0, -1, 0, C_EM[1], 0, 0, -1, C_EM[2], 0, 0, 0, 1);
const toWorld = (p) => new THREE.Vector3(p[0] - C_EM[0], -(p[1] - C_EM[1]), -(p[2] - C_EM[2]));
const planeToWorld = (pl) => { // EM plane [nx, ny, nz, d] (n.p + d > 0 visible) -> world Vector4
  const n = [pl[0], -pl[1], -pl[2]];
  return new THREE.Vector4(n[0], n[1], n[2], pl[3] + pl[0] * C_EM[0] + pl[1] * C_EM[1] + pl[2] * C_EM[2]);
};
const toEm = (v) => [v.x + C_EM[0], C_EM[1] - v.y, C_EM[2] - v.z];
const colv = (c, mul = 1) => (Array.isArray(c) ? new THREE.Color(c[0], c[1], c[2]).multiplyScalar(mul) : lin(COL[c] || c, mul));

let take, SS, renderer, scene, camera, post, rig, tm, runs = {}, L = {}, named = {}, meshes = [], fibStyle = null, info = {};
let structGain = 1;
let POSTCAL = false;          // true once the exposure calibration is done (regionsPost gains apply from then on)
let wires = [], graph = null, overlay = null;
const ages = [];

async function boot() {
  const tp = Q.get('take');
  take = await (await fetch(tp)).json();
  SS = +(Q.get('ss') || take.ss || 2);
  const alpha = Q.has('alpha') ? Q.get('alpha') === '1' : !!take.alpha;
  take.alpha = alpha;
  const canvas = document.createElement('canvas');
  document.body.appendChild(canvas);
  renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: true,
    powerPreference: 'high-performance' });
  renderer.setPixelRatio(1);
  renderer.setSize(W, H, false);
  canvas.style.width = W + 'px'; canvas.style.height = H + 'px';
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.sortObjects = true;
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(30, W / H, 1, 5000);
  post = new Post(renderer, W, H, SS, { msaa: take.msaa !== false });
  const need = take.packs || {};
  const jobs = [];
  const get = (k, f) => jobs.push(loadBRP(ASSETS + f).then((p) => { L[k] = p; }));
  if (need.shells !== false) get('shellsPack', 'shells.brp');
  if (need.wire) get('wirePack', 'shells_wire.brp');
  if (need.fibres !== false) get('fibresPack', 'fibres.brp');
  if (need.somata !== false) get('somataPack', 'somata.brp');
  for (const m of new Set((take.meshes || []).map((x) => x.pack || 'key'))) get('mesh_' + m, m === 'key' ? (Q.get('mk') || 'meshes_key.brp') : 'mesh_full_' + m + '.brp');
  const runNames = new Set();
  if (take.time && take.time.run) runNames.add(take.time.run);
  for (const s of take.split || []) if (s.run) runNames.add(s.run);
  for (const r of runNames) jobs.push(loadBRP(ASSETS + 'spikes_' + r + '.brp').then((p) => { runs[r] = new Run(p); }));
  if (need.data !== false) jobs.push(fetch(ASSETS + 'data.json').then((r) => r.json()).then((d) => { L.data = d; }));
  await Promise.all(jobs);
  build();
  info = { name: take.id, duration: take.dur, fps: take.fps || 60, W, H, ss: SS, msaa: post.samples, alpha };
}

function build() {
  const D = L.data || {};
  named.cns = [...C_EM];
  if (L.shellsPack) {
    L.shells = new ShellLayer(L.shellsPack, toWorldM);
    scene.add(L.shells.group);
    for (const p of L.shellsPack.meta.parts) named['shell.' + p.name] = p.bbox[0].map((v, i) => 0.5 * (v + p.bbox[1][i]));
    const bb = L.shellsPack.meta.parts.filter((p) => ['CB', 'OL_L', 'OL_R'].includes(p.name));
    if (bb.length) {
      const lo = [0, 1, 2].map((i) => Math.min(...bb.map((p) => p.bbox[0][i]))), hi = [0, 1, 2].map((i) => Math.max(...bb.map((p) => p.bbox[1][i])));
      named.brain = lo.map((v, i) => 0.5 * (v + hi[i]));
    }
  }
  if (L.wirePack && L.shells) L.shells.addWire(L.wirePack, toWorldM);
  if (L.fibresPack) { L.fib = new FibreLayer(L.fibresPack, toWorldM); scene.add(L.fib.mesh); }
  if (L.somataPack) { L.soma = new SomaLayer(L.somataPack, toWorldM); scene.add(L.soma.points); }
  for (const ms of take.meshes || []) {
    const pk = L['mesh_' + (ms.pack || 'key')];
    const i = pk.meta.neurons.findIndex((n) => n.label === ms.label || String(n.bodyId) === String(ms.label));
    if (i < 0) throw new Error('mesh not in pack: ' + ms.label);
    const m = new MeshNeuron(pk, i, toWorldM, { opaque: ms.opaque !== false });
    m.spec = ms;
    m.key = ms.key || ms.label;
    meshes.push(m);
    scene.add(m.mesh);
    named[m.key + '.soma'] = m.rootEm();
    const [lo, hi] = m.bboxEm();
    named[m.key + '.centre'] = lo.map((v, k) => 0.5 * (v + hi[k]));
  }
  // contact points (BR-B): the real synapse sites of LPLC2 20103 onto the right giant fibre
  if (take.synapses) {
    const S = take.synapses;
    const rows = S.set === 'br_b' ? D.synapses.br_b.synapses : (D.synapses.gf[S.set] || {}).synapses || [];
    const sites = rows.map((r) => [0.5 * (r[2] + r[5]), 0.5 * (r[3] + r[6]), 0.5 * (r[4] + r[7])]);
    const c = [0, 1, 2].map((k) => sites.reduce((a, s) => a + s[k], 0) / Math.max(1, sites.length));
    named.contact = c;
    L.syn = new SynapseLayer(sites, toWorldM);
    L.synSites = sites;
    scene.add(L.syn.mesh);
  }
  // group centroids: soma mean ('grp.<g>') and fibre-node mean ('grp.<g>.fib'), for camera targets, marks and tracks
  const GR = D.groups || {};
  for (const [g, v] of Object.entries(GR)) {
    if (L.soma && v.idx.length) {
      const m = [0, 0, 0];
      for (const r of v.idx) { const e = L.soma.em(r); m[0] += e[0]; m[1] += e[1]; m[2] += e[2]; }
      named['grp.' + g] = m.map((x) => x / v.idx.length);
    }
    if (L.fib && L.fibresPack) {
      const A = L.fibresPack.a, st = L.fibresPack.meta.pos_step_um;
      const m = [0, 0, 0]; let n = 0;
      for (const r of v.idx) {
        const k = L.fib.rowToFib.get(r);
        if (k === undefined) continue;
        for (let i = A.noff[k]; i < A.noff[k + 1]; i++) { m[0] += A.pos[i * 3] * st; m[1] += A.pos[i * 3 + 1] * st; m[2] += A.pos[i * 3 + 2] * st; n++; }
      }
      if (n) named['grp.' + g + '.fib'] = m.map((x) => x / n);
    }
  }
  for (const [k, v] of Object.entries(take.named || {})) named[k] = v;
  // the "our code" wire(s)
  for (const w of take.wires || []) {
    const pts = w.points.map((p) => (typeof p === 'string' ? named[p] : p));
    const W_ = new WireLayer(Object.assign({}, w, { points: pts }), (p) => toWorld(p));
    if (w.tipColour) W_.spec._tipCol = colv(w.tipColour);
    wires.push(W_);
    scene.add(W_.group);
    named['wire.' + (w.id || wires.length - 1) + '.tip'] = toEm(W_.at(1));
    if (w.snip) named['wire.' + (w.id || wires.length - 1) + '.cut'] = toEm(W_.at(w.snip.s));
  }
  // BR-I graph
  if (take.graph) {
    graph = new GraphLayer(take.graph, (p) => toWorld(p), (c) => colv(c));
    scene.add(graph.group);
    take.graph.nodes.forEach((p, i) => { named['gnode.' + i] = p; });
  }
  if (take.marks && take.marks.length) overlay = new Overlay(W, H);
  // origins for spike travel, after `named` exists
  for (const m of meshes) {
    const o = m.spec.origin;
    if ((o && o !== 'soma') || m.spec.invert) m.setOrigin(o && o !== 'soma' ? (typeof o === 'string' ? named[o] : o) : null,
      { offset: m.spec.originOffset || 0, invert: !!m.spec.invert });
  }
  rig = new CameraRig(take.camera, named, (p) => toWorld(p));
  tm = new TimeMap(take.time && take.time.keys);
  styleFibres();
  styleSomata();
  styleMeshes();
  if (L.syn) {
    const S = take.synapses;
    const n = L.synSites.length;
    // light order: along the cluster's long axis (seeded jitter), spread over [t0, t1]
    const c = named.contact;
    const ax = S.axis || [1, 0, 0];
    const key = L.synSites.map((s, i) => [((s[0] - c[0]) * ax[0] + (s[1] - c[1]) * ax[1] + (s[2] - c[2]) * ax[2]) + (hash01(i, 7) - 0.5) * (S.jitter ?? 3), i]);
    key.sort((a, b) => a[0] - b[0]);
    const times = new Array(n);
    key.forEach(([, i], j) => { times[i] = S.t0 + (S.t1 - S.t0) * (S.ease === 'linear' ? j / Math.max(1, n - 1) : Math.pow(j / Math.max(1, n - 1), S.pow ?? 0.85)); });
    L.syn.setTimes(times);
    L.syn.uni.uRadius.value = S.radius ?? 0.3;
    L.syn.uni.uDim.value = S.dim ?? 0.0;
    L.syn.uni.uCol.value = colv(S.colour || 'white');
    L.syn.uni.uCore.value = colv(S.core || 'white');
    L.syn.uni.uGain.value = S.gain ?? 3;
  }
}

// fibre classes: map | input | go | stop | jump | tongue | highlight (rows listed in the take)
// take.fibres.classGroups {class: [group names from data.json]} assigns whole groups; inputDefault 'map' turns every
// input neuron not assigned that way into map (e.g. only the danger cells in the input colour)
function fibreClass(row) {
  const st = fibStyle;
  if (st.rowClass.has(row)) return st.rowClass.get(row);
  if (st.hl.has(row)) return 'highlight';
  const s = L.soma;
  if (!s) return 'map';
  const f = s.fam[row];
  const c = ({ 1: 'go', 2: 'stop', 3: 'jump', 4: 'tongue', 5: 'input', 6: 'input', 7: 'input' })[f] || 'map';
  if (c === 'input' && st.inputDefault === 'map') return 'map';
  return c;
}
function styleFibres() {
  if (!L.fib) return;
  const F = take.fibres || {};
  const hl = new Set(F.highlightRows || []);
  // fix round 1 (S5): an idle input neuron is drawn neutral (the map's tone); only its spikes carry the input colour,
  // so input cells read cyan exactly while they are driven. Takes that name the inputs on purpose set colour 'input'.
  const cls = {
    map: { colour: 'map', a: 1, spike: 'white', gain: 0.35, glow: 0.35, w: 1 },
    input: { colour: 'map', a: 0.8, spike: 'input', gain: 0.6, glow: 0.35, w: 1 },
    // fix round 1 (S5): read-out neurons left in the fibre map are neutral at rest; only their spikes carry the button colour
    go: { colour: 'map', a: 1.0, spike: 'go', gain: 1.4, glow: 0.6, w: 1.2 },
    stop: { colour: 'map', a: 1.0, spike: 'stop', gain: 1.4, glow: 0.6, w: 1.2 },
    jump: { colour: 'map', a: 1.0, spike: 'jump', gain: 1.4, glow: 0.6, w: 1.2 },
    tongue: { colour: 'map', a: 1.0, spike: 'tongue', gain: 1.4, glow: 0.6, w: 1.2 },
    highlight: { colour: 'white', a: 3, spike: 'white', gain: 1.5, glow: 0.6, w: 1.6 },
  };
  for (const [k, v] of Object.entries(F.classes || {})) cls[k] = Object.assign({}, cls[k] || {}, v);
  const rowClass = new Map();
  const G = (L.data && L.data.groups) || {};
  for (const [c, groups] of Object.entries(F.classGroups || {})) for (const g of groups) for (const r of (G[g] ? G[g].idx : [])) rowClass.set(r, c);
  for (const [c, rows] of Object.entries(F.classRows || {})) for (const r of rows) rowClass.set(r, c);
  fibStyle = { cls, hl, rowClass, inputDefault: F.inputDefault || 'input', hide: new Set(F.hideRows || []),
    keep: F.keep ? new Set(F.keep) : null };
  const whyBits = L.fib.meta.why_bits;
  for (let k = 0; k < L.fib.M; k++) {
    const row = L.fib.rows[k];
    const c = cls[fibreClass(row)];
    let a = c.a;
    if (fibStyle.hide.has(row) || (fibStyle.keep && !fibStyle.keep.has(row))) a = 0;
    // density: keep a seeded fraction of the plain map neurons (inputs, read-outs and highlights always stay)
    if (F.fraction !== undefined && fibreClass(row) === 'map' && hash01(row, 11) >= F.fraction) a = 0;
    if (F.why) { const bits = L.fib.why[k]; const ok = F.why.some((w) => bits & (1 << whyBits.indexOf(w))); if (!ok) a = 0; }
    const regionGain = F.regions && L.soma ? (F.regions[REGS[L.soma.region[row]]] ?? 1) : 1;
    a *= regionGain;
    // fix round 1 (S5): region gains applied only after the exposure calibration (else the calibration would undo a
    // relative dim of the dense central brain)
    if (POSTCAL && F.regionsPost && L.soma) a *= F.regionsPost[REGS[L.soma.region[row]]] ?? 1;
    // per-neuron brightness variation (seeded): single strands stand out of the dense neuropil, no hue change
    const jit = F.jitter ?? 0.9;
    if (fibreClass(row) === 'map') { const h = hash01(row, 3); a *= (1 - jit) + jit * 2.2 * h * h; }
    const b = colv(c.colour, a);
    const sp = colv(c.spike ?? 'white');
    // missing class fields fall back to the map's (a NaN here would blank the whole frame)
    L.fib.setNeuron(k, [b.r, b.g, b.b], a > 0 ? (c.gain ?? 0.35) : 0, [sp.r, sp.g, sp.b], c.glow ?? 0.35, c.w ?? 1);
  }
  L.fib.commitStyle();
}
const REGS = ['optic_lobe_R', 'optic_lobe_L', 'central_brain', 'nerve_cord', 'ascending', 'descending', 'enteric', 'x'];
function styleSomata() {
  if (!L.soma) return;
  const S = take.somata || {};
  // per-take family overrides, the same rules as the fibres (classGroups / inputDefault from take.fibres)
  const F = take.fibres || {};
  const CODE = { map: 0, go: 1, stop: 2, jump: 3, tongue: 4, input: 5, highlight: 0 };
  const fam = L.soma.fam;
  if (F.inputDefault === 'map') for (let i = 0; i < fam.length; i++) if (fam[i] >= 5 && fam[i] <= 7) fam[i] = 0;
  const G = (L.data && L.data.groups) || {};
  // (fix round 1: a group moved into a take's own fibre class, e.g. 'sugar' or 'leg', keeps its soma family)
  for (const [c, groups] of Object.entries(F.classGroups || {})) for (const g of groups) for (const r of (G[g] ? G[g].idx : [])) if (CODE[c] !== undefined) fam[r] = CODE[c];
  L.soma.points.geometry.attributes.aFam.needsUpdate = true;
  const fams = ['map', 'go', 'stop', 'jump', 'tongue', 'input', 'input', 'input', 'map', 'map', 'map', 'map'];
  const famKey = ['map', 'go', 'stop', 'jump', 'tongue', 'danger', 'motion', 'mouth_sugar', 'leg_sugar', 'leg_mn', 'other', 'x'];
  const dflt = { map: { colour: 'map', a: 0.05, flash: 'white' }, input: { colour: 'map', a: 0.07, flash: 'input' },
    go: { colour: 'go', a: 0.6, flash: 'go' }, stop: { colour: 'stop', a: 0.6, flash: 'stop' }, jump: { colour: 'jump', a: 0.6, flash: 'jump' },
    tongue: { colour: 'tongue', a: 0.6, flash: 'tongue' } };
  const u = L.soma.uni;
  for (let i = 0; i < 12; i++) {
    const c = Object.assign({}, dflt[fams[i]], (S.classes || {})[fams[i]] || {}, (S.families || {})[famKey[i]] || {});
    u.uFamCol.value[i] = colv(c.colour);
    u.uFamA.value[i] = c.a;
    u.uFamFlash.value[i] = colv(c.flash, c.flashGain ?? 1);
  }
  const rg = S.regions || {};
  const REG = ['optic_lobe_R', 'optic_lobe_L', 'central_brain', 'nerve_cord', 'ascending', 'descending', 'enteric', 'x'];
  u.uRegionGain.value = REG.map((r) => rg[r] ?? 1);
}
function styleMeshes() {
  for (const m of meshes) {
    const s = m.spec, u = m.uni;
    u.uColor.value = colv(s.colour || 'white');
    u.uRimCol.value = colv(s.rimColour || s.colour || 'white');
    u.uSpkCol.value = colv(s.spikeColour || 'white');
    u.uCore.value = s.core ?? 0.55;
    u.uRim.value = s.rim ?? 0.7;
    u.uRimPow.value = s.rimPow ?? 2.2;
    if (s.pulse) for (const [k, v] of Object.entries(s.pulse)) if (u['u' + k]) u['u' + k].value = v;
    if (s.fill) {
      u.uFillOn.value = 1;
      const c = s.fill.centre ? s.fill.centre : named[m.key + '.soma'];
      u.uSomaC.value.copy(toWorld(c));
      u.uSomaR.value = s.fill.radius ?? 6;
      u.uFillCol.value = colv(s.fill.colour || s.colour || 'white');
      u.uFillGain.value = s.fill.gain ?? 1.2;
    }
    if (s.revealColour) u.uRevealCol.value = colv(s.revealColour);
    if (s.revealSoft) u.uRevealSoft.value = s.revealSoft;
    // fix round 1: idle colour -> active colour behind the spike front (see layers.js MESH_FS)
    u.uActCol.value = colv(s.activeColour || s.spikeColour || s.colour || 'white');
    u.uTintDecay.value = s.tintDecay ?? 0.8;
  }
}

function setPlanes(t) {
  const cut = take.cut;
  if (cut) { COMMON.uCut.value.copy(planeToWorld(cut.plane.map((v, i) => (i === 3 ? env(cut.d ?? v, t, v) : v)))); COMMON.uCutSoft.value = cut.soft ?? 10; }
  else { COMMON.uCut.value.set(0, 0, 0, 1); COMMON.uCutSoft.value = 1; }
  const sw = take.sweep;
  if (sw) {
    COMMON.uSweep.value.copy(planeToWorld([sw.n[0], sw.n[1], sw.n[2], env(sw.d, t, 0)]));
    COMMON.uSweepP.value.set(sw.soft ?? 20, sw.band ?? 6, env(sw.bandGain ?? 1, t, 1));
  } else { COMMON.uSweep.value.set(0, 0, 0, 1); COMMON.uSweepP.value.set(1, 1, 0); }
  const nf = take.nearFade;
  COMMON.uNearFade.value.set(nf ? nf[0] : 0, nf ? nf[1] : 0);
}

function activity(t, runName) {
  const run = runs[runName];
  const A = take.activity || {};
  const on = env(A.on ?? 1, t, 1);
  if (L.soma) {
    const tau = A.somaTau ?? 0.14;
    if (run && on > 0) {
      const gains = A.somaGain || null;
      somaFlash(run, tm, t, tau, L.soma.flash, gains ? (i) => {
        const f = L.soma.fam[i];
        const k = ({ 1: 'go', 2: 'stop', 3: 'jump', 4: 'tongue', 5: 'input', 6: 'input', 7: 'input' })[f] || 'map';
        return (gains[k] ?? 1) * on;
      } : (i) => on);
    } else L.soma.flash.fill(0);
    L.soma.commit();
  }
  if (L.fib) {
    const maxAge = A.fibreMaxAge ?? 4.0;
    for (let k = 0; k < L.fib.M; k++) {
      if (run && on > 0) run.ages(L.fib.rows[k], tm, t, maxAge, 4, ages); else ages.length = 0;
      L.fib.setAges(k, ages);
    }
    L.fib.commitAges();
    L.fib.uni.uPulseGain.value = (take.fibres?.pulseGain ?? 3) * on;
  }
  for (const m of meshes) {
    const s = m.spec;
    const arr = m.uni.uAges.value;
    arr.fill(1e3);
    // spikes fade with the take's activity envelope (1 unless the take sets activity.on)
    if (!m.spkBase) m.spkBase = m.uni.uSpkCol.value.clone();
    m.uni.uSpkCol.value.copy(m.spkBase).multiplyScalar(on);
    m.uni.uActTint.value = env(s.actTint ?? 0, t, 0) * on;
    if (s.spikeTimes) {           // illustrative screen times (BR-B / BR-C; the report says so)
      let j = 0;
      for (let q = s.spikeTimes.length - 1; q >= 0 && j < 8; q--) if (s.spikeTimes[q] <= t) arr[j++] = t - s.spikeTimes[q];
    } else if (s.spikes !== false && run && on > 0 && m.info.row >= 0) {
      run.ages(m.info.row, tm, t, s.maxAge ?? 4, 8, ages);
      for (let j = 0; j < ages.length; j++) arr[j] = ages[j];
    }
  }
}

function frameState(t) {
  // camera + per-primitive DOF
  const cs = rig.apply(camera, t, W, H);
  const focus = camera.position.distanceTo(cs.targetWorld) + (cs.state.focusOffset || 0) + env(take.dof?.focusShift, t, 0);
  COMMON.uRes.value.set(W * SS, H * SS);
  COMMON.uSS.value = SS;
  COMMON.uNear.value = camera.near;
  COMMON.uFocus.value = focus;
  COMMON.uCocK.value = env(take.dof?.aperture, t, 0);
  COMMON.uCocMax.value = take.dof?.max ?? 10;
  setPlanes(t);
  // layer envelopes
  if (L.shells) {
    const S = take.shells || {};
    L.shells.show(S.parts || ['CB', 'OL_L', 'OL_R', 'VNC']);
    const u = L.shells.uni;
    u.uOpacity.value = env(S.opacity ?? 1, t, 1);
    u.uFill.value = env(S.fill ?? 0.03, t, 0.03);
    u.uRim.value = env(S.rim ?? 0.35, t, 0.35);
    u.uPow.value = S.pow ?? 2.6;
    u.uSpec.value = env(S.spec ?? 0.12, t, 0.12);
    u.uTint.value = colv(S.tint || [0.10, 0.17, 0.28]);
    u.uRimTint.value = colv(S.rimTint || [0.36, 0.52, 0.72]);
    u.uBand.value = env(S.band ?? 0, t, 0);
    if (S.partGain) for (const [k, v] of Object.entries(S.partGain)) if (L.shells.parts[k]) L.shells.parts[k].mesh.visible = env(v, t, 1) > 0.001;
    if (L.shells.wire) {
      L.shells.wuni.uOpacity.value = env(S.wire ?? 0, t, 0);
      L.shells.wuni.uTint.value = colv(S.wireTint || [0.35, 0.45, 0.58]);
    }
    if (S.partOpacity) {
      // per-part opacity via separate materials (cloned once)
      for (const [k, v] of Object.entries(S.partOpacity)) {
        const P = L.shells.parts[k];
        if (!P) continue;
        if (!P.own) { P.own = L.shells.mat.clone(); P.own.uniforms = Object.assign({}, L.shells.mat.uniforms, { uOpacity: { value: 1 } }); P.mesh.material = P.own; }
        P.own.uniforms.uOpacity.value = env(S.opacity ?? 1, t, 1) * env(v, t, 1);
      }
    }
  }
  // brightness compensation for framing: lines and points keep their pixel size, so the light per pixel of a dense map
  // grows with the camera distance; scale it back to the look set at refDist (1500 um, the whole-map framing)
  const camDist = camera.position.distanceTo(cs.targetWorld);
  const comp = structGain * Math.pow(clamp((take.refDist ?? 1500) / Math.max(camDist, 1), 0.3, 4.0), take.distComp ?? 0.0);
  if (L.fib) {
    const F = take.fibres || {};
    const u = L.fib.uni;
    u.uBase.value = env(F.base ?? 0.05, t, 0.05) * comp;
    u.uWidth.value = F.width ?? 1.0;
    u.uSpeed.value = F.speed ?? 400;
    u.uPulseW.value = F.pulseW ?? 14;
    u.uPulseDecay.value = F.pulseDecay ?? 0.8;
    u.uGlowDecay.value = F.glowDecay ?? 0.25;
    u.uGlowGain.value = F.glowGain ?? 0.4;
    u.uBandGain.value = env(F.band ?? 0, t, 0);
    u.uDepthCue.value = F.depthCue ?? 0.6;
    L.fib.mesh.visible = u.uBase.value > 0 || (take.time && take.time.run);
  }
  if (L.soma) {
    const S = take.somata || {};
    const u = L.soma.uni;
    u.uSomaUm.value = S.um ?? 2.0;
    u.uMinPx.value = S.minPx ?? 0.9;
    u.uFill.value = env(S.fill ?? 2, t, 2);
    u.uFillSoft.value = S.fillSoft ?? 0.02;
    u.uFlashGain.value = env(S.flashGain ?? 1, t, 1);
    u.uFlashGrow.value = S.flashGrow ?? 0.6;
    const g = env(S.gain ?? 1, t, 1) * comp;
    if (!L.soma.baseA) L.soma.baseA = u.uFamA.value.slice();
    u.uFamA.value = L.soma.baseA.map((a) => a * g);
    if (S.regionEnv || (POSTCAL && S.regionsPost)) {
      const REG = ['optic_lobe_R', 'optic_lobe_L', 'central_brain', 'nerve_cord', 'ascending', 'descending', 'enteric', 'x'];
      const rg = S.regions || {};
      u.uRegionGain.value = REG.map((r) => (S.regionEnv ? env(S.regionEnv[r] ?? 1, t, 1) : (rg[r] ?? 1))
        * (POSTCAL && S.regionsPost ? (S.regionsPost[r] ?? 1) : 1));
    }
  }
  for (const m of meshes) {
    const s = m.spec, u = m.uni;
    u.uIntensity.value = env(s.intensity ?? 1, t, 1);
    u.uOpacity.value = env(s.opacity ?? 1, t, 1);
    u.uReveal.value = s.reveal !== undefined ? env(s.reveal, t, 1e9) : 1e9;
    if (s.fill) u.uFill.value = env(s.fill.level, t, 0);
    u.uGlowGain.value = env(s.glowGain ?? (s.pulse?.GlowGain ?? 0.5), t, 0.5);
    u.uTintFloor.value = env(s.tintFloor ?? 0, t, 0);
    m.mesh.visible = u.uOpacity.value > 0.001 && u.uIntensity.value + u.uGlowGain.value > 0;
    // the key light stays fixed relative to the camera (view space)
  }
  if (L.syn) {
    L.syn.uni.uT.value = t;
    // fix round 1 (S4, S8): the contact points' strength can follow an envelope (fade out, lower gain)
    L.syn.uni.uGain.value = env(take.synapses.gain ?? 3, t, 3);
  }
  const anyMix = fibStyle && Object.values(fibStyle.cls).some((c) => c.colour2);
  if (L.fib && fibStyle && take.fibres && (take.fibres.classEnv || take.fibres.classTimeEnv || anyMix)) {
    // time-varying class gains (e.g. the brain brightens on "brain", the nerve cord on "nerve cord")
    const F = take.fibres;
    for (let k = 0; k < L.fib.M; k++) {
      const row = L.fib.rows[k];
      const reg = L.soma ? L.soma.region[row] : 0;
      const REG = ['optic_lobe_R', 'optic_lobe_L', 'central_brain', 'nerve_cord', 'ascending', 'descending', 'enteric', 'x'];
      const cn = fibreClass(row);
      const g = env((F.classEnv || {})[REG[reg]] ?? 1, t, 1) * env((F.classTimeEnv || {})[cn] ?? 1, t, 1);
      const c = fibStyle.cls[cn];
      let a = c.a * g;
      if (fibStyle.hide.has(row) || (fibStyle.keep && !fibStyle.keep.has(row))) a = 0;
      if (F.fraction !== undefined && fibreClass(row) === 'map' && hash01(row, 11) >= F.fraction) a = 0;
      if (fibreClass(row) === 'map') { const jit = F.jitter ?? 0.9; const h = hash01(row, 3); a *= (1 - jit) + jit * 2.2 * h * h; }
      if (POSTCAL && F.regionsPost && L.soma) a *= F.regionsPost[REG[reg]] ?? 1;
      // fix round 1: a class can change colour over time (colour -> colour2 by the `mix` envelope), e.g. the danger cells
      // drawn neutral until the narration names them
      const b = c.colour2 ? colv(c.colour).lerp(colv(c.colour2), clamp(env(c.mix, t, 0), 0, 1)).multiplyScalar(a) : colv(c.colour, a);
      const o = k * 4;
      L.fib.neu[o] = b.r; L.fib.neu[o + 1] = b.g; L.fib.neu[o + 2] = b.b;
      if (F.classEnvSpikes) L.fib.neu[o + 3] = a > 0 ? (c.gain ?? 0.35) * Math.min(1, g) : 0;
    }
    L.fib.tNeu.needsUpdate = true;
  }
  for (const w of wires) w.update(t);
  if (graph) graph.update(t);
  return cs;
}

function postParams(t, frame) {
  const P = take.post || {};
  const grade = P.grade || 'cool';
  const lift = grade === 'warm' ? [0.004, 0.002, -0.001] : [-0.001, 0.001, 0.004];
  const gain = grade === 'warm' ? [1.06, 1.0, 0.9] : [0.97, 1.0, 1.04];
  const bgc = P.bgCentre || (grade === 'warm' ? '#120F0D' : '#0B1119');
  const bge = P.bgEdge || (grade === 'warm' ? '#050404' : '#040609');
  return {
    near: camera.near, far: camera.far, cocK: env(take.dof?.aperture, t, 0), focus: COMMON.uFocus.value, cocMax: take.dof?.max ?? 10,
    meshDof: !!(take.dof && take.dof.mesh !== false && meshes.length), bloom: env(P.bloom ?? 0.06, t, 0.06), exposure: env(P.exposure ?? 1, t, 1),
    bg: { c: sr_(bgc), e: sr_(bge), ctr: P.bgCtr ? [P.bgCtr[0] * W, P.bgCtr[1] * H] : [W * 0.5, H * 0.46], r: P.bgR ?? 1.1 },
    vig: P.vignette ?? 0.28, grain: P.grain ?? 1.6, frame, lift: P.lift || lift, gain: P.gain || gain, sat: P.sat ?? 1.0,
    alpha: take.alpha, tone: P.tone || 'aces', bgOn: P.bg !== false, overlay: overlayTex(t),
    // fix round 1: hue-preserving highlights (M1) and the alpha black point (S15)
    hue: P.hue ?? 0, hueLo: P.hueLo ?? 0.2, hueHi: P.hueHi ?? 0.8, white: P.white ?? 0.25,
    alphaLo: P.alphaLo ?? 0.04, alphaHi: P.alphaHi ?? 0.6,
  };
}
// screen-space marks for this frame (null when none are visible)
function project(at) {
  const p = typeof at === 'string' ? named[at] : at;
  if (!p) return null;
  const v = toWorld(p).project(camera);
  return { x: ((v.x + 1) / 2) * W, y: ((1 - v.y) / 2) * H, front: v.z < 1 };
}
function cssOf(c) {
  const k = Array.isArray(c) ? new THREE.Color(c[0], c[1], c[2]) : new THREE.Color().setStyle(COL[c] || c, THREE.SRGBColorSpace);
  if (!Array.isArray(c)) return '#' + k.getHexString(THREE.SRGBColorSpace);
  return '#' + k.getHexString();
}
function overlayTex(t) {
  if (!overlay) return null;
  return overlay.draw(take.marks, t, project, cssOf) ? overlay.tex : null;
}
function sr_(h) { const c = new THREE.Color(); c.setStyle(h, THREE.LinearSRGBColorSpace); return [c.r, c.g, c.b]; }

function renderAt(t) {
  const fps = take.fps || 60;
  const frame = Math.round(t * fps);
  if (take.split) {
    // several views side by side (BR-A11): each region renders its own camera and run into the same target
    const rt = post.sceneRT;
    renderer.setRenderTarget(rt);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, true, true);
    const keepRig = rig;
    let cs;
    for (const s of take.split) {
      if (s.camera) rig = new CameraRig(s.camera, named, (p) => toWorld(p));
      const x0 = Math.round(s.x0 * W * SS), x1 = Math.round(s.x1 * W * SS);
      camera.aspect = (x1 - x0) / (H * SS);
      cs = frameState(t);
      camera.aspect = (x1 - x0) / (H * SS);
      camera.updateProjectionMatrix();
      activity(t, s.run);
      const synVis = L.syn ? L.syn.mesh.visible : false;
      if (L.syn && s.hideSyn) L.syn.mesh.visible = false;
      rt.viewport.set(x0, 0, x1 - x0, H * SS); rt.scissor.set(x0, 0, x1 - x0, H * SS); rt.scissorTest = true;
      renderer.setRenderTarget(rt);
      renderer.render(scene, camera);
      rt.viewport.set(0, 0, W * SS, H * SS); rt.scissor.set(0, 0, W * SS, H * SS); rt.scissorTest = false;
      if (L.syn) L.syn.mesh.visible = synVis;
      rig = keepRig;
    }
    camera.aspect = W / H;
    post.render(scene, camera, postParams(t, frame), true);
    return;
  }
  camera.aspect = W / H;
  frameState(t);
  activity(t, take.time && take.time.run);
  post.render(scene, camera, postParams(t, frame));
}

// Exposure calibration of the map's structure (fibres + somata), once per take: render a few structure-only frames
// (no shells, no meshes, no activity), take the 99.7th percentile of the lit pixels' luminance at 1/4 size and scale
// the structure so it lands at calib.target (linear). Deterministic: the same frames are measured every time, so the
// gain is fixed for the whole take and nothing breathes. take.calib = false turns it off (gain 1).
function calibrate() {
  const C = take.calib;
  structGain = 1;
  if (C === false || !(L.fib || L.soma)) return { gain: 1, off: true };
  const ts = (C && C.t) || [0.3, 0.6, 0.9].map((f) => f * take.dur);
  const hide = [];
  if (L.shells) { hide.push([L.shells.group, L.shells.group.visible]); L.shells.group.visible = false; }
  for (const m of meshes) hide.push([m.mesh, m.mesh.visible]);
  if (L.syn) hide.push([L.syn.mesh, L.syn.mesh.visible]);
  for (const w of wires) hide.push([w.group, w.group.visible]);
  if (graph) hide.push([graph.group, graph.group.visible]);
  let p = 0;
  const vals = [];
  for (const t of ts) {
    camera.aspect = W / H;
    frameState(t);
    for (const m of meshes) m.mesh.visible = false;
    if (L.syn) L.syn.mesh.visible = false;
    if (L.shells) L.shells.group.visible = false;
    for (const w of wires) w.group.visible = false;
    if (graph) graph.group.visible = false;
    if (L.soma) { L.soma.flash.fill(0); L.soma.commit(); }
    if (L.fib) { L.fib.spk.fill(1e3); L.fib.commitAges(); }
    const lum = post.measure(scene, camera);
    const lit = Array.from(lum).filter((v) => v > 1e-4).sort((a, b) => a - b);
    const q = lit.length ? lit[Math.min(lit.length - 1, Math.floor(lit.length * 0.997))] : 0;
    vals.push(q);
    p = Math.max(p, q);
  }
  for (const [o, v] of hide) o.visible = v;
  structGain = p > 0 ? clamp(((C && C.target) || 0.55) / p, 0.04, 25) : 1;
  return { gain: structGain, p997: vals };
}

// screen positions (output px, y down) of the take's tracked points
function trackAt(t) {
  const out = {};
  const names = take.track || [];
  if (!names.length) return out;
  camera.aspect = W / H;
  rig.apply(camera, t, W, H);
  for (const n of names) {
    const p = named[n];
    if (!p) continue;
    const v = toWorld(p).project(camera);
    out[n] = [Math.round(((v.x + 1) / 2) * W * 10) / 10, Math.round(((1 - v.y) / 2) * H * 10) / 10, v.z < 1 ? 1 : 0];
  }
  return out;
}

window.ready = boot().then(() => {
  info.calib = calibrate();
  POSTCAL = true;
  if (take.fibres && take.fibres.regionsPost) styleFibres();
  window.renderAt = renderAt;
  window.trackAt = trackAt;
  window.SCENE_INFO = info;
  if (Q.has('t')) renderAt(+Q.get('t'));
  return window.SCENE_INFO;
}).catch((e) => { window.BR_ERROR = String(e && e.stack || e); console.error(e); throw e; });
