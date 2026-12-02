// Frankenfly live brain: the whole MaleCNS v1.0 connectome (166,700 neurons, 25,582,837 connections) running the
// Shiu et al. 2024 leaky integrate-and-fire model on WebGPU. It is the model of engine/sim/sim.py, the simulator of the
// recorded runs, with the same constants, the same weight scale (0.6) and the same step order.
//
// One "chunk" is D = 18 steps of 0.1 ms. Every connection has the same 1.8 ms delay, so input for the next chunk depends
// only on spikes of this chunk (sim.py's exact speed trick). Per chunk, three dispatches in one compute pass:
//   update   every neuron runs its 18 steps (sim.py update(): state update, threshold, delivery, Poisson kick, reset),
//            consuming and zeroing this chunk's input slots; a neuron that spiked appends itself to the spike list
//   fix      one thread: turns the spike count into the indirect dispatch size, resets the counter, advances the clock
//   deliver  one workgroup per spiking neuron adds its signed synapse counts into the targets' slots of the next chunk
// Input is accumulated as integer synapse counts (exact and order-independent) and scaled by 0.275 mV x 0.6 when used.
// Differences from sim.py: integer instead of float32 accumulation (a rounding-level difference) and our own random
// numbers for the Poisson kicks. tools/validate_live.mjs compares the two engines.

import { scrambled, snip } from './connections.js';

const WG = 256;              // update workgroup size
const DWG = 64;              // deliver workgroup size
const MAXD = 65535;          // max workgroups per indirect dispatch (deliver loops over the rest)
const CAP = 1 << 20;         // "steps since last spike" saturates here (sim.py CAP)
const firstLine = (m) => String(m).split('\n')[0].slice(0, 160);

const COMMON = /* wgsl */`
struct Params { n: u32, seed: u32, D: u32, R: u32, am: f32, asyn: f32, cc: f32, v0: f32,
                vth: f32, vr: f32, wsyn: f32, kick: f32, playStart: u32, playFrames: u32, M: u32, playScale: f32 };
struct Neuron { v: f32, g: f32, s: u32, p: u32 };
struct State { counter: atomic<u32>, chunk: u32, count: u32, spikes: u32 };
`;

const UPDATE = COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> RATES: array<vec4f, 4>;      // spike probability per step, by electrode id
@group(0) @binding(2) var<storage, read> FLAGS: array<u32>;      // bits 0-3 electrode id, 4 silenced, 5-19 stripe cell + 1
@group(0) @binding(3) var<storage, read_write> NEU: array<Neuron>;
@group(0) @binding(4) var<storage, read_write> INC: array<i32>;   // this chunk's input, [D][n], consumed and zeroed
@group(0) @binding(5) var<storage, read_write> SPK: array<vec2u>; // spike list: (neuron, spike bits)
@group(0) @binding(6) var<storage, read_write> ACT: array<u32>;   // spikes per neuron since the last read-back
@group(0) @binding(7) var<storage, read_write> ST: State;
@group(0) @binding(8) var<storage, read> PLAY: array<u32>;        // recorded stripe input, 1 byte per cell and chunk

fn pcg(x: u32) -> u32 {
  let s = x * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn u01(i: u32, step: u32) -> f32 {
  return f32(pcg(pcg((i * 2654435761u) ^ P.seed) ^ step) >> 8u) * (1.0 / 16777216.0);
}

@compute @workgroup_size(${WG})
fn update(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= P.n) { return; }
  var nu = NEU[i];
  var v = nu.v; var g = nu.g; var since = nu.s;
  let fl = FLAGS[i];
  let e = fl & 15u;
  let r4 = RATES[e >> 2u];
  var prob = r4[e & 3u];
  // the moving-stripes electrode: this chunk's recorded eye-model rate for this motion cell
  let li = (fl >> 5u) & 0x7FFFu;
  var playing = false;
  if (li != 0u) {
    let f = ST.chunk - P.playStart;                 // wraps to a huge number before the start
    if (f < P.playFrames) {
      playing = true;
      let j = f * P.M + (li - 1u);
      let x = f32((PLAY[j >> 2u] >> ((j & 3u) * 8u)) & 255u) / 255.0;
      prob = max(prob, x * x * P.playScale);
    }
  }
  let rfc = select(P.R, 0u, prob > 0.0 || playing);   // a driven neuron has no refractory period (Shiu's poi())
  let step0 = ST.chunk * P.D;
  var bits = 0u;
  for (var k = 0u; k < P.D; k++) {
    since = min(since + 1u, ${CAP}u);
    let nr = since >= rfc;                          // not refractory
    if (nr) { v = P.v0 + (v - P.v0) * P.am + g * P.cc; g = g * P.asyn; }
    let spk = nr && (v > P.vth);                    // threshold
    let ok = nr && !spk;                            // writable this step (Brian2 conditional write)
    let j = k * P.n + i;
    let inp = INC[j];
    if (inp != 0) { INC[j] = 0; }
    if (ok) {
      g = g + f32(inp) * P.wsyn;                    // synaptic delivery
      if (prob > 0.0 && u01(i, step0 + k) < prob) { v = v + P.kick; }   // Poisson input
    }
    if (spk) { v = P.vr; g = 0.0; since = 0u; bits = bits | (1u << k); }   // reset
  }
  NEU[i] = Neuron(v, g, since, 0u);
  if (bits != 0u) {
    let slot = atomicAdd(&ST.counter, 1u);
    SPK[slot] = vec2u(i, bits);
    ACT[i] = ACT[i] + countOneBits(bits);
  }
}
`;

const FIX = COMMON + /* wgsl */`
@group(0) @binding(0) var<storage, read_write> ST2: State;
@group(0) @binding(1) var<storage, read_write> DISP: array<u32, 3>;

@compute @workgroup_size(1)
fn fix() {
  let c = atomicLoad(&ST2.counter);
  ST2.count = c;
  ST2.spikes = ST2.spikes + c;
  DISP[0] = min(c, ${MAXD}u);
  DISP[1] = 1u;
  DISP[2] = 1u;
  atomicStore(&ST2.counter, 0u);
  ST2.chunk = ST2.chunk + 1u;
}
`;

const DELIVER = COMMON + /* wgsl */`
@group(0) @binding(0) var<uniform> P3: Params;
@group(0) @binding(1) var<storage, read> ROWPTR: array<u32>;
@group(0) @binding(2) var<storage, read> EDGES: array<u32>;   // target (18 bits) | (signed count + 8192) << 18
@group(0) @binding(3) var<storage, read> SPK3: array<vec2u>;
@group(0) @binding(4) var<storage, read> FLAGS3: array<u32>;
@group(0) @binding(5) var<storage, read_write> INN: array<atomic<i32>>;  // next chunk's input
@group(0) @binding(6) var<storage, read_write> ST3: State;

@compute @workgroup_size(${DWG})
fn deliver(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let count = ST3.count;
  for (var slot = wid.x; slot < count; slot += ${MAXD}u) {
    let sp = SPK3[slot];
    let i = sp.x;
    if ((FLAGS3[i] & 16u) != 0u) { continue; }     // silenced: its spikes reach no one (Shiu's silence())
    let a = ROWPTR[i];
    let b = ROWPTR[i + 1u];
    for (var e = a + lid.x; e < b; e += ${DWG}u) {
      let pk = EDGES[e];
      let w = i32(pk >> 18u) - 8192;
      if (w == 0) { continue; }                     // snipped connection
      let t = pk & 0x3FFFFu;
      var bb = sp.y;
      loop {
        if (bb == 0u) { break; }
        let k = firstTrailingBit(bb);
        bb = bb & (bb - 1u);
        atomicAdd(&INN[k * P3.n + t], w);
      }
    }
  }
}
`;

export class LiveBrain {
  /** meta: live.json; rowptr: Uint32Array(n+1); edges: Uint32Array(nnz), packed; stripes: Uint32Array or null. */
  static async create(meta, rowptr, edges, stripes = null) {
    if (!navigator.gpu) throw new Error('This browser has no WebGPU.');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter is available.');
    const need = edges.byteLength;
    const L = adapter.limits;
    if (L.maxStorageBufferBindingSize < need || L.maxBufferSize < need) {
      throw new Error(`This GPU allows ${(L.maxStorageBufferBindingSize / 2 ** 20).toFixed(0)} MB per buffer; the brain needs ${(need / 2 ** 20).toFixed(0)} MB.`);
    }
    const device = await adapter.requestDevice({
      requiredLimits: { maxStorageBufferBindingSize: Math.max(need, 134217728), maxBufferSize: Math.max(need, 268435456) },
    });
    // a browser whose WebGPU rejects our shaders or buffers says so here, instead of running a brain that never fires
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let brain = null, thrown = null;
    try { brain = new LiveBrain(device, meta, rowptr, edges, adapter.info || {}, stripes); } catch (e) { thrown = e; }
    const invalid = await device.popErrorScope();
    const oom = await device.popErrorScope();
    const bad = thrown || invalid || oom;
    if (bad) {
      device.destroy();
      throw new Error(`this browser's WebGPU refused the brain (${firstLine(bad.message || bad)})`);
    }
    return brain;
  }

  constructor(device, meta, rowptr, edges, info, stripes) {
    this.device = device;
    this.meta = meta;
    this.info = info;
    this.n = meta.n;
    this.lost = null;
    device.lost.then((l) => { this.lost = this.lost || l.message || 'device lost'; });
    // a GPU error while running stops the loop with the reason, like a lost device (table.js shows it)
    device.addEventListener('uncapturederror', (ev) => {
      if (!this.lost) this.lost = firstLine(ev.error?.message || 'a WebGPU error');
    });
    const C = meta.constants;
    this.D = C.delay_steps;
    const dt = C.dt_ms;
    const am = Math.exp(-dt / C.t_mbr_ms), asyn = Math.exp(-dt / C.tau_ms);
    const cc = C.tau_ms / (C.tau_ms - C.t_mbr_ms) * (asyn - am);
    const n = this.n, D = this.D;
    const U = GPUBufferUsage;
    const buf = (size, usage, label) => device.createBuffer({ size: Math.max(16, size), usage, label });

    this.params = buf(64, U.UNIFORM | U.COPY_DST, 'params');
    const pa = new ArrayBuffer(64), pu = new Uint32Array(pa), pf = new Float32Array(pa);
    pu[0] = n; pu[1] = 0x9e3779b9; pu[2] = D; pu[3] = C.refractory_steps;
    pf[4] = am; pf[5] = asyn; pf[6] = cc; pf[7] = C.v0_mV; pf[8] = C.v_th_mV; pf[9] = C.v_reset_mV;
    pf[10] = C.w_syn_mV * C.weight_scale; pf[11] = C.kick_mV;
    const S = stripes && meta.stripes ? meta.stripes : null;
    this.stripes = S ? { frames: S.frames, cells: S.idx.length } : null;
    pu[12] = 0; pu[13] = 0; pu[14] = S ? S.idx.length : 1; pf[15] = S ? S.max_hz * dt * 1e-3 : 0;
    this._pa = pa;
    device.queue.writeBuffer(this.params, 0, pa);
    this.play = buf(S ? stripes.byteLength : 16, U.STORAGE | U.COPY_DST, 'stripes');
    if (S) device.queue.writeBuffer(this.play, 0, stripes);

    this.rates = buf(64, U.UNIFORM | U.COPY_DST, 'rates');
    this.flagsCPU = new Uint32Array(n);
    this.flags = buf(n * 4, U.STORAGE | U.COPY_DST, 'flags');
    this.neu = buf(n * 16, U.STORAGE | U.COPY_DST, 'neurons');
    this.inA = buf(D * n * 4, U.STORAGE | U.COPY_DST, 'input A');
    this.inB = buf(D * n * 4, U.STORAGE | U.COPY_DST, 'input B');
    this.spk = buf(n * 8, U.STORAGE, 'spike list');
    this.act = buf(n * 4, U.STORAGE | U.COPY_SRC | U.COPY_DST, 'activity');
    this.st = buf(16, U.STORAGE | U.COPY_DST | U.COPY_SRC, 'state');
    this.disp = buf(12, U.STORAGE | U.INDIRECT, 'dispatch');
    this.rowptr = buf(rowptr.byteLength, U.STORAGE | U.COPY_DST, 'rowptr');
    this.edges = buf(edges.byteLength, U.STORAGE | U.COPY_DST, 'edges');
    device.queue.writeBuffer(this.rowptr, 0, rowptr);
    device.queue.writeBuffer(this.edges, 0, edges);
    this.edgesCPU = edges;          // the real wiring, kept to undo snips and scrambles
    this.rowptrCPU = rowptr;
    this.staging = [0, 1].map((k) => ({ b: buf(n * 4, U.MAP_READ | U.COPY_DST, 'staging ' + k), busy: false, chunk: 0 }));

    const pipe = (code, entryPoint) => device.createComputePipeline({ layout: 'auto',
      compute: { module: device.createShaderModule({ code, label: entryPoint }), entryPoint } });
    this.pUpdate = pipe(UPDATE, 'update');
    this.pFix = pipe(FIX, 'fix');
    this.pDeliver = pipe(DELIVER, 'deliver');
    const bg = (p, entries) => device.createBindGroup({ layout: p.getBindGroupLayout(0),
      entries: entries.map((b, k) => ({ binding: k, resource: { buffer: b } })) });
    // ping-pong: chunk c consumes in[c % 2] and fills in[(c + 1) % 2]
    this.bgUpdate = [this.inA, this.inB].map((inc) =>
      bg(this.pUpdate, [this.params, this.rates, this.flags, this.neu, inc, this.spk, this.act, this.st, this.play]));
    this.bgFix = bg(this.pFix, [this.st, this.disp]);
    this.bgDeliver = [this.inB, this.inA].map((inn) =>
      bg(this.pDeliver, [this.params, this.rowptr, this.edges, this.spk, this.flags, inn, this.st]));

    this.ratesCPU = new Float32Array(16);
    this.electrodes = {};           // key -> { id, idx, hz }
    let id = 1;
    for (const [k, e] of Object.entries(meta.electrodes)) {
      this.electrodes[k] = { id: id++, idx: e.idx, hz: 0 };
      for (const i of e.idx) this.flagsCPU[i] = (this.flagsCPU[i] & ~15) | this.electrodes[k].id;
    }
    if (S) S.idx.forEach((i, k) => { this.flagsCPU[i] = (this.flagsCPU[i] & 31) | ((k + 1) << 5); });
    this.silenced = new Set();
    this.snips = new Set();
    this.scrambleSeed = null;
    this.chunks = 0;                // chunks submitted
    this.reset();
  }

  get simMs() { return this.chunks * this.D * this.meta.constants.dt_ms; }

  reset() {
    const n = this.n, q = this.device.queue;
    const neu = new Float32Array(n * 4);
    const nu = new Uint32Array(neu.buffer);
    for (let i = 0; i < n; i++) { neu[i * 4] = this.meta.constants.v0_mV; nu[i * 4 + 2] = CAP; }
    q.writeBuffer(this.neu, 0, neu);
    const enc = this.device.createCommandEncoder();
    for (const b of [this.inA, this.inB, this.act, this.st]) enc.clearBuffer(b);
    q.submit([enc.finish()]);
    this.chunks = 0;
    this._writeFlags();
    this._writeRates();
    if (this.stripes) this.setStripes(false);
  }

  setSeed(seed) { new Uint32Array(this._pa)[1] = seed >>> 0; this.device.queue.writeBuffer(this.params, 0, this._pa); }

  /** The moving-stripes electrode: play the recorded eye-model input once, from the next chunk on (false stops it). */
  setStripes(on) {
    if (!this.stripes) return;
    const pu = new Uint32Array(this._pa);
    pu[12] = this.chunks;
    pu[13] = on ? this.stripes.frames : 0;
    this.device.queue.writeBuffer(this.params, 0, this._pa);
    this._play = on ? this.chunks : null;
  }

  /** How far the stripes have played (0..1) by chunk `at` (default: every chunk submitted so far), or null when they
   * are not playing or are over. */
  stripesProgress(at = this.chunks) {
    if (this._play === null || this._play === undefined || !this.stripes) return null;
    const f = (at - this._play) / this.stripes.frames;
    return f >= 1 ? null : Math.max(0, f);
  }

  /** Poisson drive into an electrode's cells at hz (0 = off). */
  setElectrode(key, hz) {
    const e = this.electrodes[key];
    if (!e) throw new Error('no electrode ' + key);
    e.hz = Math.max(0, +hz || 0);
    this._writeRates();
  }

  _writeRates() {
    this.ratesCPU.fill(0);
    const dt = this.meta.constants.dt_ms * 1e-3;
    for (const e of Object.values(this.electrodes)) this.ratesCPU[e.id] = e.hz * dt;
    if (this.custom) this.ratesCPU[15] = this.custom.hz * dt;
    this.device.queue.writeBuffer(this.rates, 0, this.ratesCPU);
  }

  /** The "any cell type" electrode (slot 15): Poisson drive into cells idx at hz. While it holds a cell, it takes over
   * that cell's own electrode; clearing it gives the cell back. */
  setCustom(idx, hz) {
    const f = this.flagsCPU;
    if (this.custom) for (const i of this.custom.idx) f[i] &= ~15;
    for (const e of Object.values(this.electrodes)) for (const i of e.idx) f[i] = (f[i] & ~15) | e.id;
    this.custom = { idx: idx || [], hz: Math.max(0, +hz || 0) };
    for (const i of this.custom.idx) f[i] = (f[i] & ~15) | 15;
    this._writeFlags();
    this._writeRates();
  }

  /** Shiu's silence(): the spikes of these neurons reach no one. */
  setSilenced(key, on) {
    if (on) this.silenced.add(key); else this.silenced.delete(key);
    this._writeSilence();
  }

  /** Silence any extra cells (the silencing screen's current cell type); [] clears them. */
  setSilencedCells(idx) {
    this.extraSilenced = idx || [];
    this._writeSilence();
  }

  _writeSilence() {
    const f = this.flagsCPU;
    for (let i = 0; i < f.length; i++) f[i] &= ~16;
    for (const k of this.silenced) for (const i of this.meta.silence[k].idx) f[i] |= 16;
    for (const i of this.extraSilenced || []) f[i] |= 16;
    this._writeFlags();
  }

  _writeFlags() { this.device.queue.writeBuffer(this.flags, 0, this.flagsCPU); }

  /** Cut every direct connection from cells `from` to cells `to` (both arrays of graph indices); returns how many. */
  snip(key, from, to, on) {
    if (on) this.snips.add(key); else this.snips.delete(key);
    this._snipDefs = this._snipDefs || {};
    this._snipDefs[key] = { from, to };
    return this._applyWiring();
  }

  /** Scramble the wiring (every target moved to a random partner, degrees kept); null restores the real wiring. */
  scramble(seed) {
    this.scrambleSeed = seed;
    return this._applyWiring();
  }

  _applyWiring() {
    const src = this.edgesCPU;
    let ed = this.scrambleSeed !== null ? scrambled(src, this.scrambleSeed) : src;
    let cut = 0;
    if (this.snips.size) {
      if (ed === src) ed = new Uint32Array(src);
      for (const k of this.snips) { const { from, to } = this._snipDefs[k]; cut += snip(ed, this.rowptrCPU, from, to); }
    }
    this.device.queue.writeBuffer(this.edges, 0, ed);
    return cut;
  }

  /** Encode and submit `k` chunks (k x 1.8 ms of brain time), then copy out the activity if a staging buffer is free. */
  run(k) {
    const dev = this.device;
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    const nwg = Math.ceil(this.n / WG);
    for (let c = 0; c < k; c++) {
      const ping = (this.chunks + c) & 1;
      pass.setPipeline(this.pUpdate); pass.setBindGroup(0, this.bgUpdate[ping]); pass.dispatchWorkgroups(nwg);
      pass.setPipeline(this.pFix); pass.setBindGroup(0, this.bgFix); pass.dispatchWorkgroups(1);
      pass.setPipeline(this.pDeliver); pass.setBindGroup(0, this.bgDeliver[ping]); pass.dispatchWorkgroupsIndirect(this.disp, 0);
    }
    pass.end();
    this.chunks += k;
    let st = null;
    const free = this.staging.find((s) => !s.busy);
    if (free) {
      enc.copyBufferToBuffer(this.act, 0, free.b, 0, this.n * 4);
      enc.clearBuffer(this.act);
      free.busy = true;
      free.chunk = this.chunks;
      st = free;
    }
    dev.queue.submit([enc.finish()]);
    return st;
  }

  /** Resolves when the GPU has finished everything submitted so far. */
  done() { return this.device.queue.onSubmittedWorkDone(); }

  /** Map a staging buffer returned by run(); resolves to spike counts per neuron (copied) and the chunk stamp. */
  async read(st) {
    await st.b.mapAsync(GPUMapMode.READ);
    const counts = new Uint32Array(st.b.getMappedRange().slice(0));
    st.b.unmap();
    st.busy = false;
    return { counts, chunk: st.chunk };
  }

  destroy() { try { this.device.destroy(); } catch (e) { /* already gone */ } }
}
