// Scene layers. Every layer works in MaleCNS EM space (micrometres) under one model matrix (EM -> world, see main.js),
// renders linear HDR light, and shares the COMMON uniforms: depth of field per primitive (ribbon width and point size
// grow with the circle of confusion, energy kept), a soft clip plane ("cut") and a build-up sweep plane ("sweep").
import * as THREE from 'three';

export const COMMON = {
  uRes: { value: new THREE.Vector2(3840, 2160) },  // render target px
  uSS: { value: 2 },                                // render px per output px
  uCocK: { value: 0 },                              // CoC at infinity (output px)
  uFocus: { value: 1000 },                          // focus distance (view depth, um)
  uCocMax: { value: 10 },                           // output px
  uNear: { value: 1 },
  uCut: { value: new THREE.Vector4(0, 0, 0, 1) },   // world plane n.p + d > 0 is visible
  uCutSoft: { value: 1 },
  uSweep: { value: new THREE.Vector4(0, 0, 0, 1) }, // world plane: built where n.p + d > 0
  uSweepP: { value: new THREE.Vector3(1, 1, 0) },   // soft, band width, band gain
  uNearFade: { value: new THREE.Vector2(0, 0) },    // view depth: fully faded below x, full above y
};

const GLSL_COMMON = /* glsl */`
uniform vec2 uRes; uniform float uSS; uniform float uCocK; uniform float uFocus; uniform float uCocMax; uniform float uNear;
uniform vec4 uCut; uniform float uCutSoft; uniform vec4 uSweep; uniform vec3 uSweepP; uniform vec2 uNearFade;
float cocPx(float z) { return min(uCocMax, uCocK * abs(z - uFocus) / max(z, 1e-3)); }
float cutVis(vec3 pw) { return smoothstep(-uCutSoft, uCutSoft, dot(uCut.xyz, pw) + uCut.w); }
float sweepVis(vec3 pw) { return smoothstep(-uSweepP.x, 0.0, dot(uSweep.xyz, pw) + uSweep.w); }
float sweepBand(vec3 pw) { float s = dot(uSweep.xyz, pw) + uSweep.w; return uSweepP.z * exp(-s * s / (uSweepP.y * uSweepP.y)); }
float nearFade(float z) { return uNearFade.y > 0.0 ? smoothstep(uNearFade.x, uNearFade.y, z) : 1.0; }
ivec2 tc2(float i, float w) { return ivec2(int(mod(i, w)), int(floor(i / w))); }
`;

function mat(vs, fs, uniforms, opts = {}) {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: vs, fragmentShader: fs,
    uniforms: Object.assign({}, COMMON, uniforms),
    transparent: opts.additive !== false, depthWrite: !!opts.depthWrite, depthTest: opts.depthTest !== false,
    blending: opts.additive === false ? THREE.NoBlending : THREE.CustomBlending,
    blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
    blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor,
    side: opts.side ?? THREE.FrontSide, toneMapped: false,
  });
}

// ------------------------------------------------------------------------------------------------ shells (glass)
const SHELL_VS = /* glsl */`
${GLSL_COMMON}
out vec3 vN; out vec3 vV; out vec3 vW; out float vZ;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vec4 mv = viewMatrix * w;
  vN = normalize(normalMatrix * normal);
  vV = normalize(-mv.xyz);
  vW = w.xyz; vZ = -mv.z;
  gl_Position = projectionMatrix * mv;
}`;
const SHELL_FS = /* glsl */`
${GLSL_COMMON}
uniform vec3 uTint; uniform vec3 uRimTint; uniform float uFill; uniform float uRim; uniform float uPow; uniform float uOpacity;
uniform vec3 uKey; uniform float uSpec; uniform float uBand;
in vec3 vN; in vec3 vV; in vec3 vW; in float vZ;
layout(location = 0) out highp vec4 outColor;
void main() {
  vec3 N = normalize(vN); vec3 V = normalize(vV);
  if (!gl_FrontFacing) N = -N;
  float ndv = clamp(abs(dot(N, V)), 0.0, 1.0);
  float f = pow(1.0 - ndv, uPow);
  vec3 H = normalize(normalize(uKey) + V);
  float sp = pow(clamp(dot(N, H), 0.0, 1.0), 48.0) * uSpec;
  float vis = cutVis(vW) * sweepVis(vW) * uOpacity;
  vec3 c = uTint * uFill * (0.25 + 0.75 * f) + uRimTint * (f * uRim + sp);
  c += uRimTint * sweepBand(vW) * uBand;
  outColor = vec4(c * vis, 1.0);
}`;
const WIRE_VS = /* glsl */`
${GLSL_COMMON}
out vec3 vW;
void main() { vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`;
const WIRE_FS = /* glsl */`
${GLSL_COMMON}
uniform vec3 uTint; uniform float uOpacity;
in vec3 vW;
layout(location = 0) out highp vec4 outColor;
void main() { outColor = vec4(uTint * uOpacity * cutVis(vW) * sweepVis(vW), 1.0); }`;

export class ShellLayer {
  constructor(pack, toWorld) {
    this.group = new THREE.Group();
    this.parts = {};
    this.uni = {
      uTint: { value: new THREE.Color(0.2, 0.3, 0.45) }, uRimTint: { value: new THREE.Color(0.5, 0.65, 0.85) },
      uFill: { value: 0.02 }, uRim: { value: 0.25 }, uPow: { value: 2.6 }, uOpacity: { value: 1 },
      uKey: { value: new THREE.Vector3(-0.4, 0.7, 0.6) }, uSpec: { value: 0.0 }, uBand: { value: 0 },
    };
    this.wuni = { uTint: { value: new THREE.Color(0.3, 0.4, 0.5) }, uOpacity: { value: 0 } };
    this.mat = mat(SHELL_VS, SHELL_FS, this.uni, { side: THREE.DoubleSide });
    this.wmat = mat(WIRE_VS, WIRE_FS, this.wuni);
    for (const p of pack.meta.parts) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(pack.a[p.name + '_pos'], 3));
      g.setAttribute('normal', new THREE.BufferAttribute(pack.a[p.name + '_nrm'], 3, true));
      g.setIndex(new THREE.BufferAttribute(pack.a[p.name + '_idx'], 1));
      const m = new THREE.Mesh(g, this.mat);
      m.matrixAutoUpdate = false; m.matrix.copy(toWorld); m.frustumCulled = false; m.renderOrder = 1;
      this.group.add(m);
      this.parts[p.name] = { mesh: m, geo: g };
    }
  }
  addWire(packCoarse, toWorld) {
    this.wire = {};
    for (const p of packCoarse.meta.parts) {
      const idx = packCoarse.a[p.name + '_idx'];
      const set = new Set();
      const e = [];
      for (let i = 0; i < idx.length; i += 3) {
        for (const [a, b] of [[idx[i], idx[i + 1]], [idx[i + 1], idx[i + 2]], [idx[i + 2], idx[i]]]) {
          const k = a < b ? a * 4194304 + b : b * 4194304 + a;
          if (!set.has(k)) { set.add(k); e.push(a, b); }
        }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(packCoarse.a[p.name + '_pos'], 3));
      g.setIndex(new THREE.BufferAttribute(Uint32Array.from(e), 1));
      const m = new THREE.LineSegments(g, this.wmat);
      m.matrixAutoUpdate = false; m.matrix.copy(toWorld); m.frustumCulled = false; m.renderOrder = 2;
      this.group.add(m);
      this.wire[p.name] = m;
    }
  }
  show(parts) { for (const [k, v] of Object.entries(this.parts)) v.mesh.visible = !parts || parts.includes(k); }
}

// ------------------------------------------------------------------------------------------------ fibres (ribbons)
const FIB_VS = /* glsl */`
${GLSL_COMMON}
uniform highp usampler2D tNodes; uniform sampler2D tNeu; uniform sampler2D tSpk; uniform sampler2D tSpkCol; uniform sampler2D tAux;
uniform float uStep; uniform float uWidth; uniform float uDepthCue;
in vec2 corner; in float aNode; in float aPar; in float aNid;
out vec3 vBase; out vec4 vSpkCol; out vec4 vAges; out float vD; out float vEdge; out float vHalf; out float vEnergy;
out float vVis; out float vGain; out vec3 vW;
void main() {
  uvec4 A = texelFetch(tNodes, tc2(aNode, 2048.0), 0);
  uvec4 B = texelFetch(tNodes, tc2(aPar, 2048.0), 0);
  vec4 wa = modelMatrix * vec4(vec3(A.xyz) * uStep, 1.0);
  vec4 wb = modelMatrix * vec4(vec3(B.xyz) * uStep, 1.0);
  vec4 va = viewMatrix * wa; vec4 vb = viewMatrix * wb;
  float da = float(A.w) * 0.1, db = float(B.w) * 0.1;
  float nz = -uNear * 1.02;
  bool ba = va.z > nz, bb = vb.z > nz;
  vec4 neu = texelFetch(tNeu, tc2(aNid, 2048.0), 0);
  if ((ba && bb) || neu.a <= 0.0 && neu.r + neu.g + neu.b <= 0.0) { gl_Position = vec4(0.0, 0.0, -2.0, 1.0); return; }
  if (ba) { float f = (nz - va.z) / (vb.z - va.z); va = mix(va, vb, f); da = mix(da, db, f); wa = mix(wa, wb, f); }
  if (bb) { float f = (nz - vb.z) / (va.z - vb.z); vb = mix(vb, va, f); db = mix(db, da, f); wb = mix(wb, wa, f); }
  vec4 ca = projectionMatrix * va; vec4 cb = projectionMatrix * vb;
  vec2 sa = ca.xy / ca.w * 0.5 * uRes; vec2 sb = cb.xy / cb.w * 0.5 * uRes;
  vec2 d = sb - sa; float L = length(d);
  vec2 dir = L > 1e-4 ? d / L : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);
  bool isA = corner.x < 0.5;
  float z = isA ? -va.z : -vb.z;
  float w0 = uWidth * uSS * texelFetch(tAux, tc2(aNid, 2048.0), 0).x;
  float w = max(w0, cocPx(z) * uSS);
  float ext = 0.5 * w + 1.0;
  vec4 c = isA ? ca : cb;
  c.xy += nrm * corner.y * ext / (0.5 * uRes) * c.w;
  gl_Position = c;
  vEdge = corner.y * ext; vHalf = 0.5 * w; vEnergy = w0 / w;
  vD = isA ? da : db;
  vBase = neu.rgb; vGain = neu.a;
  vSpkCol = texelFetch(tSpkCol, tc2(aNid, 2048.0), 0);
  vAges = texelFetch(tSpk, tc2(aNid, 2048.0), 0);
  vec3 pw = isA ? wa.xyz : wb.xyz;
  vW = pw;
  float dc = uDepthCue > 0.0 ? clamp(1.0 - uDepthCue * (z - uFocus) / max(uFocus, 1.0), 0.3, 1.35) : 1.0;
  vVis = cutVis(pw) * sweepVis(pw) * nearFade(z) * dc;
}`;
const FIB_FS = /* glsl */`
${GLSL_COMMON}
uniform float uBase; uniform float uSpeed; uniform float uPulseW; uniform float uPulseDecay; uniform float uGlowDecay;
uniform float uPulseGain; uniform float uGlowGain; uniform float uBandGain;
in vec3 vBase; in vec4 vSpkCol; in vec4 vAges; in float vD; in float vEdge; in float vHalf; in float vEnergy;
in float vVis; in float vGain; in vec3 vW;
layout(location = 0) out highp vec4 outColor;
float pulse(float a) {
  if (a < 0.0 || a > 30.0) return 0.0;
  float x = (vD - a * uSpeed) / uPulseW;
  return exp(-x * x) * exp(-a / uPulseDecay);
}
void main() {
  float e = abs(vEdge);
  float box = clamp(vHalf + 0.5 - e, 0.0, 1.0);
  float soft = 1.0 - smoothstep(vHalf * 0.15, vHalf + 1.0, e);
  float prof = mix(box, soft, smoothstep(2.0, 10.0, vHalf * 2.0)) * vEnergy * vVis;
  if (prof <= 0.0) discard;
  float p = pulse(vAges.x) + pulse(vAges.y) + pulse(vAges.z) + pulse(vAges.w);
  float g = 0.0;
  for (int k = 0; k < 4; k++) { float a = vAges[k]; if (a >= 0.0 && a < 30.0) g += exp(-a / uGlowDecay); }
  vec3 c = vBase * uBase + vSpkCol.rgb * vGain * (p * uPulseGain + g * vSpkCol.a * uGlowGain);
  c += vec3(0.75, 0.88, 1.0) * sweepBand(vW) * uBandGain;
  outColor = vec4(c * prof, 1.0);
}`;

export class FibreLayer {
  constructor(pack, toWorld) {
    const A = pack.a;
    this.meta = pack.meta;
    this.rows = A.rows; this.body = A.body; this.why = A.why; this.noff = A.noff;
    const nNodes = A.pos.length / 3;
    this.nNodes = nNodes;
    this.M = this.rows.length;
    const W = 2048, Hn = Math.ceil(nNodes / W);
    const tex = new Uint16Array(W * Hn * 4);
    for (let i = 0; i < nNodes; i++) {
      tex[i * 4] = A.pos[i * 3]; tex[i * 4 + 1] = A.pos[i * 3 + 1]; tex[i * 4 + 2] = A.pos[i * 3 + 2]; tex[i * 4 + 3] = A.dist[i];
    }
    this.tNodes = new THREE.DataTexture(tex, W, Hn, THREE.RGBAIntegerFormat, THREE.UnsignedShortType);
    this.tNodes.internalFormat = 'RGBA16UI';
    this.tNodes.needsUpdate = true;
    const Hm = Math.ceil(this.M / W);
    this.neu = new Float32Array(W * Hm * 4);
    this.spk = new Float32Array(W * Hm * 4).fill(1e3);
    this.spkCol = new Float32Array(W * Hm * 4);
    this.aux = new Float32Array(W * Hm * 4).fill(1);
    const ft = (arr) => { const t = new THREE.DataTexture(arr, W, Hm, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; return t; };
    this.tNeu = ft(this.neu); this.tSpk = ft(this.spk); this.tSpkCol = ft(this.spkCol); this.tAux = ft(this.aux);
    // segments: every node with a parent
    let nSeg = 0;
    for (let i = 0; i < nNodes; i++) if (A.par[i] >= 0) nSeg++;
    const aNode = new Float32Array(nSeg), aPar = new Float32Array(nSeg), aNid = new Float32Array(nSeg);
    this.nodeNeuron = new Uint32Array(nNodes);
    let s = 0;
    for (let k = 0; k < this.M; k++) {
      for (let i = this.noff[k]; i < this.noff[k + 1]; i++) {
        this.nodeNeuron[i] = k;
        if (A.par[i] >= 0) { aNode[s] = i; aPar[s] = A.par[i]; aNid[s] = k; s++; }
      }
    }
    this.nSeg = nSeg;
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('corner', new THREE.BufferAttribute(new Float32Array([0, -1, 1, -1, 0, 1, 1, 1]), 2));
    g.setIndex([0, 1, 2, 2, 1, 3]);
    g.setAttribute('aNode', new THREE.InstancedBufferAttribute(aNode, 1));
    g.setAttribute('aPar', new THREE.InstancedBufferAttribute(aPar, 1));
    g.setAttribute('aNid', new THREE.InstancedBufferAttribute(aNid, 1));
    g.instanceCount = nSeg;
    this.uni = {
      tNodes: { value: this.tNodes }, tNeu: { value: this.tNeu }, tSpk: { value: this.tSpk }, tSpkCol: { value: this.tSpkCol },
      tAux: { value: this.tAux },
      uStep: { value: pack.meta.pos_step_um }, uWidth: { value: 1.0 }, uBase: { value: 0.05 }, uSpeed: { value: 400 },
      uPulseW: { value: 14 }, uPulseDecay: { value: 0.8 }, uGlowDecay: { value: 0.25 }, uPulseGain: { value: 3 },
      uGlowGain: { value: 0.4 }, uBandGain: { value: 0 }, uDepthCue: { value: 0.6 },
    };
    this.mat = mat(FIB_VS, FIB_FS, this.uni);
    this.mesh = new THREE.Mesh(g, this.mat);
    this.mesh.matrixAutoUpdate = false; this.mesh.matrix.copy(toWorld); this.mesh.frustumCulled = false; this.mesh.renderOrder = 3;
    this.rowToFib = new Map();
    for (let k = 0; k < this.M; k++) this.rowToFib.set(this.rows[k], k);
  }
  // per neuron base colour (linear rgb, already x its alpha weight) and spike colour + gains
  setNeuron(k, base, gain, spk, glow, wmul = 1) {
    const o = k * 4;
    this.aux[o] = wmul;
    this.neu[o] = base[0]; this.neu[o + 1] = base[1]; this.neu[o + 2] = base[2]; this.neu[o + 3] = gain;
    this.spkCol[o] = spk[0]; this.spkCol[o + 1] = spk[1]; this.spkCol[o + 2] = spk[2]; this.spkCol[o + 3] = glow;
  }
  commitStyle() { this.tNeu.needsUpdate = true; this.tSpkCol.needsUpdate = true; this.tAux.needsUpdate = true; }
  setAges(k, ages) {
    const o = k * 4;
    for (let j = 0; j < 4; j++) this.spk[o + j] = j < ages.length ? ages[j] : 1e3;
  }
  commitAges() { this.tSpk.needsUpdate = true; }
}

// ------------------------------------------------------------------------------------------------ somata (points)
const SOMA_VS = /* glsl */`
${GLSL_COMMON}
uniform sampler2D tFlash; uniform float uStep; uniform float uSomaUm; uniform float uMinPx; uniform float uFill; uniform float uFillSoft;
uniform vec3 uFamCol[12]; uniform float uFamA[12]; uniform vec3 uFamFlash[12]; uniform float uFlashGain; uniform float uFlashGrow;
uniform float uRegionGain[8]; uniform float uSeedShift;
in float aRow; in float aFam; in float aReg; in float aRank;
out vec3 vCol; out float vR; out float vEnergy;
void main() {
  vec4 w = modelMatrix * vec4(position * uStep, 1.0);
  vec4 v = viewMatrix * w;
  float z = -v.z;
  int fam = int(aFam + 0.5);
  float fl = texelFetch(tFlash, tc2(aRow, 1024.0), 0).r;
  float fillv = smoothstep(aRank, aRank + uFillSoft, uFill);
  float pop = fillv * (1.0 - fillv) * 4.0;
  float vis = cutVis(w.xyz) * sweepVis(w.xyz) * nearFade(z) * fillv * uRegionGain[int(aReg + 0.5)];
  float flash = fl * uFlashGain;
  float px = uSomaUm * projectionMatrix[1][1] * 0.5 * uRes.y / max(z, 1e-3);
  float base = max(px, uMinPx * uSS) * (1.0 + uFlashGrow * min(flash, 3.0));
  float coc = cocPx(z) * uSS;
  float sz = max(base, coc);
  vEnergy = (base * base) / (sz * sz);
  vR = 0.5 * sz;
  gl_PointSize = sz + 2.0;
  vec3 c = uFamCol[fam] * uFamA[fam] * (1.0 + pop * 3.0) + uFamFlash[fam] * flash;
  vCol = c * vis;
  gl_Position = projectionMatrix * v;
  if (vis <= 0.0 || (c.r + c.g + c.b) <= 1e-6) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
}`;
const SOMA_FS = /* glsl */`
${GLSL_COMMON}
in vec3 vCol; in float vR; in float vEnergy;
layout(location = 0) out highp vec4 outColor;
void main() {
  vec2 q = (gl_PointCoord - 0.5) * (2.0 * vR + 2.0);
  float r = length(q);
  float box = clamp(vR + 0.5 - r, 0.0, 1.0);
  float soft = 1.0 - smoothstep(0.0, vR + 1.0, r);
  float prof = mix(box, soft * soft * 1.6, smoothstep(2.0, 8.0, vR));
  if (prof <= 0.0) discard;
  outColor = vec4(vCol * prof * vEnergy, 1.0);
}`;

export class SomaLayer {
  constructor(pack, toWorld) {
    const A = pack.a;
    const N = A.family.length;
    this.N = N;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(A.pos, 3));
    const row = new Float32Array(N), fam = new Float32Array(N), reg = new Float32Array(N), rank = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      row[i] = i; fam[i] = A.family[i];
      reg[i] = A.region[i] === 255 ? 7 : A.region[i];
      let x = (i * 2654435761) >>> 0; x = Math.imul(x ^ (x >>> 15), 0x2c1b3c6d) >>> 0; x = Math.imul(x ^ (x >>> 12), 0x297a2d39) >>> 0;
      rank[i] = ((x ^ (x >>> 15)) >>> 0) / 4294967296;
    }
    // inputs get their own family codes on top of the named groups: motion cells (6) from the input role
    for (let i = 0; i < N; i++) if (fam[i] === 0 && A.role[i] === 1) fam[i] = 6;
    for (let i = 0; i < N; i++) if (fam[i] === 0 && A.role[i] === 2) fam[i] = 5;
    for (let i = 0; i < N; i++) if (fam[i] === 0 && A.role[i] === 3) fam[i] = 7;
    this.fam = fam; this.region = reg; this.rank = rank;
    g.setAttribute('aRow', new THREE.BufferAttribute(row, 1));
    g.setAttribute('aFam', new THREE.BufferAttribute(fam, 1));
    g.setAttribute('aReg', new THREE.BufferAttribute(reg, 1));
    g.setAttribute('aRank', new THREE.BufferAttribute(rank, 1));
    const H = Math.ceil(N / 1024);
    this.flash = new Float32Array(1024 * H);
    this.tFlash = new THREE.DataTexture(this.flash, 1024, H, THREE.RedFormat, THREE.FloatType);
    this.tFlash.needsUpdate = true;
    const z3 = () => Array.from({ length: 12 }, () => new THREE.Color(0, 0, 0));
    this.uni = {
      tFlash: { value: this.tFlash }, uStep: { value: pack.meta.pos_step_um }, uSomaUm: { value: 2.0 }, uMinPx: { value: 0.9 },
      uFill: { value: 2 }, uFillSoft: { value: 0.02 }, uFamCol: { value: z3() }, uFamA: { value: new Array(12).fill(0) },
      uFamFlash: { value: z3() }, uFlashGain: { value: 1 }, uFlashGrow: { value: 0.6 }, uRegionGain: { value: new Array(8).fill(1) },
      uSeedShift: { value: 0 },
    };
    this.mat = mat(SOMA_VS, SOMA_FS, this.uni);
    this.points = new THREE.Points(g, this.mat);
    this.points.matrixAutoUpdate = false; this.points.matrix.copy(toWorld); this.points.frustumCulled = false; this.points.renderOrder = 4;
    this.pos = A.pos; this.step = pack.meta.pos_step_um;
  }
  em(i) { return [this.pos[i * 3] * this.step, this.pos[i * 3 + 1] * this.step, this.pos[i * 3 + 2] * this.step]; }
  commit() { this.tFlash.needsUpdate = true; }
}

// ------------------------------------------------------------------------------------------------ key neurons (meshes)
const MESH_VS = /* glsl */`
${GLSL_COMMON}
in float aFlow;
out vec3 vN; out vec3 vV; out vec3 vW; out float vFlow; out float vZ;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vec4 mv = viewMatrix * w;
  vN = normalize(normalMatrix * normal);
  vV = normalize(-mv.xyz);
  vW = w.xyz; vFlow = aFlow; vZ = -mv.z;
  gl_Position = projectionMatrix * mv;
}`;
const MESH_FS = /* glsl */`
${GLSL_COMMON}
uniform vec3 uColor; uniform vec3 uRimCol; uniform float uCore; uniform float uRim; uniform float uRimPow; uniform float uIntensity;
uniform vec3 uKeyDir; uniform float uAges[8]; uniform float uSpeed; uniform float uPulseW; uniform float uPulseDecay;
uniform float uGlowDecay; uniform float uPulseGain; uniform float uGlowGain; uniform vec3 uSpkCol; uniform float uOpacity;
uniform float uReveal; uniform float uRevealSoft; uniform vec3 uRevealCol;
uniform float uFillOn; uniform vec3 uSomaC; uniform float uSomaR; uniform float uFill; uniform vec3 uUp; uniform vec3 uFillCol;
uniform float uFillGain; uniform float uFlowMax;
uniform vec3 uActCol; uniform float uActTint; uniform float uTintFloor; uniform float uTintDecay;
in vec3 vN; in vec3 vV; in vec3 vW; in float vFlow; in float vZ;
layout(location = 0) out highp vec4 outColor;
void main() {
  float rv = 1.0;
  float edge = 0.0;
  if (uReveal < 1e8) {
    rv = 1.0 - smoothstep(uReveal - uRevealSoft, uReveal, vFlow);
    if (rv <= 0.001) discard;
    edge = exp(-pow((vFlow - uReveal + 0.5 * uRevealSoft) / max(uRevealSoft, 1e-3), 2.0));
  }
  float vis = cutVis(vW) * sweepVis(vW) * nearFade(vZ);
  if (vis <= 0.001) discard;
  vec3 N = normalize(vN); vec3 V = normalize(vV);
  if (!gl_FrontFacing) N = -N;
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float rim = pow(1.0 - ndv, uRimPow);
  float key = clamp(dot(N, normalize(uKeyDir)) * 0.5 + 0.5, 0.0, 1.0);
  float fill = clamp(dot(N, normalize(vec3(0.5, -0.6, 0.4))) * 0.5 + 0.5, 0.0, 1.0);
  // spikes first: the pulse, the glow, and (fix round 1) the activity tint: behind each spike front the surface turns
  // from its idle colour to its active colour (a read-out neuron is neutral at rest and takes its button colour while it
  // fires); the tint fades with uTintDecay after the last spike and never drops below uTintFloor (the "named" state)
  float p = 0.0, g = 0.0, act = 0.0;
  for (int k = 0; k < 8; k++) {
    float a = uAges[k];
    if (a < 0.0 || a > 30.0) continue;
    float x = (vFlow - a * uSpeed) / uPulseW;
    p += exp(-x * x) * exp(-a / uPulseDecay);
    g += exp(-a / uGlowDecay);
    act += smoothstep(-uPulseW, 0.5 * uPulseW, a * uSpeed - vFlow) * exp(-a / max(uTintDecay, 1e-3));
  }
  float tint = clamp(max(uTintFloor, act * uActTint), 0.0, 1.0);
  vec3 bc = mix(uColor, uActCol, tint);
  vec3 rc = mix(uRimCol, uActCol, tint);
  vec3 c = bc * uCore * (0.08 + 0.92 * pow(key, 1.7)) * (0.45 + 0.55 * ndv)
         + bc * uCore * 0.18 * fill * vec3(0.75, 0.85, 1.0)
         + rc * rim * uRim;
  c *= uIntensity;
  c += uSpkCol * (p * uPulseGain + g * uGlowGain);
  if (uFillOn > 0.5) {
    float ds = distance(vW, uSomaC);
    float inS = 1.0 - smoothstep(uSomaR * 0.85, uSomaR * 1.2, ds);
    float h = dot(vW - uSomaC, normalize(uUp)) / uSomaR;
    float lev = uFill * 2.2 - 1.1;
    float filled = 1.0 - smoothstep(lev - 0.05, lev + 0.05, h);
    float men = exp(-pow((h - lev) / 0.05, 2.0)) * step(0.02, uFill) * step(uFill, 0.98);
    float shade = 0.35 + 0.65 * pow(key, 1.2);
    c += inS * uFillCol * (filled * uFillGain * shade + men * uFillGain * 0.45);
  }
  c += uRevealCol * edge * 2.0;
  outColor = vec4(c * vis * uOpacity * rv, 1.0);
}`;

export class MeshNeuron {
  // pack: a meshes BRP; i: the neuron's index inside it
  constructor(pack, i, toWorld, opts = {}) {
    const A = pack.a;
    this.info = pack.meta.neurons[i];
    const v0 = A.vert_off[i], v1 = A.vert_off[i + 1], i0 = A.idx_off[i], i1 = A.idx_off[i + 1];
    const s0 = A.skel_off[i], s1 = A.skel_off[i + 1];
    this.nv = v1 - v0;
    const pos = A.pos.subarray(v0 * 3, v1 * 3);
    const nrm = A.nrm.subarray(v0 * 3, v1 * 3);
    const idx = new Uint32Array(i1 - i0);
    for (let k = 0; k < idx.length; k++) idx[k] = A.idx[i0 + k] - v0;
    this.vskel = new Uint32Array(this.nv);
    for (let k = 0; k < this.nv; k++) this.vskel[k] = A.vskel[v0 + k] - s0;
    this.skPos = A.skel_pos.subarray(s0 * 3, s1 * 3);
    this.skPar = new Int32Array(s1 - s0);
    for (let k = 0; k < this.skPar.length; k++) this.skPar[k] = A.skel_par[s0 + k] < 0 ? -1 : A.skel_par[s0 + k] - s0;
    this.skRad = A.skel_rad.subarray(s0, s1);
    this.skDist = A.skel_dist.subarray(s0, s1);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3, true));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    this.flow = new Float32Array(this.nv);
    g.setAttribute('aFlow', new THREE.BufferAttribute(this.flow, 1));
    this.geo = g;
    this.uni = {
      uColor: { value: new THREE.Color(1, 1, 1) }, uRimCol: { value: new THREE.Color(1, 1, 1) }, uCore: { value: 0.5 },
      uRim: { value: 0.6 }, uRimPow: { value: 2.2 }, uIntensity: { value: 1 }, uKeyDir: { value: new THREE.Vector3(-0.35, 0.8, 0.5) },
      uAges: { value: new Array(8).fill(1e3) }, uSpeed: { value: 300 }, uPulseW: { value: 10 }, uPulseDecay: { value: 0.8 },
      uGlowDecay: { value: 0.3 }, uPulseGain: { value: 4 }, uGlowGain: { value: 0.5 }, uSpkCol: { value: new THREE.Color(1, 1, 1) },
      uOpacity: { value: 1 }, uReveal: { value: 1e9 }, uRevealSoft: { value: 8 }, uRevealCol: { value: new THREE.Color(0, 0, 0) },
      uFillOn: { value: 0 }, uSomaC: { value: new THREE.Vector3() }, uSomaR: { value: 6 }, uFill: { value: 0 }, uUp: { value: new THREE.Vector3(0, 1, 0) },
      uFillCol: { value: new THREE.Color(1, 1, 1) }, uFillGain: { value: 1 }, uFlowMax: { value: 1 },
      uActCol: { value: new THREE.Color(1, 1, 1) }, uActTint: { value: 0 }, uTintFloor: { value: 0 }, uTintDecay: { value: 0.8 },
    };
    this.opaque = opts.opaque !== false;
    this.mat = mat(MESH_VS, MESH_FS, this.uni, this.opaque ? { additive: false, depthWrite: true, side: THREE.DoubleSide }
      : { side: THREE.DoubleSide });
    this.mesh = new THREE.Mesh(g, this.mat);
    this.mesh.matrixAutoUpdate = false; this.mesh.matrix.copy(toWorld); this.mesh.frustumCulled = false;
    this.mesh.renderOrder = this.opaque ? 0 : 5;
    this.setOrigin(null);
  }
  // spike travel coordinate: path distance along the skeleton from the origin node (default: the soma root);
  // `inward` = [node ids]: those subtrees count negative (signals run in from the dendrite tips, then out)
  setOrigin(originEm, opts = {}) {
    const n = this.skPar.length;
    let o = -1;
    if (originEm) {
      let best = 1e30;
      for (let k = 0; k < n; k++) {
        const dx = this.skPos[k * 3] - originEm[0], dy = this.skPos[k * 3 + 1] - originEm[1], dz = this.skPos[k * 3 + 2] - originEm[2];
        const d = dx * dx + dy * dy + dz * dz;
        if (d < best) { best = d; o = k; }
      }
    }
    const dist = new Float32Array(n);
    if (o < 0) { dist.set(this.skDist); } else {
      const adjS = new Int32Array(n + 1);
      for (let k = 0; k < n; k++) { const p = this.skPar[k]; if (p >= 0) { adjS[k + 1]++; adjS[p + 1]++; } }
      for (let k = 0; k < n; k++) adjS[k + 1] += adjS[k];
      const fill = adjS.slice(0, n), adj = new Int32Array(adjS[n]);
      for (let k = 0; k < n; k++) { const p = this.skPar[k]; if (p >= 0) { adj[fill[k]++] = p; adj[fill[p]++] = k; } }
      dist.fill(-1);
      const q = new Int32Array(n);
      let h = 0, t = 0;
      q[t++] = o; dist[o] = 0;
      while (h < t) {
        const u = q[h++];
        for (let j = adjS[u]; j < adjS[u + 1]; j++) {
          const v = adj[j];
          if (dist[v] < 0) {
            const dx = this.skPos[v * 3] - this.skPos[u * 3], dy = this.skPos[v * 3 + 1] - this.skPos[u * 3 + 1], dz = this.skPos[v * 3 + 2] - this.skPos[u * 3 + 2];
            dist[v] = dist[u] + Math.hypot(dx, dy, dz);
            q[t++] = v;
          }
        }
      }
      for (let k = 0; k < n; k++) if (dist[k] < 0) dist[k] = 0;
    }
    if (opts.invert) { let dm = 0; for (let k = 0; k < n; k++) dm = Math.max(dm, dist[k]); for (let k = 0; k < n; k++) dist[k] = dm - dist[k]; }
    this.nodeDist = dist;
    let mx = 0;
    for (let k = 0; k < this.nv; k++) { this.flow[k] = dist[this.vskel[k]] + (opts.offset || 0); if (this.flow[k] > mx) mx = this.flow[k]; }
    this.flowMax = mx;
    this.uni.uFlowMax.value = mx;
    this.geo.attributes.aFlow.needsUpdate = true;
    this.originNode = o;
  }
  // the root (soma) node position in EM um
  rootEm() { let r = 0; for (let k = 0; k < this.skPar.length; k++) if (this.skPar[k] < 0) { r = k; break; } return [this.skPos[r * 3], this.skPos[r * 3 + 1], this.skPos[r * 3 + 2]]; }
  bboxEm() {
    const p = this.skPos, lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (let k = 0; k < p.length; k += 3) for (let j = 0; j < 3; j++) { lo[j] = Math.min(lo[j], p[k + j]); hi[j] = Math.max(hi[j], p[k + j]); }
    return [lo, hi];
  }
}

// ------------------------------------------------------------------------------------------------ contact points
const SYN_VS = /* glsl */`
${GLSL_COMMON}
in vec3 aPos; in float aLit;
uniform float uT; uniform float uRadius; uniform float uDim; uniform float uPop;
out vec3 vN; out vec3 vV; out float vB; out vec3 vW;
void main() {
  float age = uT - aLit;
  float lit = smoothstep(0.0, 0.06, age);
  float pop = age > 0.0 ? 1.0 + uPop * exp(-age / 0.12) : 1.0;
  float sc = uRadius * mix(uDim > 0.0 ? 0.7 : 0.0, 1.0, lit) * pop;
  vec4 w = modelMatrix * vec4(aPos + position * sc, 1.0);
  vec4 mv = viewMatrix * w;
  vN = normalize(normalMatrix * normal);
  vV = normalize(-mv.xyz);
  vB = mix(uDim, 1.0, lit) * (age > 0.0 ? 1.0 + 3.0 * exp(-age / 0.18) : 1.0);
  vW = w.xyz;
  gl_Position = projectionMatrix * mv;
}`;
const SYN_FS = /* glsl */`
${GLSL_COMMON}
uniform vec3 uCol; uniform vec3 uCore; uniform float uGain;
in vec3 vN; in vec3 vV; in float vB; in vec3 vW;
layout(location = 0) out highp vec4 outColor;
void main() {
  float ndv = clamp(abs(dot(normalize(vN), normalize(vV))), 0.0, 1.0);
  vec3 c = mix(uCol, uCore, pow(ndv, 2.0)) * (0.35 + 0.65 * ndv) * vB * uGain;
  outColor = vec4(c * cutVis(vW), 1.0);
}`;

export class SynapseLayer {
  constructor(sites, toWorld) {
    const n = sites.length;
    const base = new THREE.IcosahedronGeometry(1, 3);
    const g = new THREE.InstancedBufferGeometry();
    g.index = base.index;
    g.setAttribute('position', base.attributes.position);
    g.setAttribute('normal', base.attributes.normal);
    const aPos = new Float32Array(n * 3), aLit = new Float32Array(n).fill(1e9);
    for (let i = 0; i < n; i++) { aPos[i * 3] = sites[i][0]; aPos[i * 3 + 1] = sites[i][1]; aPos[i * 3 + 2] = sites[i][2]; }
    g.setAttribute('aPos', new THREE.InstancedBufferAttribute(aPos, 3));
    this.aLit = new THREE.InstancedBufferAttribute(aLit, 1);
    g.setAttribute('aLit', this.aLit);
    g.instanceCount = n;
    this.uni = { uT: { value: 0 }, uRadius: { value: 0.3 }, uDim: { value: 0.0 }, uPop: { value: 0.6 },
      uCol: { value: new THREE.Color(1, 1, 1) }, uCore: { value: new THREE.Color(1, 1, 1) }, uGain: { value: 3 } };
    this.mat = mat(SYN_VS, SYN_FS, this.uni, { additive: false, depthWrite: true });
    this.mesh = new THREE.Mesh(g, this.mat);
    this.mesh.matrixAutoUpdate = false; this.mesh.matrix.copy(toWorld); this.mesh.frustumCulled = false; this.mesh.renderOrder = 0;
    this.n = n;
  }
  setTimes(times) { for (let i = 0; i < this.n; i++) this.aLit.array[i] = times[i]; this.aLit.needsUpdate = true; }
}
