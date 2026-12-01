// Extra layers for the BR-D/E/F/H/G/I takes (added 2026-11-04, second render step). Everything here is off unless a
// take asks for it, so the earlier takes render exactly as before.
//   WireLayer   the "our code" wire (DESIGN.md: hatching = our code): a tube along a curve, filled with screen-space
//               diagonal hatching (white 55 %, 2 px every 11 px) and a crisp 1.5 px edge; pulses run down it while our
//               code drives; it can be snipped (the gap opens, the outer piece pulls back out of frame, the piece left on
//               the cells turns into a dashed outline and fades: "dashed and struck = removed").
//   GraphLayer  BR-I: a small real subgraph drawn as hairline links between neurons; every link's far end can move to
//               its partner in a degree-preserving shuffle (staggered, eased), nodes can dim, one node can be isolated.
//   Overlay     screen-space marks drawn with Canvas 2D at projected 3D anchors (rings, viewfinder brackets, X marks,
//               tally ticks), composited after the tone curve so they stay crisp: no text (labels are the kit's job).
import * as THREE from 'three';
import { COMMON } from './layers.js';
import { env, clamp, EASE, hash01 } from './util.js';

const GLSL_COMMON = /* glsl */`
uniform vec2 uRes; uniform float uSS; uniform float uCocK; uniform float uFocus; uniform float uCocMax; uniform float uNear;
uniform vec4 uCut; uniform float uCutSoft; uniform vec4 uSweep; uniform vec3 uSweepP; uniform vec2 uNearFade;
float cocPx(float z) { return min(uCocMax, uCocK * abs(z - uFocus) / max(z, 1e-3)); }
float cutVis(vec3 pw) { return smoothstep(-uCutSoft, uCutSoft, dot(uCut.xyz, pw) + uCut.w); }
`;

function shader(vs, fs, uniforms, opts) {
  const over = !!opts.over;
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: vs, fragmentShader: fs, uniforms: Object.assign({}, COMMON, uniforms),
    transparent: !opts.opaque, depthWrite: !!opts.opaque, depthTest: true,
    blending: opts.opaque ? THREE.NoBlending : THREE.CustomBlending,
    blendEquation: THREE.AddEquation, blendSrc: over ? THREE.SrcAlphaFactor : THREE.OneFactor,
    blendDst: over ? THREE.OneMinusSrcAlphaFactor : THREE.OneFactor,
    blendSrcAlpha: THREE.OneFactor, blendDstAlpha: over ? THREE.OneMinusSrcAlphaFactor : THREE.OneFactor,
    side: opts.side ?? THREE.DoubleSide, toneMapped: false,
  });
}

// ------------------------------------------------------------------------------------------------ the "our code" wire
const WIRE_VS = /* glsl */`
${GLSL_COMMON}
in float aS;
out vec3 vN; out vec3 vV; out vec3 vW; out float vS; out float vZ;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vec4 mv = viewMatrix * w;
  vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); vW = w.xyz; vS = aS; vZ = -mv.z;
  gl_Position = projectionMatrix * mv;
}`;
const WIRE_FS = /* glsl */`
${GLSL_COMMON}
uniform vec2 uShow; uniform float uGhost; uniform float uFade; uniform vec3 uBody; uniform float uHatch; uniform float uEdge;
uniform float uLen; uniform float uDash; uniform vec4 uPulse; uniform float uPulseGain; uniform float uTipGlow; uniform vec3 uTipCol;
uniform float uFlow; uniform float uT;
in vec3 vN; in vec3 vV; in vec3 vW; in float vS; in float vZ;
layout(location = 0) out highp vec4 outColor;
void main() {
  if (vS < uShow.x || vS > uShow.y) discard;
  vec3 N = normalize(vN); vec3 V = normalize(vV);
  float ndv = clamp(abs(dot(N, V)), 0.0, 1.0);
  float u = sqrt(max(0.0, 1.0 - ndv * ndv));                // 0 on the axis, 1 at the silhouette
  float pxToSil = (1.0 - u) / max(fwidth(u), 1e-4);           // render px to the silhouette
  float edge = 1.0 - smoothstep(1.5 * uSS - 0.6, 1.5 * uSS + 0.6, pxToSil);
  // screen-space hatching: 45 deg lines, 2 output px wide every 11 px (the kit's "our code" pattern)
  float d = (gl_FragCoord.x - gl_FragCoord.y) / uSS * 0.70710678 + uFlow;
  float f = mod(d, 11.0);
  float hatch = smoothstep(0.0, 0.9, f) * (1.0 - smoothstep(2.0, 2.9, f));
  // pulses running down the wire (s units), a soft glow at the tip while it drives
  float p = 0.0;
  for (int k = 0; k < 4; k++) { float c = uPulse[k]; if (c > -1.0) { float x = (vS - c) * uLen / 6.0; p += exp(-x * x); } }
  float tip = exp(-pow((1.0 - vS) * uLen / 5.0, 2.0)) * uTipGlow;
  vec3 c;
  if (uGhost > 0.5) {
    // removed piece: dashed outline only
    float dash = step(0.5, fract(vS * uLen / uDash));
    c = vec3(1.0) * edge * uEdge * dash;
  } else {
    c = uBody + vec3(1.0) * hatch * uHatch * (1.0 - edge) + vec3(1.0) * edge * uEdge;
    c += vec3(1.0) * p * uPulseGain + uTipCol * tip;
  }
  outColor = vec4(c * uFade * cutVis(vW), 1.0);
}`;

export class WireLayer {
  // spec: {points: [[x, y, z] EM um, ...], radius (um), tip (fraction of the length that tapers), segs}
  constructor(spec, toWorld) {
    this.spec = spec;
    const pts = spec.points.map((p) => toWorld(p));
    const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
    this.curve = curve;
    const T = spec.segs || 600, R = 20;
    const len = curve.getLength();
    this.len = len;
    const frames = curve.computeFrenetFrames(T, false);
    const pos = [], nrm = [], sArr = [], idx = [];
    const r0 = spec.radius || 3.0, tipF = spec.tip ?? 0.06, tipR = spec.tipR ?? 0.22;
    for (let i = 0; i <= T; i++) {
      const s = i / T;
      const P = curve.getPointAt(s);
      const Nn = frames.normals[i], B = frames.binormals[i];
      const x = clamp((1 - s) / Math.max(tipF, 1e-6), 0, 1);
      const r = r0 * (tipR + (1 - tipR) * (x * x * (3 - 2 * x)));
      for (let j = 0; j <= R; j++) {
        const a = (j / R) * Math.PI * 2;
        const n = new THREE.Vector3().addScaledVector(Nn, Math.cos(a)).addScaledVector(B, Math.sin(a)).normalize();
        pos.push(P.x + n.x * r, P.y + n.y * r, P.z + n.z * r);
        nrm.push(n.x, n.y, n.z);
        sArr.push(s);
      }
    }
    for (let i = 0; i < T; i++) for (let j = 0; j < R; j++) {
      const a = i * (R + 1) + j, b = (i + 1) * (R + 1) + j;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(nrm, 3));
    g.setAttribute('aS', new THREE.Float32BufferAttribute(sArr, 1));
    g.setIndex(idx);
    const mk = () => ({ uShow: { value: new THREE.Vector2(0, 1) }, uGhost: { value: 0 }, uFade: { value: 1 },
      uBody: { value: new THREE.Color(0.004, 0.006, 0.009) }, uHatch: { value: 0.18 }, uEdge: { value: 0.55 }, uLen: { value: len },
      uDash: { value: 9.0 }, uPulse: { value: new THREE.Vector4(-9, -9, -9, -9) }, uPulseGain: { value: 1.2 }, uTipGlow: { value: 0 },
      uTipCol: { value: new THREE.Color(1, 1, 1) }, uFlow: { value: 0 }, uT: { value: 0 } });
    this.uS = mk(); this.uG = mk(); this.uG.uGhost.value = 1;
    this.solid = new THREE.Mesh(g, shader(WIRE_VS, WIRE_FS, this.uS, { opaque: true }));
    this.ghost = new THREE.Mesh(g, shader(WIRE_VS, WIRE_FS, this.uG, { opaque: false }));
    for (const m of [this.solid, this.ghost]) { m.frustumCulled = false; m.matrixAutoUpdate = false; }
    this.solid.renderOrder = 0; this.ghost.renderOrder = 6;
    this.group = new THREE.Group();
    this.group.add(this.solid, this.ghost);
  }
  // world position at curve parameter s (for tracking)
  at(s) { return this.curve.getPointAt(clamp(s, 0, 1)); }
  update(t) {
    const S = this.spec;
    // reveal: the wire plugs in from outside (s grows from 0 to 1)
    const reveal = env(S.reveal ?? 1, t, 1);
    const fade = env(S.fade ?? 1, t, 1);
    const drive = env(S.drive ?? 0, t, 0);       // 0..1: our code driving (pulses + tip glow)
    let solidEnd = reveal, ghostA = 2, ghostB = 2, ghostFade = 0;
    const C = S.snip;
    if (C && t >= C.t) {
      const k = (t - C.t);
      const gap = (C.gap ?? 0.02) * EASE.outExpo(clamp(k / 0.35, 0, 1));
      const pull = EASE.inOutCubic(clamp((k - (C.pullDelay ?? 0.25)) / (C.pullDur ?? 0.9), 0, 1));
      solidEnd = Math.min(reveal, (C.s - gap) * (1 - pull));
      ghostA = C.s + gap;
      ghostB = reveal;
      ghostFade = 1 - EASE.inCubic(clamp((k - (C.fadeDelay ?? 0.5)) / (C.fadeDur ?? 0.9), 0, 1));
    }
    this.uS.uShow.value.set(0, solidEnd);
    this.uG.uShow.value.set(ghostA, ghostB);
    this.uS.uFade.value = fade;
    this.uG.uFade.value = fade * ghostFade;
    this.solid.visible = solidEnd > 0.0005 && fade > 0.001;
    this.ghost.visible = ghostB > ghostA && ghostFade * fade > 0.001;
    // pulses: launched every `every` s while driving, travelling s += speed per s
    const P = S.pulses || {};
    const every = P.every ?? 0.32, speed = P.speed ?? 0.9;
    const arr = [-9, -9, -9, -9];
    if (P.t0 !== undefined) {
      let j = 0;
      const tEnd = P.t1 ?? 1e9;
      for (let n = Math.floor((t - P.t0) / every); n >= 0 && j < 4; n--) {
        const tl = P.t0 + n * every;
        if (tl > tEnd) continue;
        const s = (t - tl) * speed;
        if (s >= 0 && s <= 1.05) arr[j++] = s;
        else if (s > 1.05) break;
      }
    }
    this.uS.uPulse.value.set(arr[0], arr[1], arr[2], arr[3]);
    this.uS.uTipGlow.value = drive * (S.tipGlow ?? 1.6);
    this.uS.uHatch.value = (S.hatch ?? 0.18) * (1 + 0.6 * drive);
    this.uS.uEdge.value = S.edge ?? 0.55;
    this.uG.uEdge.value = S.edge ?? 0.55;
    this.uS.uFlow.value = drive > 0 ? -(t * (S.flow ?? 0)) : 0;
    if (S.tipColour) this.uS.uTipCol.value.copy(S._tipCol);
  }
}

// ------------------------------------------------------------------------------------------------ BR-I graph
const LINK_VS = /* glsl */`
${GLSL_COMMON}
in vec2 corner;             // x: s along the link 0..1, y: side -1 / 1
in vec3 aA; in vec3 aB; in vec3 aC; in vec4 aP;   // src, old dst, new dst; aP: t0 (reroute start), cls, bulge seed, dur
in vec3 aBend; in float aQ;
uniform float uT; uniform float uWidth; uniform float uLift; uniform float uWc[6];
out float vEdge; out float vHalf; out float vCls; out float vS; out float vMove; out vec3 vW; out float vQ; out float vU;
vec3 endAt(float t) {
  float u = clamp((t - aP.x) / max(aP.w, 1e-3), 0.0, 1.0);
  // ease-in-out with a small overshoot at the landing (a snap, not a float)
  float e = u < 0.5 ? 4.0 * u * u * u : 1.0 - pow(-2.0 * u + 2.0, 3.0) / 2.0;
  float lift = sin(3.14159265 * u);
  vec3 mid = mix(aB, aC, 0.5) + aBend * length(aC - aB) * 0.35 * uLift;
  // quadratic path old -> lifted mid -> new
  vec3 p = (1.0 - e) * (1.0 - e) * aB + 2.0 * (1.0 - e) * e * mid + e * e * aC;
  return p;
}
vec3 curveAt(vec3 A, vec3 E, float s, float slack) {
  vec3 d = E - A; float L = length(d);
  vec3 K = 0.5 * (A + E) + aBend * L * (0.16 + 0.22 * slack);
  return (1.0 - s) * (1.0 - s) * A + 2.0 * (1.0 - s) * s * K + s * s * E;
}
void main() {
  float u = clamp((uT - aP.x) / max(aP.w, 1e-3), 0.0, 1.0);
  float slack = sin(3.14159265 * u);
  vec3 E = endAt(uT);
  float s = corner.x;
  float ds = 1.0 / 48.0;
  vec3 pa = curveAt(aA, E, max(0.0, s - ds), slack), pb = curveAt(aA, E, min(1.0, s + ds), slack), pc = curveAt(aA, E, s, slack);
  vec4 wa = modelMatrix * vec4(pa, 1.0), wb = modelMatrix * vec4(pb, 1.0), wc = modelMatrix * vec4(pc, 1.0);
  vec4 ca = projectionMatrix * viewMatrix * wa, cb = projectionMatrix * viewMatrix * wb, cc = projectionMatrix * viewMatrix * wc;
  vec2 sa = ca.xy / ca.w * 0.5 * uRes, sb = cb.xy / cb.w * 0.5 * uRes;
  vec2 dir = normalize(sb - sa + vec2(1e-5));
  vec2 nrm = vec2(-dir.y, dir.x);
  // per-class width (fix round 1, M3: the isolated neuron's links in and out are bold strokes)
  int ci = int(aP.y + 0.5), qi = int(aQ + 0.5);
  float w = uWidth * uSS * mix(uWc[ci], uWc[qi], smoothstep(0.35, 0.95, u));
  float ext = 0.5 * w + 1.0;
  cc.xy += nrm * corner.y * ext / (0.5 * uRes) * cc.w;
  gl_Position = cc;
  vEdge = corner.y * ext; vHalf = 0.5 * w; vCls = aP.y; vS = s; vMove = slack; vW = wc.xyz; vQ = aQ; vU = u;
}`;
const LINK_FS = /* glsl */`
${GLSL_COMMON}
uniform vec3 uCol[6]; uniform float uA[6]; uniform float uMoveGain; uniform float uOver; uniform float uTone;
in float vEdge; in float vHalf; in float vCls; in float vS; in float vMove; in vec3 vW; in float vQ; in float vU;
layout(location = 0) out highp vec4 outColor;
void main() {
  float e = abs(vEdge);
  float prof = clamp(vHalf + 0.5 - e, 0.0, 1.0);
  if (prof <= 0.0) discard;
  int c = int(vCls + 0.5), q = int(vQ + 0.5);
  // fade the last few percent at both ends so links meet their nodes softly
  float ends = smoothstep(0.0, 0.04, vS) * smoothstep(1.0, 0.94, vS);
  float k = smoothstep(0.35, 0.95, vU);
  float vis = prof * (0.35 + 0.65 * ends) * cutVis(vW);
  if (uOver > 0.5) {
    // "over": opacity from the class alpha, tone from uTone (overlaps settle at the line's own tone)
    float a = mix(uA[c], uA[q], k) * (1.0 + uMoveGain * vMove);
    vec3 col = mix(uCol[c], uCol[q], k) * uTone * (1.0 + 0.5 * uMoveGain * vMove);
    outColor = vec4(col, clamp(a, 0.0, 1.0) * vis);
    return;
  }
  vec3 col = mix(uCol[c] * uA[c], uCol[q] * uA[q], k) * (1.0 + uMoveGain * vMove);
  outColor = vec4(col * vis, 1.0);
}`;
const NODE_VS = /* glsl */`
${GLSL_COMMON}
in vec3 aPos; in float aCls;
uniform vec3 uNCol[6]; uniform float uNA[6]; uniform float uSize[6];
out vec3 vCol; out float vR;
void main() {
  vec4 w = modelMatrix * vec4(aPos, 1.0);
  vec4 v = viewMatrix * w;
  int c = int(aCls + 0.5);
  float px = uSize[c] * uSS;
  vR = 0.5 * px;
  gl_PointSize = px + 2.0;
  vCol = uNCol[c] * uNA[c];
  gl_Position = projectionMatrix * v;
  if (uNA[c] <= 0.0) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
}`;
const NODE_FS = /* glsl */`
in vec3 vCol; in float vR;
layout(location = 0) out highp vec4 outColor;
void main() {
  vec2 q = (gl_PointCoord - 0.5) * (2.0 * vR + 2.0);
  float r = length(q);
  float a = clamp(vR + 0.5 - r, 0.0, 1.0);
  if (a <= 0.0) discard;
  outColor = vec4(vCol * a, 1.0);
}`;

export class GraphLayer {
  // spec: {nodes: [[x, y, z] EM], nodeCls: [...], links: [[a, b, c, t0, cls, dur]...] (node indices; c = new partner),
  //        width, classes: {link: [{colour, a}] x 6, node: [{colour, a, size}] x 6}, envelopes in main.js}
  constructor(spec, toWorld, colv) {
    this.spec = spec;
    const P = spec.nodes.map((p) => toWorld(p));
    // links
    const NS = 48;
    const base = [];
    for (let i = 0; i <= NS; i++) { base.push(i / NS, -1, i / NS, 1); }
    const bidx = [];
    for (let i = 0; i < NS; i++) { const a = 2 * i; bidx.push(a, a + 1, a + 2, a + 2, a + 1, a + 3); }
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('corner', new THREE.Float32BufferAttribute(base, 2));
    g.setIndex(bidx);
    const L = spec.links;
    const aA = new Float32Array(L.length * 3), aB = new Float32Array(L.length * 3), aC = new Float32Array(L.length * 3);
    const aP = new Float32Array(L.length * 4), aBend = new Float32Array(L.length * 3), aQ = new Float32Array(L.length);
    L.forEach((l, k) => {
      const [a, b, c, t0, cls, dur] = l;
      for (let j = 0; j < 3; j++) { aA[k * 3 + j] = P[a].getComponent(j); aB[k * 3 + j] = P[b].getComponent(j); aC[k * 3 + j] = P[c].getComponent(j); }
      aP[k * 4] = t0; aP[k * 4 + 1] = cls; aP[k * 4 + 2] = hash01(k, 5); aP[k * 4 + 3] = dur ?? 0.7;
      aQ[k] = l[6] ?? cls;
      // a seeded bend direction, perpendicular to the link
      const d = new THREE.Vector3().subVectors(P[b], P[a]).normalize();
      const rnd = new THREE.Vector3(hash01(k, 21) - 0.5, hash01(k, 22) - 0.5, hash01(k, 23) - 0.5).normalize();
      const n = new THREE.Vector3().crossVectors(d, rnd).normalize();
      aBend[k * 3] = n.x; aBend[k * 3 + 1] = n.y; aBend[k * 3 + 2] = n.z;
    });
    g.setAttribute('aA', new THREE.InstancedBufferAttribute(aA, 3));
    g.setAttribute('aB', new THREE.InstancedBufferAttribute(aB, 3));
    g.setAttribute('aC', new THREE.InstancedBufferAttribute(aC, 3));
    g.setAttribute('aP', new THREE.InstancedBufferAttribute(aP, 4));
    g.setAttribute('aBend', new THREE.InstancedBufferAttribute(aBend, 3));
    g.setAttribute('aQ', new THREE.InstancedBufferAttribute(aQ, 1));
    g.instanceCount = L.length;
    const z3 = () => Array.from({ length: 6 }, () => new THREE.Color(1, 1, 1));
    this.lu = { uT: { value: 0 }, uWidth: { value: spec.width ?? 1.3 }, uLift: { value: spec.lift ?? 1.0 }, uCol: { value: z3() },
      uA: { value: new Array(6).fill(0.2) }, uMoveGain: { value: spec.moveGain ?? 0.6 }, uOver: { value: spec.over ? 1 : 0 },
      uTone: { value: spec.tone ?? 0.7 }, uWc: { value: new Array(6).fill(1) } };
    this.links = new THREE.Mesh(g, shader(LINK_VS, LINK_FS, this.lu, { opaque: false, over: !!spec.over }));
    this.links.frustumCulled = false; this.links.renderOrder = 6;
    // nodes
    const ng = new THREE.BufferGeometry();
    const np = new Float32Array(P.length * 3), nc = new Float32Array(P.length);
    P.forEach((p, i) => { np[i * 3] = p.x; np[i * 3 + 1] = p.y; np[i * 3 + 2] = p.z; nc[i] = spec.nodeCls ? spec.nodeCls[i] : 0; });
    ng.setAttribute('position', new THREE.Float32BufferAttribute(np, 3));
    ng.setAttribute('aPos', new THREE.Float32BufferAttribute(np, 3));
    ng.setAttribute('aCls', new THREE.Float32BufferAttribute(nc, 1));
    this.nu = { uNCol: { value: z3() }, uNA: { value: new Array(6).fill(0.6) }, uSize: { value: new Array(6).fill(4.0) } };
    this.nodes = new THREE.Points(ng, shader(NODE_VS, NODE_FS, this.nu, { opaque: false }));
    this.nodes.frustumCulled = false; this.nodes.renderOrder = 7;
    this.group = new THREE.Group();
    this.group.add(this.links, this.nodes);
    this.P = P;
    this.colv = colv;
  }
  update(t) {
    const S = this.spec;
    this.lu.uT.value = t;
    const lc = S.linkClasses || [], nc = S.nodeClasses || [];
    for (let i = 0; i < 6; i++) {
      const a = lc[i] || {}, b = nc[i] || {};
      this.lu.uCol.value[i].copy(this.colv(a.colour || 'white'));
      if (a.colour2) this.lu.uCol.value[i].lerp(this.colv(a.colour2), env(a.mix ?? 0, t, 0));
      this.lu.uA.value[i] = env(a.a ?? 0.2, t, 0.2);
      this.lu.uWc.value[i] = env(a.w ?? 1, t, 1);
      this.nu.uNCol.value[i].copy(this.colv(b.colour || 'white'));
      this.nu.uNA.value[i] = env(b.a ?? 0.6, t, 0.6);
      this.nu.uSize.value[i] = env(b.size ?? 4, t, 4);
    }
  }
}

// ------------------------------------------------------------------------------------------------ screen-space marks
// marks: [{type: 'ring' | 'brackets' | 'x' | 'ticks' | 'dot', at: name or [x, y, z] EM, t0, t1 (visible window),
//          r / size (px), colour, lw, close (bracket close-in), in / out (tick counts), inColour, outColour, delay}]
export class Overlay {
  constructor(W, H) {
    this.W = W; this.H = H;
    this.canvas = document.createElement('canvas');
    this.canvas.width = W; this.canvas.height = H;
    this.ctx = this.canvas.getContext('2d');
    this.tex = new THREE.CanvasTexture(this.canvas);
    this.tex.colorSpace = THREE.NoColorSpace;
    this.tex.minFilter = THREE.LinearFilter; this.tex.magFilter = THREE.LinearFilter; this.tex.generateMipmaps = false;
    this.tex.flipY = true;
    this.any = false;
  }
  draw(marks, t, project, css) {
    const c = this.ctx;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.clearRect(0, 0, this.W, this.H);
    let n = 0;
    for (const m of marks || []) {
      const a = alphaOf(m, t);
      if (a <= 0.002) continue;
      const p = project(m.at);
      if (!p || !p.front) continue;
      n++;
      c.save();
      c.globalAlpha = a;
      c.lineCap = 'round'; c.lineJoin = 'round';
      const col = css(m.colour || 'white');
      const lw = m.lw ?? 2;
      const halo = (draw) => { c.strokeStyle = 'rgba(4,6,9,0.55)'; c.lineWidth = lw + 2.5; draw(); c.strokeStyle = col; c.lineWidth = lw; draw(); };
      const k = m.close ? 1 + 0.35 * (1 - EASE.outExpo(clamp((t - m.t0) / 0.6, 0, 1))) : 1;
      if (m.type === 'ring') {
        const r = (m.r ?? 22) * k;
        halo(() => { c.beginPath(); c.arc(p.x, p.y, r, 0, Math.PI * 2); c.stroke(); });
      } else if (m.type === 'brackets') {
        const s = (m.size ?? 60) * k, L = (m.arm ?? 0.28) * s, h = s / 2;
        const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
        halo(() => {
          c.beginPath();
          for (const [sx, sy] of corners) {
            const x = p.x + sx * h, y = p.y + sy * h;
            c.moveTo(x - sx * L, y); c.lineTo(x, y); c.lineTo(x, y - sy * L);
          }
          c.stroke();
        });
      } else if (m.type === 'x') {
        const s = (m.size ?? 14) * 0.5;
        const dr = EASE.outCubic(clamp((t - m.t0) / 0.3, 0, 1));
        halo(() => {
          c.beginPath();
          c.moveTo(p.x - s, p.y - s); c.lineTo(p.x - s + 2 * s * dr, p.y - s + 2 * s * dr);
          if (dr > 0.5) { const d2 = (dr - 0.5) * 2; c.moveTo(p.x + s, p.y - s); c.lineTo(p.x + s - 2 * s * d2, p.y - s + 2 * s * d2); }
          c.stroke();
        });
      } else if (m.type === 'ticks') {
        // tally ticks around a node: incoming on the left half, outgoing on the right half (no numerals)
        const r0 = m.r ?? 20, len = m.len ?? 10, span = (m.span ?? 100) * Math.PI / 180;
        const draw = (nT, centre, colr, side) => {
          for (let i = 0; i < nT; i++) {
            const f = nT > 1 ? i / (nT - 1) - 0.5 : 0;
            const ang = centre + f * span * Math.min(1, nT / 6);
            const ap = clamp((t - m.t0 - (m.stagger ?? 0.06) * i) / 0.25, 0, 1);
            if (ap <= 0) continue;
            const x0 = p.x + Math.cos(ang) * r0, y0 = p.y + Math.sin(ang) * r0;
            const x1 = p.x + Math.cos(ang) * (r0 + len * EASE.outCubic(ap)), y1 = p.y + Math.sin(ang) * (r0 + len * EASE.outCubic(ap));
            c.strokeStyle = 'rgba(4,6,9,0.55)'; c.lineWidth = lw + 2.5; c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke();
            c.strokeStyle = colr; c.lineWidth = lw; c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke();
          }
        };
        draw(m.in || 0, Math.PI, css(m.inColour || 'input'), -1);
        draw(m.out || 0, 0, css(m.outColour || 'white'), 1);
        if (m.ring !== false) halo(() => { c.beginPath(); c.arc(p.x, p.y, r0 - 6, 0, Math.PI * 2); c.stroke(); });
      } else if (m.type === 'dot') {
        c.fillStyle = col; c.beginPath(); c.arc(p.x, p.y, m.r ?? 4, 0, Math.PI * 2); c.fill();
      } else if (m.type === 'tally') {
        // fix round 1 (M3): a tally of plain upright bars beside the anchor (no numerals, and no strike-through: a strike
        // means "removed" in the kit). Bars grow in one after another; dx / dy place the group in output px.
        const nB = m.n || 0, h = m.h ?? 44, gap = m.gap ?? 16, bw = m.lw ?? 6;
        const x0 = p.x + (m.dx ?? 0) - 0.5 * (nB - 1) * gap, yb = p.y + (m.dy ?? 0) + 0.5 * h;
        for (let i = 0; i < nB; i++) {
          const ap = EASE.outCubic(clamp((t - m.t0 - (m.stagger ?? 0.08) * i) / 0.28, 0, 1));
          if (ap <= 0) continue;
          const x = x0 + i * gap;
          c.lineCap = 'round';
          c.strokeStyle = 'rgba(4,6,9,0.6)'; c.lineWidth = bw + 4;
          c.beginPath(); c.moveTo(x, yb); c.lineTo(x, yb - h * ap); c.stroke();
          c.strokeStyle = col; c.lineWidth = bw;
          c.beginPath(); c.moveTo(x, yb); c.lineTo(x, yb - h * ap); c.stroke();
        }
      }
      c.restore();
    }
    this.any = n > 0;
    this.tex.needsUpdate = true;
    return this.any;
  }
}
function alphaOf(m, t) {
  const fin = m.fin ?? 0.3, fout = m.fout ?? 0.35;
  if (t < m.t0) return 0;
  const a = clamp((t - m.t0) / fin, 0, 1);
  const b = m.t1 !== undefined ? 1 - clamp((t - m.t1) / fout, 0, 1) : 1;
  return Math.min(EASE.outCubic(a), b) * (m.a ?? 1);
}
