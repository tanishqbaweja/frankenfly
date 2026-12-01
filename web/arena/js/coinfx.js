// Coin visuals (v2 "tongue" pass, revised in the run-1 pass), all ours and all pure functions of sim time
// (deterministic in render mode):
//  - spawn: a coin pops in when our level code places it (a short scale pop and a soft ring), never before;
//  - touch: a thin ring flashes where the fly touched it, the coin rocks briefly (wobble), stops spinning (it brakes to
//    face the camera) and stops bobbing;
//  - licked (the MN9-driven tongue reached it): it is drawn in: it shrinks toward the point the labellum touches (so
//    the tongue stays on it to the last bite) and dissolves from its far side: a shader patch on its two materials
//    discards everything below a rising threshold of a field that falls with the distance from the contact (plus a
//    little noise along the front only, so the front is one crumbling edge with no holes inside it), with a hot golden
//    edge; most of its sparkles stream across the coin into the labellum, and each press of the labellum takes a burst;
//  - touched but not licked (no MN9): it stays, uncollected; it moves back in depth right after the touch so the fly
//    walks on past it, and starts spinning again when the sugar drive ends.
// Where the coin is (spawn spot, depth, locked to the head) is decided in main.js and passed to update().
// Fix pass F3 (eatfrom=contact, the default): the coin is eaten from the contact outward. Each press of the labellum
// cuts a bite notch where the pads press (the field grows with the distance from the contact, with a scalloped bite
// edge; moments.biteRate puts most of the progress on the presses), the front moves away from the tongue, and the coin
// is drawn into the pads: it slides so the bottom of the notch stays under the pads (the tongue never laps at air) and
// shrinks about that point. Sparkles still stream from the bitten edge into the labellum. eatfrom=far: the run-1 pass.
import * as THREE from 'three';
import { rng, smoothstep, clamp } from './util.js';

const OMEGA = (2 * Math.PI) / 0.40;   // coin spin (rad per sim s), as in level.js
const STOP_S = 0.05;                   // the touched coin brakes to a stop over 50 ms (sim)
const MODEL_R = 0.96;                  // Quaternius Coin.gltf radius (model units)
const SHRINK = 0.86;                   // drawn in: the coin shrinks to 14% about the contact as the dissolve completes
const SHRINK_C = 0.55;                 // eatfrom=contact: it shrinks to 45% about the pads while the notch eats through it
const SCALLOPS = 5;                    // eatfrom=contact: scallops across the bite edge
const SCALLOP_A = 0.022;               // ... their depth (field units)
const NA = 512;                        // eat-curve table size (eatArea)
const LICK_OLD = 0.3;                  // eatArea without bites: share of the sparkles licked off at the contact evenly
const SPAWN_S = 0.14;                  // spawn pop (sim s)
const RESPIN_S = 0.3;                  // a coin left behind spins back up over this long (sim s)

const DISSOLVE_GLSL = /* glsl */`
uniform float uDissolve;
uniform vec3 uContact;
uniform vec3 uEdgeCol;
uniform float uEdgeW;
uniform float uMode;
varying vec3 vCoinPos;
float dHash(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float dNoise(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(dHash(i), dHash(i + vec3(1.0, 0.0, 0.0)), f.x), mix(dHash(i + vec3(0.0, 1.0, 0.0)), dHash(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
             mix(mix(dHash(i + vec3(0.0, 0.0, 1.0)), dHash(i + vec3(1.0, 0.0, 1.0)), f.x), mix(dHash(i + vec3(0.0, 1.0, 1.0)), dHash(i + vec3(1.0, 1.0, 1.0)), f.x), f.y), f.z);
}
float coinField(vec3 p) {
  if (uMode > 1.5) {
    // eatfrom=contact: the field grows with the in-plane distance from the contact (so the part near the tongue goes
    // first), scalloped across the bite edge; it depends on the direction only through a positive factor and an
    // offset, so the eaten part is star-shaped about the contact: one bite edge, no islands
    vec2 d = p.xy - uContact.xy;
    float r = length(d);
    vec2 c = r > 1e-5 ? d / r : vec2(1.0, 0.0);
    vec2 u = -uContact.xy / max(1e-5, length(uContact.xy));
    float th = atan(c.x * u.y - c.y * u.x, dot(c, u));
    float n = 0.7 * dNoise(vec3(c * 1.6, 7.3)) + 0.3 * dNoise(vec3(c * 4.2 + 2.0, 3.1));
    return (r / 1.92) * (1.0 + 0.10 * (n - 0.5)) + ${SCALLOP_A.toFixed(4)} * (1.0 - abs(cos(${SCALLOPS.toFixed(1)} * th)));
  }
  if (uMode > 0.5) {
    // the field falls strictly with the in-plane distance from the contact; the noise depends on the direction only,
    // so the part still there is star-shaped about the contact: one ragged front, never a hole inside it
    vec2 d = p.xy - uContact.xy;
    float r = length(d);
    vec2 c = r > 1e-5 ? d / r : vec2(1.0, 0.0);
    float n = 0.7 * dNoise(vec3(c * 1.6, 7.3)) + 0.3 * dNoise(vec3(c * 4.2 + 2.0, 3.1));
    return 0.84 * (1.0 - r / 1.92) + 0.16 * n;
  }
  float n = 0.65 * dNoise(p * 3.1) + 0.35 * dNoise(p * 7.3 + 11.0);
  return 0.66 * (1.0 - length(p - uContact) / 1.92) + 0.34 * n;
}
`;

// JS twin of the shader field (for the sparkles' birth times; float32 vs float64 differences do not matter there)
const fract = (x) => x - Math.floor(x);
function dHash(x, y, z) {
  x = fract(x * 0.1031); y = fract(y * 0.1031); z = fract(z * 0.1031);
  const d = x * (z + 31.32) + y * (y + 31.32) + z * (x + 31.32);
  x += d; y += d; z += d;
  return fract((x + y) * z);
}
function dNoise(x, y, z) {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  let fx = x - ix, fy = y - iy, fz = z - iz;
  fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); fz = fz * fz * (3 - 2 * fz);
  const h = (a, b, c) => dHash(ix + a, iy + b, iz + c);
  const mx = (a, b, t) => a + (b - a) * t;
  return mx(mx(mx(h(0, 0, 0), h(1, 0, 0), fx), mx(h(0, 1, 0), h(1, 1, 0), fx), fy),
    mx(mx(h(0, 0, 1), h(1, 0, 1), fx), mx(h(0, 1, 1), h(1, 1, 1), fx), fy), fz);
}
// mode: 2 = eatfrom=contact (fix pass F3), 1 / true = the run-1 pass's far-side field, 0 / false = the first noisy field
export function coinField(p, c, edge = true) {
  if (edge === 2) {
    const dx = p.x - c.x, dy = p.y - c.y, r = Math.hypot(dx, dy);
    const cx = r > 1e-5 ? dx / r : 1, cy = r > 1e-5 ? dy / r : 0;
    const cl = Math.max(1e-5, Math.hypot(c.x, c.y)), ux = -c.x / cl, uy = -c.y / cl;
    const th = Math.atan2(cx * uy - cy * ux, cx * ux + cy * uy);
    const n = 0.7 * dNoise(cx * 1.6, cy * 1.6, 7.3) + 0.3 * dNoise(cx * 4.2 + 2, cy * 4.2 + 2, 3.1);
    return (r / 1.92) * (1 + 0.10 * (n - 0.5)) + SCALLOP_A * (1 - Math.abs(Math.cos(SCALLOPS * th)));
  }
  if (edge) {
    const dx = p.x - c.x, dy = p.y - c.y, r = Math.hypot(dx, dy);
    const cx = r > 1e-5 ? dx / r : 1, cy = r > 1e-5 ? dy / r : 0;
    const n = 0.7 * dNoise(cx * 1.6, cy * 1.6, 7.3) + 0.3 * dNoise(cx * 4.2 + 2, cy * 4.2 + 2, 3.1);
    return 0.84 * (1 - r / 1.92) + 0.16 * n;
  }
  const n = 0.65 * dNoise(p.x * 3.1, p.y * 3.1, p.z * 3.1) + 0.35 * dNoise(p.x * 7.3 + 11, p.y * 7.3 + 11, p.z * 7.3 + 11);
  return 0.66 * (1 - Math.hypot(p.x - c.x, p.y - c.y, p.z - c.z) / 1.92) + 0.34 * n;
}

function patchDissolve(material, uniforms) {
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('void main() {', 'varying vec3 vCoinPos;\nvoid main() {')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvCoinPos = transformed;');
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', DISSOLVE_GLSL + 'void main() {')
      .replace('#include <clipping_planes_fragment>',
        '#include <clipping_planes_fragment>\nfloat dField = coinField(vCoinPos);\nif (dField < uDissolve) discard;')
      .replace('#include <emissivemap_fragment>',
        '#include <emissivemap_fragment>\nfloat dEdge = (1.0 - smoothstep(0.0, uEdgeW, dField - uDissolve)) * step(0.0, uDissolve);\n' +
        'totalEmissiveRadiance += uEdgeCol * dEdge;');
  };
  material.customProgramCacheKey = () => 'coin-dissolve-3';
  material.needsUpdate = true;
}

// run-3 pass (coinlook=drain): the coin as a gauge of our sugar-input clock. Below the level (model y, the coin's own
// vertical axis) it is gold as before; above it the coin is empty: pale, glassy, see-through. A thin warm line marks the
// level while it moves. uFade fades the whole coin (a used-up coin fades out).
// Fix pass (coinglass=frost, look M1): the empty part is opaque pale frost instead (uGhostA 1, matte: uGhostRough, most of
// the coin's warm glow taken out: uGhostEmis), and a used-up coin shrinks away opaque (updateDrain), because the coin
// writes depth: the depth of field (focus.js) took the scenery seen through the glass for the coin, kept it sharp inside
// the coin's outline, and snapped it back to blurred when the faded coin was hidden. coinglass=see: uGhostRough 0.22 and
// uGhostEmis 1 give exactly the run-3 pass's shading.
function patchDrain(material, uniforms) {
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('void main() {', 'varying vec3 vCoinPos;\nvoid main() {')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvCoinPos = transformed;');
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', 'uniform float uLevel;\nuniform float uDrainOn;\nuniform vec3 uGhostCol;\nuniform float uGhostA;\n' +
        'uniform float uGhostRough;\nuniform float uGhostEmis;\n' +
        'uniform vec3 uLineCol;\nuniform float uLineW;\nuniform float uFade;\nvarying vec3 vCoinPos;\nvoid main() {')
      .replace('#include <color_fragment>',
        '#include <color_fragment>\nfloat dEmpty = uDrainOn * smoothstep(uLevel - 0.006, uLevel + 0.006, vCoinPos.y);\n' +
        'diffuseColor.rgb = mix(diffuseColor.rgb, uGhostCol, 0.88 * dEmpty);\n' +
        'diffuseColor.a *= mix(1.0, uGhostA, dEmpty) * uFade;')
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, uGhostRough, dEmpty);')
      .replace('#include <emissivemap_fragment>',
        '#include <emissivemap_fragment>\ntotalEmissiveRadiance *= mix(1.0, uGhostEmis, dEmpty);\n' +
        'float dLine = uDrainOn * (1.0 - smoothstep(0.0, uLineW, abs(vCoinPos.y - uLevel)));\n' +
        'totalEmissiveRadiance += uLineCol * dLine;');
  };
  material.customProgramCacheKey = () => 'coin-drain-2';
  material.needsUpdate = true;
}

const SPARK_VS = /* glsl */`
attribute float aSize;
attribute float aAlpha;
attribute float aHue;
uniform float uPx;
varying float vAlpha;
varying float vHue;
void main() {
  vAlpha = aAlpha;
  vHue = aHue;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  gl_PointSize = aAlpha > 0.0 ? clamp(aSize * uPx, 1.0, 160.0) : 0.0;
}`;
const SPARK_FS = /* glsl */`
varying float vAlpha;
varying float vHue;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(q, q);
  if (r2 > 1.0 || vAlpha <= 0.0) discard;
  float core = exp(-r2 * 7.0);
  float glow = exp(-r2 * 2.6) * 0.55;
  float rays = (exp(-abs(q.x) * 11.0) * exp(-abs(q.y) * 2.0) + exp(-abs(q.y) * 11.0) * exp(-abs(q.x) * 2.0)) * 0.9;
  float a = clamp(core + glow + rays, 0.0, 1.0) * vAlpha;
  vec3 gold = mix(vec3(1.0, 0.78, 0.22), vec3(1.0, 0.92, 0.58), vHue);
  gl_FragColor = vec4(mix(gold, vec3(1.0, 0.99, 0.93), clamp(core * 1.3, 0.0, 1.0)), a);
}`;

let ringTex = null;
export function ringTexture() {
  if (ringTex) return ringTex;
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(64, 64, 40, 64, 64, 62);
  grd.addColorStop(0.0, 'rgba(255,248,225,0)');
  grd.addColorStop(0.55, 'rgba(255,248,225,0.95)');
  grd.addColorStop(0.75, 'rgba(255,226,150,0.55)');
  grd.addColorStop(1.0, 'rgba(255,210,110,0)');
  g.fillStyle = grd;
  g.fillRect(0, 0, 128, 128);
  ringTex = new THREE.CanvasTexture(c);
  ringTex.colorSpace = THREE.SRGBColorSpace;
  return ringTex;
}

const TRAIL = [0, 0.07, 0.14];         // a streaming sparkle and its two trail ghosts (lag in path progress)
const TRAIL_A = [1, 0.42, 0.18];
const TRAIL_S = [1, 0.78, 0.58];

// One per touched coin. holder = the coin from level.js; moment = its Moments entry; opts = {sparkles, ring, layer,
// eatArea, eatEdge, suck, bites, wobble}. Eat curve: moments.dissolve() gives the eaten share q (0..1, bite-weighted,
// over the touch). With eatArea the dissolve threshold D and the shrink follow q so that the coin's visible area
// (shrink^2 x the share of its face still there) is 1 - q: it falls evenly to the last bite at the end of the touch.
export class CoinFX {
  constructor(holder, moment, moments, opts) {
    this.holder = holder;
    this.m = moment;
    this.M = moments;
    this.eatArea = !!opts.eatArea;
    this.contact = opts.eatFrom === 'contact';
    this.edge = this.contact ? 2 : opts.eatEdge !== false;
    this.shrink = this.contact ? SHRINK_C : SHRINK;
    this.suckShare = clamp(Number.isFinite(opts.suck) ? opts.suck : 0.9, 0, 1);
    this.biteShare = clamp(Number.isFinite(opts.bites) ? opts.bites : 0.25, 0, 0.8);
    this.wobble = Math.max(0, Number.isFinite(opts.wobble) ? opts.wobble : 1);
    this.qOfD = null;
    this.inner = holder.userData.inner;
    // run-3 pass (coinlook=drain): the coin is a gauge of our sugar-input clock (opts.drain: run3.js CoinDrain); it never
    // moves, spins or bobs (it is the fixed sensor volume our level code placed), is never eaten and sheds no sparkles
    this.drainMode = opts.look === 'drain';
    this.drain = opts.drain || null;
    this.usedFade = Number.isFinite(opts.usedFade) ? opts.usedFade : 0.15;
    this.drainQ = 0;
    // fix pass (look M1): frost = the drained part opaque pale frost and a used-up coin shrinks away opaque; see = the
    // run-3 pass (see-through glass, fade by alpha)
    this.glass = opts.glass === 'frost' ? 'frost' : 'see';
    this.drainScale = 1;
    if (this.drainMode) {
      const frost = this.glass === 'frost';
      this.uniforms = { uLevel: { value: MODEL_R + 1 }, uDrainOn: { value: 0 },
        uGhostCol: { value: frost ? new THREE.Color(opts.frostCol || '#cddaee') : new THREE.Color(0.94, 0.96, 1.0) },
        uGhostA: { value: frost ? 1 : Number.isFinite(opts.ghost) ? opts.ghost : 0.5 },
        uGhostRough: { value: frost ? clamp(Number.isFinite(opts.frostRough) ? opts.frostRough : 0.62, 0, 1) : 0.22 },
        uGhostEmis: { value: frost ? clamp(Number.isFinite(opts.frostGlow) ? opts.frostGlow : 0.15, 0, 1) : 1 },
        uLineCol: { value: new THREE.Color(1.0, 0.8, 0.3).multiplyScalar(1.3) }, uLineW: { value: 0.035 }, uFade: { value: 1 } };
      this.inner.traverse((o) => { if (o.isMesh) patchDrain(o.material, this.uniforms); });
    } else {
      this.uniforms = { uDissolve: { value: -1 }, uContact: { value: new THREE.Vector3(-MODEL_R, 0, 0) },
        uEdgeCol: { value: new THREE.Color(1.0, 0.52, 0.08).multiplyScalar(1.5) }, uEdgeW: { value: 0.045 },
        uMode: { value: this.edge === 2 ? 2 : this.edge ? 1 : 0 } };
      this.inner.traverse((o) => { if (o.isMesh) patchDissolve(o.material, this.uniforms); });
    }
    holder.userData.sparks.visible = false;
    this.s0 = this.inner.scale.x;                 // the coin's model scale (level.js)
    this.cHolder = new THREE.Vector3();           // contact point in the holder's frame at full size
    // sparkles: fixed per-particle constants from a seeded RNG (none in drain mode)
    const N = this.drainMode ? 0 : Math.max(0, Math.round(opts.sparkles || 0));
    this.n = N;
    const r = rng(77001 + 131 * moment.c);
    this.parts = [];
    for (let i = 0; i < N; i++) {
      const ang = 2 * Math.PI * r();
      const rim = r() < 0.22;
      const rho = rim ? 0.955 : 0.93 * Math.sqrt(r());
      const local = rim ? new THREE.Vector3(rho * Math.cos(ang), rho * Math.sin(ang), (r() - 0.5) * 0.45)
        : new THREE.Vector3(rho * Math.cos(ang), rho * Math.sin(ang), 0.275);
      const suck = r() < 0.62;
      this.parts.push({ local, suck, field: 0, birth: Infinity, life: suck ? 0.08 + 0.07 * r() : 0.18 + 0.16 * r(),
        size: 0.045 + 0.05 * r(), hue: r(), arc: (r() - 0.5) * 0.35, speed: 0.55 + 0.9 * r(), up: 0.5 + 0.6 * r(),
        tw: 2 * Math.PI * r(), kind: 'edge' });
    }
    // three points per sparkle: the sparkle and two fading trail ghosts (streaming sparkles only)
    const NP = Math.max(1, 3 * N);
    const geo = new THREE.BufferGeometry();
    this.aPos = new THREE.BufferAttribute(new Float32Array(3 * NP), 3);
    this.aSize = new THREE.BufferAttribute(new Float32Array(NP), 1);
    this.aAlpha = new THREE.BufferAttribute(new Float32Array(NP), 1);
    const hue = new Float32Array(NP);
    this.parts.forEach((p, i) => { for (let k = 0; k < 3; k++) hue[3 * i + k] = p.hue; });
    geo.setAttribute('position', this.aPos);
    geo.setAttribute('aSize', this.aSize);
    geo.setAttribute('aAlpha', this.aAlpha);
    geo.setAttribute('aHue', new THREE.BufferAttribute(hue, 1));
    this.points = new THREE.Points(geo, new THREE.ShaderMaterial({ vertexShader: SPARK_VS, fragmentShader: SPARK_FS,
      uniforms: { uPx: { value: 64 } }, transparent: true, depthWrite: false, depthTest: true, toneMapped: false }));
    this.points.frustumCulled = false;
    this.points.visible = false;
    this.points.renderOrder = 3;
    this.points.layers.set(opts.layer ?? 0);
    // the touch ring, and the spawn ring
    const ringSprite = () => {
      const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: ringTexture(), transparent: true, depthWrite: false,
        depthTest: false, toneMapped: false }));
      s.visible = false; s.renderOrder = 4; s.layers.set(opts.layer ?? 0);
      return s;
    };
    this.ring = opts.ring ? ringSprite() : null;
    this.spawnRing = ringSprite();
    this.spawnT = null;                           // when our level code placed it (null: shown from the start)
    this.touchPoint = new THREE.Vector3();
    this.contactSet = false;
    this.lo = 0;
    this.span = 1.05;
    this.tmp = new THREE.Vector3();
    this.tmp2 = new THREE.Vector3();
    this.tip0 = new THREE.Vector3();
  }

  addTo(parent) {
    parent.add(this.points);
    if (this.ring) parent.add(this.ring);
    parent.add(this.spawnRing);
  }

  // where the tongue will touch, in the coin's model space (constant through the moment: the coin is locked to the
  // head); sets the shader's origin and the sparkles' birth times. touchWorld = where the head touches (ring).
  // Sparkle sources: candidate points spread evenly over the coin's front face and rim, sorted by the dissolve field;
  // edge sparkle i takes the candidate at quantile (i + jitter) / N, so the sparkles leave the coin as fast as its area
  // is eaten; bite sparkles leave the contact in a burst at each press of the labellum.
  setContact(contactLocal, touchWorld) {
    this.uniforms.uContact.value.copy(contactLocal);
    this.cHolder.copy(contactLocal).multiplyScalar(this.s0);
    this.touchPoint.copy(touchWorld);
    const r = rng(55001 + 131 * this.m.c);
    const cand = [];
    for (let i = 0; i < 3000; i++) {
      const ang = 2 * Math.PI * r();
      const rim = r() < 0.22;
      const rho = rim ? 0.955 : 0.93 * Math.sqrt(r());
      const p = rim ? new THREE.Vector3(rho * Math.cos(ang), rho * Math.sin(ang), (r() - 0.5) * 0.45)
        : new THREE.Vector3(rho * Math.cos(ang), rho * Math.sin(ang), 0.275);
      cand.push({ p, f: coinField(p, contactLocal, this.edge) });
    }
    cand.sort((a, b) => a.f - b.f);
    // the threshold runs over the field values present on the coin: progress 0 -> just below the lowest (far from the
    // contact), progress 1 -> past the highest
    this.lo = cand[0].f - 0.015;
    this.span = cand[cand.length - 1].f - cand[0].f + 0.05;
    // eat curve (eatArea): eaten share q at threshold progress D = 1 - shrink(D)^2 x (share of the samples above it)
    if (this.eatArea) {
      this.qOfD = new Float64Array(NA + 1);
      let j = 0;
      for (let i = 0; i <= NA; i++) {
        const D = i / NA, thr = this.lo + this.span * D;
        while (j < cand.length && cand[j].f < thr) j++;
        const sc = 1 - this.shrink * D;
        this.qOfD[i] = i === NA ? 1 : 1 - sc * sc * (1 - j / cand.length);
      }
    }
    // eatfrom=contact: the notch axis (from the contact toward the coin's centre) and the field's slope along it
    if (this.contact) {
      const cl = Math.max(1e-5, Math.hypot(contactLocal.x, contactLocal.y));
      this.axis = new THREE.Vector3(-contactLocal.x / cl, -contactLocal.y / cl, 0);
      const probe = contactLocal.clone().addScaledVector(this.axis, 1);
      this.axisSlope = Math.max(1e-3, coinField(probe, contactLocal, 2));  // field per model unit along the axis (no scallop there)
      this.notchMax = 2 * MODEL_R;
      this.cModel = contactLocal.clone();
    }
    const N = this.parts.length;
    const presses = this.M.presses(this.m);
    // bite bursts (eatArea): a share of the sparkles leaves the contact at each press of the labellum; without presses
    // (or eatArea) the tongue pass's even lick-off at the contact. eatfrom=contact: they leave the bite edge of that
    // press (the candidates whose field is at the threshold just after it)
    const nBite = this.eatArea ? Math.round((presses.length ? this.biteShare : LICK_OLD) * N) : 0;
    const top = Math.max(1, Math.floor(0.06 * cand.length));
    const nearField = (f) => {
      let lo = 0, hi = cand.length - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (cand[m].f < f) lo = m; else hi = m; }
      return hi;
    };
    this.parts.forEach((p, i) => {
      if (i < nBite) {
        let c = cand[cand.length - 1 - Math.floor(r() * top)];
        if (presses.length) {
          const k = Math.min(presses.length - 1, Math.floor((i * presses.length) / nBite));
          p.birth = presses[k] + 0.004 + 0.03 * r();
          p.life = 0.06 + 0.04 * r();
          if (this.contact) {
            const thr = this.lo + this.span * this.thresholdFor(this.M.dissolve(this.m, presses[k] + 0.03));
            const at = nearField(thr), w = Math.max(8, Math.floor(0.03 * cand.length));
            c = cand[clamp(at - w + Math.floor(r() * 2 * w), 0, cand.length - 1)];
          }
        } else p.birth = this.M.dissolveTime(this.m, 0.97 * clamp((i + r()) / nBite, 0, 1));
        p.local.copy(c.p);
        p.field = c.f;
        p.suck = true;
        p.kind = 'bite';
        return;
      }
      const q = clamp((i - nBite + r()) / Math.max(1, N - nBite), 0, 0.9999);
      const c = cand[Math.floor(q * cand.length)];
      p.local.copy(c.p);
      p.field = c.f;
      p.kind = 'edge';
      p.suck = r() < this.suckShare;
      if (p.suck) p.life = 0.10 + 0.06 * r();
      p.birth = this.M.dissolveTime(this.m, this.eatenAt(clamp((c.f - this.lo) / this.span, 0, 1)));
    });
    this.contactSet = true;
  }

  // eaten share q when the dissolve threshold is at progress D (eatArea), else q = D
  eatenAt(D) {
    const a = this.qOfD;
    if (!a) return D;
    const x = clamp(D, 0, 1) * NA, i = Math.min(NA - 1, Math.floor(x)), f = x - i;
    return a[i] + (a[i + 1] - a[i]) * f;
  }

  // dissolve threshold progress D for an eaten share q (inverse of eatenAt)
  thresholdFor(q) {
    const a = this.qOfD;
    if (!a) return q;
    if (q <= 0) return 0;
    if (q >= 1) return 1;
    let lo = 0, hi = NA;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (a[mid] < q) lo = mid; else hi = mid; }
    const span = a[hi] - a[lo];
    return (lo + (span > 0 ? (q - a[lo]) / span : 0)) / NA;
  }

  // spin angle (rad about the coin's vertical axis), anchored so the coin brakes to face the camera at T + STOP_S; a
  // coin left behind (not licked) spins back up from the end of the touch
  spinAt(t) {
    const T = this.m.T;
    if (t < T) return OMEGA * (t - T) - 0.5 * OMEGA * STOP_S;
    const s = Math.min(1, (t - T) / STOP_S);
    let a = -0.5 * OMEGA * STOP_S + OMEGA * STOP_S * (s - 0.5 * s * s);
    if (!this.m.licked && t > this.m.Tend) {
      const u = Math.min(1, (t - this.m.Tend) / RESPIN_S);
      a += OMEGA * RESPIN_S * (u * u * u - 0.5 * u * u * u * u) + OMEGA * Math.max(0, t - this.m.Tend - RESPIN_S);
    }
    return a;
  }

  // touch reaction: the coin rocks in its own plane, damped, gone by T + 0.12 s (before the tongue can reach it)
  wobbleAt(t) {
    const d = t - this.m.T;
    if (!(this.wobble > 0) || d < 0 || d > 0.12) return 0;
    return this.wobble * 0.21 * Math.exp(-d / 0.045) * Math.sin(2 * Math.PI * 11 * d) * (1 - smoothstep(0.08, 0.12, d));
  }

  // place and draw the coin at sim time t. pos / quat = the holder's world pose (main.js: spawn spot, depth, bob, the
  // head lock of a licked coin); spawn = 0..1 pop progress, or null (no placement event: shown from the start)
  update(t, pos, quat, spawn) {
    if (this.drainMode) return this.updateDrain(t, pos, spawn);
    const m = this.m, h = this.holder, inner = this.inner;
    h.position.copy(pos);
    if (quat) h.quaternion.copy(quat); else h.quaternion.identity();
    inner.rotation.set(0, this.spinAt(t), this.wobbleAt(t));
    h.userData.sparks.visible = false;
    let sc0 = 1;
    if (spawn !== null && spawn !== undefined) {
      if (spawn <= 0) { h.visible = false; return; }
      sc0 = spawn >= 1 ? 1 : easeOutBack(spawn);
    }
    const q = m.licked ? this.M.dissolve(m, t) : null;
    const D = q === null ? null : this.thresholdFor(q);
    // drawn in: shrink about the contact point (fixed in the holder's frame; the coin has stopped turning by then)
    const sc = D === null || D <= 0 || !this.contactSet ? 1 : 1 - this.shrink * D;
    h.scale.setScalar(sc0);
    inner.scale.setScalar(this.s0 * sc);
    if (this.contact && this.contactSet && D !== null && D > 0) {
      // eatfrom=contact: the bottom of the bite notch N = C + rho * axis is kept where the contact C was (under the
      // pads), and the coin shrinks about it: the holder-frame position of model point p is s0 (C - sc N) + s0 sc p
      const rho = clamp((this.lo + this.span * D) / this.axisSlope, 0, this.notchMax);
      const N = this.tmp.copy(this.cModel).addScaledVector(this.axis, rho);
      inner.position.copy(this.cModel).addScaledVector(N, -sc).multiplyScalar(this.s0);
      this.notchDepth = rho;
    } else inner.position.copy(this.cHolder).multiplyScalar(1 - sc);
    this.uniforms.uDissolve.value = D !== null && D > 0 ? this.lo + this.span * D : -1;
    h.visible = D === null ? true : D < 1;
    inner.traverse((o) => { if (o.isMesh) o.material.opacity = 1; });
  }

  // run-3 pass (coinlook=drain): the coin at its fixed place (pos), facing the camera; its gold level falls with our
  // sugar-input clock (q = input so far / half a second: our rule), pausing whenever the input pauses; above the level it
  // is empty (pale, see-through). Used up (its first state-2 frame): it fades out over usedFade sim s. A coin that was
  // never used up keeps the share it had left, where it is, for the rest of the run (it was not used up, so it is never
  // shown eaten or collected). Pure function of sim time and the frames up to it.
  updateDrain(t, pos, spawn) {
    const h = this.holder, inner = this.inner, c = this.m.c;
    h.position.copy(pos);
    h.quaternion.identity();
    inner.rotation.set(0, 0, 0);
    inner.position.set(0, 0, 0);
    inner.scale.setScalar(this.s0);
    h.userData.sparks.visible = false;
    let sc0 = 1;
    if (spawn !== null && spawn !== undefined) {
      if (spawn <= 0) { h.visible = false; return; }
      sc0 = spawn >= 1 ? 1 : easeOutBack(spawn);
    }
    const q = this.drain ? this.drain.q(c, t) : 0;
    const used = this.drain ? this.drain.usedAt[c] : null;
    const fade = used !== null && t >= used ? 1 - smoothstep(used, used + this.usedFade, t) : 1;
    this.drainQ = q;
    this.uniforms.uDrainOn.value = q > 1e-6 ? 1 : 0;
    this.uniforms.uLevel.value = MODEL_R * (1 - 2 * q);
    if (this.glass === 'frost') {
      // fix pass (coinglass=frost): opaque to the end; used up, it shrinks to nothing about its centre over usedFade
      // (the same curve and the same hidden frame as the fade it replaces, so the close-up's keep sphere ends as before)
      this.uniforms.uFade.value = 1;
      this.drainScale = fade;
      h.scale.setScalar(sc0 * fade);
    } else {
      this.uniforms.uFade.value = fade;
      this.drainScale = 1 - 0.12 * (1 - fade);
      h.scale.setScalar(sc0 * (1 - 0.12 * (1 - fade)));
    }
    h.visible = fade > 0.003;
  }

  // spawn ring, touch ring and sparkles at sim time t; tipWorld = the labellum tip now; pxPerMM = screen scale
  // (device px per mm)
  updateFX(t, tipWorld, pxPerMM) {
    const m = this.m;
    // spawn ring: widens and fades over 0.16 s (sim) from the placement
    if (this.spawnT !== null) {
      const u = (t - this.spawnT) / 0.16;
      if (u >= 0 && u < 1) {
        const rad = 0.35 + 1.05 * (1 - (1 - u) * (1 - u));
        this.spawnRing.visible = true;
        this.spawnRing.position.copy(this.holder.position);
        this.spawnRing.scale.set(2 * rad, 2 * rad, 1);
        this.spawnRing.material.opacity = 0.8 * (1 - smoothstep(0.3, 1, u)) * smoothstep(0, 0.1, u);
      } else this.spawnRing.visible = false;
    }
    // touch ring: expands and fades over 90 ms (sim) from the touch; it rides with the coin (a real fly walks on)
    if (this.ring) {
      const u = (t - m.T) / 0.09;
      if (u >= 0 && u < 1) {
        this.ring.visible = true;
        this.ring.position.copy(this.touchPoint);
        if (this.touchRel) this.ring.position.copy(this.holder.position).add(this.touchRel);
        const rad = 0.05 + 0.42 * (1 - (1 - u) * (1 - u));
        this.ring.scale.set(2 * rad, 2 * rad, 1);
        this.ring.material.opacity = 0.95 * (1 - smoothstep(0.35, 1, u)) * smoothstep(0, 0.08, u);
      } else this.ring.visible = false;
    }
    if (!this.n || !this.contactSet || !m.licked || t < m.tc - 0.01 || t > m.Tend + 0.45) { this.points.visible = false; return; }
    this.inner.updateWorldMatrix(true, false);
    const M = this.inner.matrixWorld;
    const centre = this.tmp2.setFromMatrixPosition(M);
    const pos = this.aPos.array, size = this.aSize.array, alpha = this.aAlpha.array;
    let any = false;
    this.parts.forEach((p, i) => {
      for (let k = 0; k < 3; k++) { alpha[3 * i + k] = 0; size[3 * i + k] = 0; }
      const age = t - p.birth;
      if (!(age >= 0 && age <= p.life + (p.suck ? TRAIL[2] * p.life : 0))) return;
      const src = this.tmp.copy(p.local).applyMatrix4(M);
      if (p.suck) {
        // streams into the labellum along a slight arc, in front of the coin's face, with a short fading trail
        const dx = tipWorld.x - src.x, dy = tipWorld.y - src.y;
        const len = Math.hypot(dx, dy) || 1;
        for (let k = 0; k < 3; k++) {
          const s = age / p.life - TRAIL[k];
          if (s < 0 || s > 1) continue;
          const e = s * s * (3 - 2 * s);
          const bow = Math.sin(Math.PI * s) * p.arc;
          const j = 3 * (3 * i + k);
          pos[j] = src.x + dx * e - (dy / len) * bow;
          pos[j + 1] = src.y + dy * e + (dx / len) * bow;
          pos[j + 2] = src.z + (tipWorld.z + 0.05 - src.z) * e + 0.04 * Math.sin(Math.PI * s);
          alpha[3 * i + k] = TRAIL_A[k] * smoothstep(0, 0.12, s) * (1 - smoothstep(0.8, 1, s));
          size[3 * i + k] = TRAIL_S[k] * p.size * (p.kind === 'bite' ? 0.85 : 1) * (1 - 0.5 * s);
          any = true;
        }
      } else {
        // drifts out and up, twinkling, then fades
        const s = age / p.life;
        const ox = src.x - centre.x, oy = src.y - centre.y;
        const ol = Math.hypot(ox, oy) || 1;
        const d = p.speed * age * (1 - 0.35 * s);
        const j = 3 * (3 * i);
        pos[j] = src.x + (ox / ol) * d * 0.55;
        pos[j + 1] = src.y + (oy / ol) * d * 0.35 + p.up * d;
        pos[j + 2] = src.z + 0.15 * d + 0.02;
        alpha[3 * i] = smoothstep(0, 0.08, s) * (1 - smoothstep(0.5, 1, s));
        size[3 * i] = p.size * (0.7 + 0.3 * Math.sin(p.tw + 2 * Math.PI * 9 * t));
        any = true;
      }
    });
    this.points.visible = any;
    if (!any) return;
    this.aPos.needsUpdate = true;
    this.aSize.needsUpdate = true;
    this.aAlpha.needsUpdate = true;
    this.points.material.uniforms.uPx.value = pxPerMM;
  }
}

function easeOutBack(x) {
  const c1 = 1.9, c3 = c1 + 1;
  return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2);
}

export { OMEGA, STOP_S, MODEL_R, SPAWN_S, SHRINK_C, easeOutBack };
