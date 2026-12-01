// The fly's body for the replay: NeuroMechFly v2 meshes (FlyGym, Apache-2.0; micro-CT of a real fly), articulated with
// the same joint rule as MuJoCo: child rotation = quat(segment) * R(dof_1) * R(dof_2) * R(dof_3), dofs in the
// recording's axis order, each about its axis in the child frame; roll/yaw axes flipped on the right side.
// Everything inside the returned group is in the fly's own frame (MuJoCo: x forward, y left, z up, mm).
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { fetchJSON, hash3, smoothstep, clamp } from './util.js';

const AXES = { pitch: new THREE.Vector3(0, 1, 0), roll: new THREE.Vector3(0, 0, 1), yaw: new THREE.Vector3(1, 0, 0) };
const DEG = Math.PI / 180;

function srgbToLinear(rgb) {
  const c = new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
  return [c.r, c.g, c.b];
}

// Fresnel rim term added to a standard/physical material: lifts the small fly off the background.
// top > 0 (v2 look) weights the rim toward the upper edges, like a soft light from above and behind.
function addRim(material, color, strength, top = 0) {
  material.onBeforeCompile = (shader) => {
    shader.uniforms.rimColor = { value: new THREE.Color(color) };
    shader.uniforms.rimStrength = { value: strength };
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', 'uniform vec3 rimColor;\nuniform float rimStrength;\nvoid main() {')
      .replace('#include <opaque_fragment>',
        'vec3 rimV = isOrthographic ? vec3(0.0, 0.0, 1.0) : normalize(vViewPosition);\n' +
        'float rimF = pow(1.0 - clamp(abs(dot(normal, rimV)), 0.0, 1.0), 3.0);\n' +
        (top > 0 ? `rimF *= mix(1.0, smoothstep(-0.35, 0.65, normal.y), ${top.toFixed(3)});\n` : '') +
        'outgoingLight += rimColor * rimF * rimStrength;\n#include <opaque_fragment>');
  };
  material.customProgramCacheKey = () => 'rim' + strength.toFixed(3) + (top > 0 ? 't' + top.toFixed(3) : '');
}

// Per-vertex colour: segment colour, gentle variation, dark bands on the abdomen tergites.
function bakeColours(geom, seg, colours, meshInfo) {
  const pos = geom.getAttribute('position');
  const n = pos.count;
  const col = new Float32Array(n * 3);
  const c = colours[seg.material] || { rgb: [0.6, 0.45, 0.2] };
  const base = srgbToLinear(c.rgb);
  const grad = c.grad ? srgbToLinear(c.grad) : null;
  const dark = srgbToLinear([0.20, 0.12, 0.06]);
  const bmin = meshInfo.bbox_min, bmax = meshInfo.bbox_max;
  const isAbd = seg.material === 'abdomen' || seg.material === 'abdomen_tip';
  for (let i = 0; i < n; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    let r = base[0], g = base[1], b = base[2];
    if (isAbd) {
      const u = (x - bmin[0]) / Math.max(1e-6, bmax[0] - bmin[0]);   // 0 = posterior end of the segment
      const zn = (z - bmin[2]) / Math.max(1e-6, bmax[2] - bmin[2]);  // 0 = ventral, 1 = dorsal
      const belly = 1 - smoothstep(0.25, 0.6, zn);
      if (grad) {                                                     // pale belly, as in flygym's gradient texture
        r += (grad[0] - r) * belly * 0.8; g += (grad[1] - g) * belly * 0.8; b += (grad[2] - b) * belly * 0.8;
      }
      const band = (1 - smoothstep(0.18, 0.5, u)) * smoothstep(0.35, 0.7, zn) * (seg.material === 'abdomen_tip' ? 1.0 : 0.85);
      r += (dark[0] - r) * band; g += (dark[1] - g) * band; b += (dark[2] - b) * band;
    }
    const v = 0.9 + 0.2 * hash3(x * 40, y * 40, z * 40);              // fine mottling (flygym uses random marks)
    col[3 * i] = r * v; col[3 * i + 1] = g * v; col[3 * i + 2] = b * v;
  }
  geom.setAttribute('color', new THREE.BufferAttribute(col, 3));
}

// Fix round 1 (2026-11-04): the compound eye's facets. A real Drosophila eye is about 750 lenses (ommatidia), each about
// 16 um across, in a hexagonal lattice; at 1:1 a smooth red ball reads as a toy. On the eye material: a hexagonal
// lattice in the eye's own (x, z) plane (the eye bulges along y), each lens a tiny dome (the normal tilts toward its
// rim) with a slightly darker rim; the clear coat follows at half strength, so the highlight breaks into rows of glints.
// The pattern fades out where a lens gets smaller than about 4 px (no shimmer in wide shots). Chained after the rim.
function addEyeFacets(material, cellMM = 0.0165) {
  const NL = String.fromCharCode(10);
  const prev = material.onBeforeCompile;
  const prevKey = material.customProgramCacheKey ? material.customProgramCacheKey.bind(material) : () => '';
  material.onBeforeCompile = (shader, r) => {
    if (prev) prev.call(material, shader, r);
    shader.uniforms.uFacetCell = { value: cellMM };
    shader.vertexShader = shader.vertexShader
      .replace('void main() {', ['varying vec3 vEyeObj;', 'varying vec3 vEyeTx;', 'varying vec3 vEyeTz;', 'void main() {'].join(NL))
      .replace('#include <begin_vertex>', ['#include <begin_vertex>', 'vEyeObj = position;',
        'vEyeTx = normalize(normalMatrix * vec3(1.0, 0.0, 0.0));',
        'vEyeTz = normalize(normalMatrix * vec3(0.0, 0.0, 1.0));'].join(NL));
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', [
        'uniform float uFacetCell;',
        'varying vec3 vEyeObj;',
        'varying vec3 vEyeTx;',
        'varying vec3 vEyeTz;',
        'vec2 eyeHex(vec2 p) {',
        '  vec2 rr = vec2(1.0, 1.7320508);',
        '  vec2 hh = rr * 0.5;',
        '  vec2 a = mod(p, rr) - hh;',
        '  vec2 b = mod(p - hh, rr) - hh;',
        '  return dot(a, a) < dot(b, b) ? a : b;',
        '}',
        'void main() {'].join(NL))
      .replace('#include <normal_fragment_maps>', [
        '#include <normal_fragment_maps>',
        'vec2 eP = vEyeObj.xz / uFacetCell;',
        'vec2 eG = eyeHex(eP);',
        'float eW = max(fwidth(eP.x), fwidth(eP.y));',
        'float eFade = 1.0 - smoothstep(0.16, 0.34, eW);',
        'float eD = max(dot(abs(eG), vec2(0.5, 0.8660254)), abs(eG.x));',
        'vec3 eTilt = (vEyeTx * eG.x + vEyeTz * eG.y) * 1.25 * eFade;',
        'normal = normalize(normal + eTilt);',
        'diffuseColor.rgb *= mix(1.0, 0.78, smoothstep(0.36, 0.5, eD) * eFade);'].join(NL))
      .replace('#include <clearcoat_normal_fragment_begin>', ['#include <clearcoat_normal_fragment_begin>',
        '#ifdef USE_CLEARCOAT', 'clearcoatNormal = normalize(clearcoatNormal + eTilt * 0.5);', '#endif'].join(NL));
  };
  material.customProgramCacheKey = () => prevKey() + '|eyefacets' + cellMM;
}

// Fix round 1 (2026-11-04): smooth 3D value noise (cubic fade), 0..1, for mottling on the dense remeshed body. The old
// per-vertex hash was fine on 2,000-face parts; on the remeshed parts it would be a fine speckle that shimmers.
function vnoise3(x, y, z) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const fx = x - xi, fy = y - yi, fz = z - zi;
  const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy), w = fz * fz * (3 - 2 * fz);
  const h = (i, j, k) => hash3((xi + i) / 7919 + 0.123, (yi + j) / 104729 + 0.456, (zi + k) / 1299709 + 0.789);
  const l = (a, b, t) => a + (b - a) * t;
  return l(l(l(h(0, 0, 0), h(1, 0, 0), u), l(h(0, 1, 0), h(1, 1, 0), u), v),
    l(l(h(0, 0, 1), h(1, 0, 1), u), l(h(0, 1, 1), h(1, 1, 1), u), v), w);
}

// Fix round 1 (the owner's premium bar): the colours of a real Drosophila melanogaster male on the remeshed body.
//   body      tan, a little less orange than flygym's caramel; faint darker dorsal stripes on the thorax
//   abdomen   pale tan with a dark band along the POSTERIOR margin of each tergite (A2-A4), wrapping down the sides
//             and fading out toward the pale belly (sternites); A5 and A6 almost fully dark (the male's dark tip),
//             a thin paler margin at the front of A5 so it still reads as banding
//   legs      pale yellowish tan, palest toward the tarsi
// Only colours: the shapes, the rig and the animation are untouched. Smooth noise mottling (no per-vertex speckle).
const FLY_COL_V2 = {
  body: [0.63, 0.44, 0.18], antenna: [0.64, 0.46, 0.21], abdomen: [0.75, 0.58, 0.31], abdomen_tip: [0.75, 0.58, 0.31],
  coxa: [0.66, 0.50, 0.27], femur: [0.68, 0.52, 0.28], tibia: [0.70, 0.54, 0.30], tarsus: [0.72, 0.56, 0.32],
  haltere: [0.70, 0.56, 0.36], arista: [0.26, 0.20, 0.16],
};
const DEBUG_BANDS = typeof location !== 'undefined' && /flybanddebug=1/.test(location.search);
const BAND = [0.105, 0.072, 0.045];        // tergite band: dark brown-black
const BELLY = [0.84, 0.74, 0.56];          // the pale ventral side (sternites)

function bakeColoursV2(geom, seg, colours, meshInfo) {
  const pos = geom.getAttribute('position');
  const n = pos.count;
  const col = new Float32Array(n * 3);
  const rgb = FLY_COL_V2[seg.material] || (colours[seg.material] && colours[seg.material].rgb) || [0.6, 0.45, 0.2];
  const base = srgbToLinear(rgb), dark = srgbToLinear(BAND), belly = srgbToLinear(BELLY);
  const bmin = meshInfo.bbox_min, bmax = meshInfo.bbox_max;     // the ORIGINAL box (stable band coordinates)
  const isAbd = seg.material === 'abdomen' || seg.material === 'abdomen_tip';
  const isThorax = seg.name === 'c_thorax';
  const mir = seg.mirror ? -1 : 1;
  for (let i = 0; i < n; i++) {
    const x = pos.getX(i), y = pos.getY(i) * mir, z = pos.getZ(i);
    let r = base[0], g = base[1], b = base[2];
    if (isAbd) {
      // the tergite bands and the pale belly are painted by FlyRig.paintAbdomenV2() in the body frame (it needs the
      // neighbouring segments: each tergite's exposed part is its posterior part, the rest lies under the one in front)
    } else if (isThorax) {
      // faint darker dorsal stripes on the scutum (two, either side of the midline)
      const zn = (z - bmin[2]) / Math.max(1e-6, bmax[2] - bmin[2]);
      const st = smoothstep(0.55, 0.85, zn) * Math.exp(-(((Math.abs(y) - 0.12) / 0.05) ** 2)) * 0.22;
      r *= 1 - st; g *= 1 - st; b *= 1 - st * 0.8;
    }
    const v = 0.94 + 0.12 * vnoise3(x * 22 + 3.1, y * 22 + 1.7, z * 22 + 5.3);  // soft mottling
    col[3 * i] = r * v; col[3 * i + 1] = g * v; col[3 * i + 2] = b * v;
  }
  geom.setAttribute('color', new THREE.BufferAttribute(col, 3));
}

// Real flies have a paler proboscis than the head capsule, palest at the labellum (the two pads at the tip). With
// tint > 0 the rostrum is lightened a little and the haustellum toward its tip (its mesh includes the labellum).
function tintProboscis(geom, segName, tint) {
  if (!(tint > 0)) return;
  const pos = geom.getAttribute('position'), col = geom.getAttribute('color');
  const pale = srgbToLinear(segName === 'c_haustellum' ? [0.90, 0.80, 0.60] : [0.78, 0.62, 0.40]);
  for (let i = 0; i < pos.count; i++) {
    const w = segName === 'c_haustellum' ? tint * (0.3 + 0.7 * smoothstep(0.10, 0.28, pos.getX(i))) : tint * 0.35;
    col.setXYZ(i, col.getX(i) + (pale[0] - col.getX(i)) * w, col.getY(i) + (pale[1] - col.getY(i)) * w,
      col.getZ(i) + (pale[2] - col.getZ(i)) * w);
  }
  col.needsUpdate = true;
}

// v4 proboscis skin (fix pass F4): a tube along a planar curve in the x-z plane from (a0, 0, 0) to (a1, 0, 0), straight,
// or leaving its start turned by `bend` (rad, toward +z) and arriving straight along +x (a cubic Bezier), so the far end
// stays on the IK's straight link. Radius r0 -> r1 with rounded, not bulging, ends (a capsule profile); zk squashes it
// across within the curve's plane; grad = [[u, [r, g, b] sRGB], ...] vertex colours along its length.
function sweptTube({ a0, a1, r0, r1, zk = 1, grad, bend = 0, nSeg = 64, nRad = 30 }) {
  const L = a1 - a0, k = 0.38 * L;
  const P = [[a0, 0], [a0 + k * Math.cos(bend), k * Math.sin(bend)], [a1 - k, 0], [a1, 0]];
  const bez = (u) => {
    const v = 1 - u, b0 = v * v * v, b1 = 3 * v * v * u, b2 = 3 * v * u * u, b3 = u * u * u;
    return [b0 * P[0][0] + b1 * P[1][0] + b2 * P[2][0] + b3 * P[3][0], b0 * P[0][1] + b1 * P[1][1] + b2 * P[2][1] + b3 * P[3][1]];
  };
  const NA = 600, lens = new Float64Array(NA + 1);
  let prev = bez(0);
  for (let i = 1; i <= NA; i++) { const p = bez(i / NA); lens[i] = lens[i - 1] + Math.hypot(p[0] - prev[0], p[1] - prev[1]); prev = p; }
  const total = lens[NA];
  const uOfS = (s) => {
    let lo = 0, hi = NA;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (lens[m] < s) lo = m; else hi = m; }
    return (lo + (s - lens[lo]) / Math.max(1e-12, lens[hi] - lens[lo])) / NA;
  };
  const colAt = (u) => {
    let i = 0;
    while (i < grad.length - 2 && u > grad[i + 1][0]) i++;
    const [ua, ca] = grad[i], [ub, cb] = grad[i + 1];
    const f = clamp((u - ua) / Math.max(1e-9, ub - ua), 0, 1);
    return srgbToLinear([0, 1, 2].map((c) => ca[c] + (cb[c] - ca[c]) * f));
  };
  const pos = [], col = [], idx = [];
  for (let i = 0; i <= nSeg; i++) {
    const w = 0.5 - 0.5 * Math.cos((Math.PI * i) / nSeg);                 // denser near the ends (the rounded caps)
    const s = w * total, u = uOfS(s);
    const c = bez(u), du = Math.min(1, u + 1e-4), dl = Math.max(0, u - 1e-4);
    const pa = bez(dl), pb = bez(du);
    let tx = pb[0] - pa[0], tz = pb[1] - pa[1];
    const tl = Math.hypot(tx, tz) || 1; tx /= tl; tz /= tl;
    const nx = -tz, nz = tx;                                              // in-plane normal
    const rl = r0 + (r1 - r0) * w, e = Math.min(s, total - s);
    const r = e < rl ? rl * Math.sqrt(Math.max(0, 1 - ((rl - e) / rl) ** 2)) : rl;
    const rgb = colAt(w);
    for (let j = 0; j < nRad; j++) {
      const a = (2 * Math.PI * j) / nRad, ca = Math.cos(a) * zk, sa = Math.sin(a);
      pos.push(c[0] + r * ca * nx, r * sa, c[1] + r * ca * nz);
      col.push(rgb[0], rgb[1], rgb[2]);
    }
  }
  for (let i = 0; i < nSeg; i++) {
    for (let j = 0; j < nRad; j++) {
      const a = i * nRad + j, b = i * nRad + ((j + 1) % nRad), c = (i + 1) * nRad + j, d = (i + 1) * nRad + ((j + 1) % nRad);
      idx.push(a, c, b, b, c, d);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

function wrapPi(a) {
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a <= -Math.PI) a += 2 * Math.PI;
  return a;
}

function mirrorY(g) {
  const m = g.clone();
  const p = m.getAttribute('position').array.slice();
  const nn = m.getAttribute('normal').array.slice();
  for (let i = 1; i < p.length; i += 3) { p[i] = -p[i]; nn[i] = -nn[i]; }
  m.setAttribute('position', new THREE.BufferAttribute(p, 3));
  m.setAttribute('normal', new THREE.BufferAttribute(nn, 3));
  const idx = m.getIndex().array.slice();
  for (let i = 0; i < idx.length; i += 3) { const t = idx[i + 1]; idx[i + 1] = idx[i + 2]; idx[i + 2] = t; }
  m.setIndex(new THREE.BufferAttribute(idx, 1));
  return m;
}

export class FlyRig {
  constructor(manifest, buffer, opts = {}) {
    this.manifest = manifest;
    this.group = new THREE.Group();          // world pose set by the replay (three.js frame)
    this.group.name = 'fly';
    this.nodes = {};
    this.baseQuat = {};
    this.dofs = {};                          // segment -> [{axis, key}] in axis order
    this.angles = {};                        // dof key -> radians (current)
    this.axisOrder = manifest.neutral_pose.axis_order;
    const neutral = manifest.neutral_pose.angles;
    this.neutral = {};
    for (const k in neutral) this.neutral[k] = neutral[k] * DEG;

    const readGeoms = (man, buf) => {
      const out = {};
      for (const [name, m] of Object.entries(man.meshes)) {
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, m.pos_offset, m.n_vert * 3), 3));
        g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(buf, m.nrm_offset, m.n_vert * 3), 3));
        g.setIndex(new THREE.BufferAttribute(new Uint16Array(buf, m.idx_offset, m.n_index), 1));
        out[name] = g;
      }
      return out;
    };
    const geoms = readGeoms(manifest, buffer);
    // fix round 1: the remeshed body (tools/fly_remesh.py) is what is DRAWN; the original meshes stay the source of
    // every geometric fact the page uses (boxes for the camera locks and framing, the proboscis' IK lengths), so the
    // cameras, time maps and animation are exactly as before
    const drawGeoms = opts.drawManifest && opts.drawBuffer ? readGeoms(opts.drawManifest, opts.drawBuffer) : null;
    this.meshLook = drawGeoms ? 'v2' : 'v1';
    this.colLook = opts.colours === 'v2' ? 'v2' : 'v1';

    this.mats = {
      chitin: new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.42, metalness: 0.0,
        clearcoat: 0.55, clearcoatRoughness: 0.32, sheen: 0.25, sheenRoughness: 0.5, sheenColor: new THREE.Color('#ffe2b0') }),
      eye: new THREE.MeshPhysicalMaterial({ color: new THREE.Color('#c3291b'), roughness: 0.32, metalness: 0.0,
        clearcoat: 0.9, clearcoatRoughness: 0.18, sheen: 0.4, sheenColor: new THREE.Color('#ff8a6a') }),
      wing: new THREE.MeshPhysicalMaterial({ color: new THREE.Color('#eef3fb'), roughness: 0.12, metalness: 0.0,
        transparent: true, opacity: 0.30, side: THREE.DoubleSide, depthWrite: false,
        iridescence: 0.9, iridescenceIOR: 1.35, iridescenceThicknessRange: [180, 520] }),
    };
    if (opts.rim === undefined || opts.rimColor === undefined) {   // v1 look: the original rim
      addRim(this.mats.chitin, '#fff1d6', 0.55);
      addRim(this.mats.eye, '#ffb199', 0.45);
      this.rimArgs = ['#fff1d6', 0.55, 0];
    } else {                                                       // v2 look: warmer, top-weighted rim
      addRim(this.mats.chitin, opts.rimColor, opts.rim, opts.rimTop || 0);
      addRim(this.mats.eye, opts.rimEyeColor || '#ffb38f', opts.rim * (0.45 / 0.55), opts.rimTop || 0);
      this.rimArgs = [opts.rimColor, opts.rim, opts.rimTop || 0];
    }
    if (opts.colours === 'v2' && opts.eyeFacets !== false) addEyeFacets(this.mats.eye);
    this.segMesh = {};

    for (const seg of manifest.segments) {
      const node = new THREE.Group();
      node.name = seg.name;
      const q = seg.quat_wxyz;
      this.baseQuat[seg.name] = new THREE.Quaternion(q[1], q[2], q[3], q[0]).normalize();
      if (seg.parent) node.position.set(seg.pos[0], seg.pos[1], seg.pos[2]);
      node.quaternion.copy(this.baseQuat[seg.name]);
      let g = geoms[seg.mesh];
      if (seg.mirror) g = mirrorY(g); else g = g.clone();
      if (drawGeoms && drawGeoms[seg.mesh] && opts.drawManifest.meshes[seg.mesh].remeshed) {
        // draw the remeshed part, but keep the original part's box (camera locks, body box, touch points)
        g.computeBoundingBox();
        const keepBox = g.boundingBox.clone();
        g = seg.mirror ? mirrorY(drawGeoms[seg.mesh]) : drawGeoms[seg.mesh].clone();
        g.boundingBox = keepBox;
      }
      const kind = seg.material === 'wing' ? 'wing' : seg.material === 'eye' ? 'eye' : 'chitin';
      if (kind === 'chitin') {
        if (this.colLook === 'v2') bakeColoursV2(g, seg, manifest.colours, manifest.meshes[seg.mesh]);
        else bakeColours(g, seg, manifest.colours, manifest.meshes[seg.mesh]);
      }
      if (kind === 'chitin' && (seg.name === 'c_rostrum' || seg.name === 'c_haustellum')) tintProboscis(g, seg.name, opts.tongueTint || 0);
      const mesh = new THREE.Mesh(g, this.mats[kind]);
      mesh.castShadow = kind !== 'wing';
      mesh.receiveShadow = kind !== 'wing';
      if (kind === 'wing') mesh.renderOrder = 2;
      node.add(mesh);
      this.segMesh[seg.name] = mesh;
      this.nodes[seg.name] = node;
      if (seg.parent) this.nodes[seg.parent].add(node); else this.group.add(node);
    }
    this.root = this.nodes['c_thorax'];
    if (this.colLook === 'v2') this.paintAbdomenV2();
    this.setAxisOrder(this.axisOrder);
    this.initProboscis(geoms);
    this.skin = null;
    if (opts.tongueSkin && this.prob) this.buildTongueSkin(opts);
    const hm = manifest.meshes[manifest.segments.find((s) => s.name === 'c_head')?.mesh];
    // head size and centre in the head frame (x forward, z up), from its mesh box (for the close-up framing)
    this.headInfo = hm ? { height: hm.bbox_max[2] - hm.bbox_min[2],
      centre: new THREE.Vector3((hm.bbox_min[0] + hm.bbox_max[0]) / 2, 0, (hm.bbox_min[2] + hm.bbox_max[2]) / 2) } : null;
  }

  // Fix round 1: the abdomen of a real Drosophila melanogaster male, painted in the fly's body frame (rest pose).
  // NeuroMechFly's abdominal segments overlap like roof tiles: each segment's exposed part is its POSTERIOR part (its
  // front lies under the segment ahead of it). A real tergite carries a dark band along its posterior margin; in the
  // male the last two (A5, A6) are dark all over. So every vertex gets d = its distance (along the body axis) from its
  // own segment's posterior rim at the same angle around the axis; the band is d < width (A1+2 0.10 mm, A3 0.075, A4
  // 0.08; A5 0.17 of its 0.19 mm, leaving a thin pale front margin; A6 all), on the back and the sides, fading out
  // toward the pale belly (the sternites). Smooth edges, a faint wobble; colours only (the shapes are untouched).
  paintAbdomenV2() {
    const W = { c_abdomen12: 0.135, c_abdomen3: 0.115, c_abdomen4: 0.115, c_abdomen5: 0.205, c_abdomen6: 9 };
    const dark = srgbToLinear(BAND), belly = srgbToLinear(BELLY);
    this.group.updateMatrixWorld(true);
    const inv = new THREE.Matrix4().copy(this.group.matrixWorld).invert();
    const m = new THREE.Matrix4(), v = new THREE.Vector3();
    const NB = 48;
    for (const name of Object.keys(W)) {
      const mesh = this.segMesh[name];
      if (!mesh) continue;
      m.multiplyMatrices(inv, mesh.matrixWorld);
      const pos = mesh.geometry.getAttribute('position'), col = mesh.geometry.getAttribute('color');
      const n = pos.count, bx = new Float32Array(n), by = new Float32Array(n), bz = new Float32Array(n);
      let zc = 0;
      for (let i = 0; i < n; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(m);
        bx[i] = v.x; by[i] = v.y; bz[i] = v.z; zc += v.z;
      }
      zc /= Math.max(1, n);
      // the posterior rim per angle bucket (min body x), smoothed over the neighbouring buckets
      const rim = new Float32Array(NB).fill(Infinity), th = new Float32Array(n), bk = new Int32Array(n);
      for (let i = 0; i < n; i++) {
        th[i] = Math.atan2(bz[i] - zc, Math.abs(by[i]) + 1e-6);          // +pi/2 dorsal, 0 the side, -pi/2 ventral
        bk[i] = Math.min(NB - 1, Math.max(0, Math.floor(((th[i] + Math.PI / 2) / Math.PI) * NB)));
        rim[bk[i]] = Math.min(rim[bk[i]], bx[i]);
      }
      let last = Infinity;
      for (let k = 0; k < NB; k++) if (Number.isFinite(rim[k])) { last = rim[k]; break; }
      for (let k = 0; k < NB; k++) { if (!Number.isFinite(rim[k])) rim[k] = last; else last = rim[k]; }
      const rs = new Float32Array(NB);
      for (let k = 0; k < NB; k++) {
        let acc = 0, wsum = 0;
        for (let j = -3; j <= 3; j++) { const kk = Math.min(NB - 1, Math.max(0, k + j)); const w = 1 / (1 + Math.abs(j)); acc += rim[kk] * w; wsum += w; }
        rs[k] = acc / wsum;
      }
      const width = W[name];
      for (let i = 0; i < n; i++) {
        let r = col.getX(i), g = col.getY(i), b = col.getZ(i);
        const t = th[i];
        const bel = 1 - smoothstep(-1.0, -0.5, t);                        // the pale ventral side
        r += (belly[0] - r) * bel * 0.55; g += (belly[1] - g) * bel * 0.55; b += (belly[2] - b) * bel * 0.55;
        const side = smoothstep(-0.70, -0.30, t);                          // bands on the back and the sides only
        const d = bx[i] - rs[bk[i]];
        const wob = 0.012 * (vnoise3(bx[i] * 26, by[i] * 26, bz[i] * 26) - 0.5);
        const band = (1 - smoothstep(width - 0.018, width + 0.018, d + wob)) * side;
        const k = band * 0.93;
        r += (dark[0] - r) * k; g += (dark[1] - g) * k; b += (dark[2] - b) * k;
        if (DEBUG_BANDS) { r = Math.min(1, d * 5); g = side; b = band; }
        col.setXYZ(i, r, g, b);
      }
      col.needsUpdate = true;
      if (/flybandlog=1/.test(location.search)) {
        let nb = 0, sr = 0;
        for (let i = 0; i < n; i++) { const c = col.getX(i); if (c < 0.05) nb++; sr += c; }
        console.log('paintAbdomenV2', name, 'verts', n, 'dark', nb, 'mean r', (sr / n).toFixed(3), 'width', width, 'zc', zc.toFixed(3));
      }
    }
  }

  // Proboscis (tongue): NeuroMechFly's rostrum (hinged under the front of the head) and haustellum (its mesh ends in
  // the labellum), each on its pitch joint. At rest they are folded under the head in a Z (rostrum back, haustellum
  // forward). Geometry for a planar two-link IK in the head frame (x forward, z up): hinge H, rostrum link a0 (to the
  // haustellum joint), labellum tip b0 (the haustellum vertex farthest from its joint).
  initProboscis(geoms) {
    this.prob = null;
    const seg = (n) => this.manifest.segments.find((s) => s.name === n);
    const r = seg('c_rostrum'), h = seg('c_haustellum');
    if (!r || !h || r.parent !== 'c_head' || h.parent !== 'c_rostrum') return;
    const ident = (q) => Math.abs(q[0] - 1) < 1e-6 && Math.abs(q[1]) + Math.abs(q[2]) + Math.abs(q[3]) < 1e-6;
    if (!ident(r.quat_wxyz) || !ident(h.quat_wxyz)) return;
    const p = geoms[h.mesh].getAttribute('position');
    let bx = 0, bz = 0, best = -1;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i), z = p.getZ(i), d = x * x + z * z;
      if (x > 0 && d > best) { best = d; bx = x; bz = z; }
    }
    const H = { x: r.pos[0], z: r.pos[2] }, A = { x: h.pos[0], z: h.pos[2] };
    this.prob = { H, La: Math.hypot(A.x, A.z), Lb: Math.hypot(bx, bz), phiA0: Math.atan2(A.z, A.x),
      phiB0: Math.atan2(bz, bx), tip: new THREE.Vector3(bx, 0, bz) };
    this.prob.L = this.prob.La + this.prob.Lb;
  }

  // Extended-proboscis skin (ours, tongueskin=1). NeuroMechFly's rostrum and haustellum meshes are the retracted
  // shapes: a folded membrane and a folded pad, which look like crumpled paper when swung out. In a real fly the
  // extended rostrum is that membrane pushed out by hemolymph pressure into a smooth cone. So, on the same two joints:
  // as the proboscis unfolds, each folded mesh is squashed toward its segment's axis and a smooth skin inflates around
  // it - a tapered rostrum (0.25 mm wide at the head), a narrower haustellum, and the labellum's two pads at the tip
  // (0.23 mm across), pale as in real flies. Fly-scale: 0.37 + 0.37 mm of links, about the head's height.
  // The two pads (labellar lobes) sit left and right in a real fly, so a strict side view shows only one; here the
  // pair is rolled about the haustellum's axis by labRoll degrees so the side camera sees both pads, one above the
  // other, with the groove between them. Each pad is hinged at its base and opens by up to labOpen degrees while the
  // tip is on a coin (setLabellumOpen; the real labellum opens its lobes onto food). labHair adds short dark taste
  // bristles along the pads' outer rims.
  buildTongueSkin(opts = {}) {
    const pb = this.prob;
    if (opts.tongueLook === 'v5' || !opts.tongueLook) return this.buildTongueSkinV5(opts);
    if (opts.tongueLook !== 'v2' && opts.tongueLook !== 'v3') return this.buildTongueSkinV4(opts);
    const v3 = opts.tongueLook !== 'v2';
    this.tongueLook = v3 ? 'v3' : 'v2';
    const srgb = (r, g, b) => new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace);
    const mat = (c, rough, cc, extra = {}) => {
      const m = new THREE.MeshPhysicalMaterial({ color: c, roughness: rough, metalness: 0, clearcoat: cc,
        clearcoatRoughness: 0.3, sheen: 0.35, sheenRoughness: 0.5, sheenColor: new THREE.Color('#fff0d2'), ...extra });
      addRim(m, this.rimArgs[0], this.rimArgs[1], this.rimArgs[2]);
      return m;
    };
    // v3 (run-1 pass, CHECK_tongue T5: "a mannequin arm with a cotton bud"): the haustellum takes the legs' tan-brown
    // (femur/tibia, sclerotised), the rostrum stays pale and soft (a membrane) with faint rings, the pads are pale pink
    this.skinMats = v3
      ? [mat(new THREE.Color(1, 1, 1), 0.58, 0.18, { vertexColors: true, sheen: 0.45 }),
        mat(srgb(0.63, 0.43, 0.17), 0.42, 0.5, { sheen: 0.12 }),
        mat(new THREE.Color(1, 1, 1), 0.38, 0.65, { vertexColors: true, sheenColor: new THREE.Color('#ffe4e4') })]
      : [mat(srgb(0.80, 0.66, 0.45), 0.5, 0.35), mat(srgb(0.68, 0.50, 0.28), 0.45, 0.5),
        mat(new THREE.Color(1, 1, 1), 0.34, 0.8, { vertexColors: true })];
    // a capsule-like solid of revolution along +x from a0 to a1, radius r0 -> r1, rounded ends (capPow: 5 = nearly
    // flat, 2 = round); z squashed by zk
    const tube = (a0, a1, r0, r1, zk, capPow = 5) => {
      const pts = [];
      const N = 40;
      for (let i = 0; i <= N; i++) {
        const u = i / N;
        const cap = Math.pow(Math.max(0, 1 - Math.pow(Math.abs(2 * u - 1), capPow)), 1 / capPow);
        pts.push(new THREE.Vector2(Math.max(1e-4, (r0 + (r1 - r0) * u) * cap), a0 + (a1 - a0) * u));
      }
      pts[0].x = 0; pts[N].x = 0;
      const g = new THREE.LatheGeometry(pts, 32);
      g.rotateZ(-Math.PI / 2);                                    // lathe axis y -> x
      g.scale(1, 1, zk);
      return g;
    };
    // vertex colours: base colour with faint darker rings every `pitch` mm along x (the rostrum's folded membrane)
    const ringed = (g, rgb, pitch, depth) => {
      const p = g.getAttribute('position'), col = new Float32Array(3 * p.count), lin = srgbToLinear(rgb);
      for (let i = 0; i < p.count; i++) {
        const x = p.getX(i), w = 1 - depth * Math.pow(0.5 + 0.5 * Math.cos((2 * Math.PI * x) / pitch), 6);
        for (let k = 0; k < 3; k++) col[3 * i + k] = lin[k] * w;
      }
      g.setAttribute('color', new THREE.BufferAttribute(col, 3));
      return g;
    };
    const mk = (g, m, name) => { const o = new THREE.Mesh(g, m); o.name = name; o.castShadow = true; o.receiveShadow = true; return o; };
    const LA = pb.La, LB = pb.Lb;
    const rost = new THREE.Group();
    const haus = new THREE.Group();
    if (v3) {
      // rostrum: tapers from 0.26 mm across at the head to 0.13 mm at the knee, which is a round pale ball (no hard
      // elbow); the haustellum (brown, slender) comes out of it toward the pads
      rost.add(mk(ringed(tube(-0.07, LA, 0.13, 0.066, 0.94, 2.2), [0.86, 0.75, 0.60], 0.052, 0.10), this.skinMats[0], 'skin-rostrum'));
      const knee = ringed(new THREE.SphereGeometry(0.071, 28, 18), [0.86, 0.75, 0.60], 1e9, 0);
      knee.translate(LA, 0, 0);
      rost.add(mk(knee, this.skinMats[0], 'skin-knee'));
      haus.add(mk(tube(-0.03, LB - 0.085, 0.060, 0.049, 0.96, 3), this.skinMats[1], 'skin-haustellum'));
    } else {
      rost.add(mk(tube(-0.07, LA + 0.05, 0.125, 0.082, 0.92), this.skinMats[0], 'skin-rostrum'));
      haus.add(mk(tube(-0.06, LB - 0.08, 0.082, 0.064, 0.95), this.skinMats[1], 'skin-haustellum'));
    }
    const lab = this.buildLabellum(LB, { ...opts, v3 }, mk);
    haus.add(lab.group);
    // axis frames: +x along the rostrum link (hinge -> haustellum joint) and along the haustellum (joint -> tip)
    const wrap = (segName, phi, skinGroup) => {
      const node = this.nodes[segName], mesh = this.segMesh[segName];
      const axis = new THREE.Group();
      axis.rotation.y = -phi;                                     // maps +x to the direction at angle phi (x-z plane)
      const inflate = new THREE.Group();
      inflate.add(skinGroup);
      axis.add(inflate);
      node.add(axis);
      // the folded mesh is squashed toward the same axis: rotate into the axis frame, scale y/z, rotate back
      node.remove(mesh);
      const sa = new THREE.Group(), sq = new THREE.Group(), sb = new THREE.Group();
      sa.rotation.y = -phi;
      sb.rotation.y = phi;
      sb.add(mesh); sq.add(sb); sa.add(sq); node.add(sa);
      return { inflate, squash: sq, skinGroup };
    };
    this.skin = { r: wrap('c_rostrum', pb.phiA0, rost), h: wrap('c_haustellum', pb.phiB0, haus), s: -1, lab };
    this.setTongueInflate(0);
    this.setLabellumOpen(0);
  }

  // The labellum (ours, in the haustellum's axis frame: x toward the tip, which is at x = LB). Two ellipsoid pads
  // (0.18 mm long, 0.23 mm across together, 0.15 mm thick), pale cream outside and a warmer tone on the inner (oral)
  // faces that show when they open; rolled by labRoll about x; each on a hinge near its base.
  buildLabellum(LB, opts, mk) {
    const roll = (Number.isFinite(opts.labRoll) ? opts.labRoll : 25) * DEG;
    const maxOpen = (Number.isFinite(opts.labOpen) ? opts.labOpen : 10) * DEG;
    // the pad on the proboscis' upper side faces the coin (the tip lands on the coin's lower rim, the coin above it);
    // with asym > 0 it splays by only (1 - asym) of the angle
    const asym = clamp(Number.isFinite(opts.labAsym) ? opts.labAsym : 0, 0, 1);
    const press = Math.max(0, Number.isFinite(opts.labPress) ? opts.labPress : 1);
    // v3: a little longer and flatter (two lobes, not a ball), pale pink with a deeper rose inner (oral) face
    const AX = opts.v3 ? 0.098 : 0.092, BU = opts.v3 ? 0.06 : 0.062, CW = opts.v3 ? 0.07 : 0.076;   // semi-axes: along, across (u), thickness (w)
    const CX = LB - AX, CU = 0.052;                    // pad centre: its far end is the tip; the pads overlap a little
    const PX = CX - 0.07, PU = 0.03;                   // hinge (about w) of each pad
    const outC = srgbToLinear(opts.v3 ? [0.97, 0.83, 0.80] : [0.94, 0.88, 0.72]);
    const inC = srgbToLinear(opts.v3 ? [0.84, 0.50, 0.50] : [0.79, 0.55, 0.40]);
    const group = new THREE.Group();
    group.name = 'skin-labellum';
    group.rotation.x = roll;                           // u (+y here) tilts toward the proboscis' up side by roll
    const pivots = [];
    let hairMat = null;
    if (opts.labHair) {
      hairMat = new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(0.21, 0.14, 0.085, THREE.SRGBColorSpace),
        roughness: 0.55, metalness: 0 });
      this.skinMats.push(hairMat);
    }
    for (const sgn of [1, -1]) {
      const g = new THREE.SphereGeometry(1, 40, 28);
      const pos = g.getAttribute('position');
      const col = new Float32Array(3 * pos.count);
      for (let i = 0; i < pos.count; i++) {
        // inner face = the side toward the other pad (and a little toward the tip)
        const w = 0.9 * smoothstep(0.1, -0.7, sgn * pos.getY(i) - 0.25 * Math.max(0, pos.getX(i)));
        // v3: a slightly deeper margin toward the pad's far end, so the two lobes read apart at the tip
        const m = opts.v3 ? 0.12 * smoothstep(0.55, 0.95, pos.getX(i)) : 0;
        for (let k = 0; k < 3; k++) col[3 * i + k] = (outC[k] + (inC[k] - outC[k]) * w) * (1 - m);
      }
      g.setAttribute('color', new THREE.BufferAttribute(col, 3));
      g.scale(AX, BU, CW);
      const pivot = new THREE.Group();
      pivot.position.set(PX, sgn * PU, 0);
      const pad = mk(g, this.skinMats[2], 'skin-labellum-pad');
      pad.position.set(CX - PX, sgn * (CU - PU), 0);
      pivot.add(pad);
      if (hairMat) pivot.add(this.labellumHairs(sgn, pad.position, AX, BU, CW, hairMat));
      group.add(pivot);
      pivots.push({ node: pivot, sgn, k: sgn * Math.sin(roll) > 1e-6 ? 1 - asym : 1 });
    }
    return { group, pivots, maxOpen, roll, press, LB, a: -1 };
  }

  // v4 (fix pass F4, 2026-11-02: the v3 proboscis "still reads as rigid parts: a cream bowling-pin rostrum, a ring knee,
  // a straight brown stick and two pink balls"). Same two NeuroMechFly joints driven exactly as before (MN9 -> extension
  // -> IK), same true lengths; only the skin changes:
  //   rostrum     a slim capsule (0.18 mm across at the head, 0.14 at the knee; no bulb), pale tan, darkening toward
  //               the knee
  //   haustellum  a slightly tapering tube (0.13 -> 0.10 mm) that leaves the knee bent about 22 deg toward the rostrum's
  //               line and straightens toward the tip (a soft curve, not a rod); its colour starts as the rostrum's ends
  //               (no ring at the knee) and pales into the labellum
  //   labellum    one flattened oval pad (0.19 mm long, 0.23 mm across, 0.14 mm thick): the two lobes merged as seen from
  //               the side, a faint cleft between them and faint pseudotracheal grooves; on each press it spreads flat
  //               (up to 38% shorter along the proboscis, 32% wider), as a real labellum opens flat onto food
  buildTongueSkinV4(opts = {}) {
    const pb = this.prob;
    this.tongueLook = 'v4';
    const mat = (rough, cc, extra = {}) => {
      const m = new THREE.MeshPhysicalMaterial({ color: new THREE.Color(1, 1, 1), vertexColors: true, roughness: rough, metalness: 0,
        clearcoat: cc, clearcoatRoughness: 0.32, sheen: 0.4, sheenRoughness: 0.5, sheenColor: new THREE.Color('#fff0d8'), ...extra });
      addRim(m, this.rimArgs[0], this.rimArgs[1], this.rimArgs[2]);
      return m;
    };
    this.skinMats = [mat(0.56, 0.2), mat(0.46, 0.42, { sheen: 0.25 }), mat(0.42, 0.5, { sheenColor: new THREE.Color('#ffe9de') })];
    const mk = (g, m, name) => { const o = new THREE.Mesh(g, m); o.name = name; o.castShadow = true; o.receiveShadow = true; return o; };
    const LA = pb.La, LB = pb.Lb;
    // colours (sRGB): pale tan rostrum -> a warm brown at the knee -> paler toward the labellum's cream
    const ROST = [[0.0, [0.81, 0.69, 0.53]], [0.55, [0.74, 0.59, 0.41]], [1.0, [0.64, 0.47, 0.28]]];
    const HAUS = [[0.0, [0.64, 0.47, 0.28]], [0.45, [0.67, 0.51, 0.31]], [1.0, [0.83, 0.71, 0.56]]];
    // the haustellum's start bends toward the rostrum's line: which side that is in its axis frame (from the joint
    // geometry: the knee always bends the same way)
    const side = this.kneeSide();
    const rost = new THREE.Group(), haus = new THREE.Group();
    rost.add(mk(sweptTube({ a0: -0.02, a1: LA + 0.03, r0: 0.092, r1: 0.069, zk: 0.93, grad: ROST }), this.skinMats[0], 'skin-rostrum'));
    haus.add(mk(sweptTube({ a0: -0.035, a1: LB - 0.05, r0: 0.066, r1: 0.051, zk: 0.95, grad: HAUS, bend: side * 22 * DEG }),
      this.skinMats[1], 'skin-haustellum'));
    const lab = this.buildLabellumV4(LB, opts, mk);
    haus.add(lab.group);
    const wrap = (segName, phi, skinGroup) => {
      const node = this.nodes[segName], mesh = this.segMesh[segName];
      const axis = new THREE.Group();
      axis.rotation.y = -phi;
      const inflate = new THREE.Group();
      inflate.add(skinGroup);
      axis.add(inflate);
      node.add(axis);
      node.remove(mesh);
      const sa = new THREE.Group(), sq = new THREE.Group(), sb = new THREE.Group();
      sa.rotation.y = -phi;
      sb.rotation.y = phi;
      sb.add(mesh); sq.add(sb); sa.add(sq); node.add(sa);
      return { inflate, squash: sq, skinGroup };
    };
    this.skin = { r: wrap('c_rostrum', pb.phiA0, rost), h: wrap('c_haustellum', pb.phiB0, haus), s: -1, lab };
    this.setTongueInflate(0);
    this.setLabellumOpen(0);
  }

  // +1 or -1: the side (z of the haustellum's axis frame) on which the rostrum lies, in an extended pose
  kneeSide() {
    const pb = this.prob;
    const tgt = this.restReach(0.96);
    const { tr, th } = this.solveProboscis(tgt);
    // head frame: hinge H, knee J (rostrum turned by tr), haustellum chord direction turned by tr + th
    const phiA = pb.phiA0 - tr, phiB = pb.phiB0 - tr - th;
    const dr = { x: Math.cos(phiA), z: Math.sin(phiA) };                // hinge -> knee
    const dh = { x: Math.cos(phiB), z: Math.sin(phiB) };                // knee -> tip
    // the axis frame maps +x to dh; its +z is dh turned +90 deg the way rotation.y = -phi maps +z: (-sin, cos) of phi
    // in the x-z plane under a rotation about y by -phiB: +z -> (-sin(phiB)... ) evaluated numerically below
    const zAxis = { x: -Math.sin(phiB), z: Math.cos(phiB) };
    // the rostrum's line seen from the knee points back along -dr; the haustellum should start turned toward +dr's
    // continuation, i.e. toward dr
    const s = dr.x * zAxis.x + dr.z * zAxis.z;
    void dh;
    return s >= 0 ? 1 : -1;
  }

  buildLabellumV4(LB, opts, mk) {
    const roll = (Number.isFinite(opts.labRoll) ? opts.labRoll : 25) * DEG;
    const press = Math.max(0, Number.isFinite(opts.labPress) ? opts.labPress : 1);
    const AX = 0.095, BU = 0.115, CW = 0.071;          // semi-axes: along the proboscis, across (both lobes), thickness
    const outC = srgbToLinear([0.92, 0.84, 0.71]), oral = srgbToLinear([0.87, 0.68, 0.60]), base = srgbToLinear([0.83, 0.71, 0.56]);
    const g = new THREE.SphereGeometry(1, 56, 40);
    const pos = g.getAttribute('position');
    const col = new Float32Array(3 * pos.count);
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      // the cleft between the two lobes (y = 0) on the distal, oral half: a slight dip, so the pad reads as two merged lobes
      const cleft = Math.exp(-(y * y) / (0.11 * 0.11)) * smoothstep(-0.1, 0.75, x);
      const k = 1 - 0.07 * cleft;
      pos.setXYZ(i, x * (1 - 0.02 * cleft), y * k, z * k);
      // colour: cream outside, a pale rose flush toward the oral (distal) surface, the proximal end as the haustellum's
      const wOral = smoothstep(0.05, 0.85, x);
      const wBase = smoothstep(-0.55, -0.95, x);
      // faint pseudotracheal grooves: thin darker meridians on the distal two thirds
      const psi = Math.atan2(z, y);
      const fr = (psi / (2 * Math.PI)) * 14;
      const d = Math.abs(fr - Math.round(fr));
      const groove = Math.exp(-(d * d) / (0.11 * 0.11)) * smoothstep(-0.3, 0.4, x) * (1 - smoothstep(0.9, 0.99, x));
      const shade = 1 - 0.13 * groove - 0.16 * cleft;
      for (let c = 0; c < 3; c++) {
        let v = outC[c] + (oral[c] - outC[c]) * wOral;
        v += (base[c] - v) * wBase;
        col[3 * i + c] = v * shade;
      }
    }
    g.computeVertexNormals();
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    g.scale(AX, BU, CW);
    g.translate(LB - AX, 0, 0);                        // its far end is the tip (the IK target)
    const group = new THREE.Group();
    group.name = 'skin-labellum';
    const pad = mk(g, this.skinMats[2], 'skin-labellum-pad');
    pad.rotation.x = roll;
    group.add(pad);
    return { group, pivots: [], maxOpen: 0, roll, press, LB, a: -1, v4: true };
  }

  // v5 (run-2 pass T2, 2026-11-02: the v4 proboscis "still reads as a mannequin arm holding a white egg"). Same two
  // NeuroMechFly joints driven exactly as before (MN9 -> extension -> IK), same true lengths (rostrum 0.372 mm,
  // haustellum 0.367 mm); only the skin changes:
  //   rostrum     v4's slim capsule in the head capsule's tan, matte, with a soft sheen and faint transverse folds (a
  //               membrane pushed out by pressure, not a polished rod)
  //   haustellum  v4's gently bent tube, tan-brown into amber toward the labellum
  //   labellum    a broad two-lobed pad, matte tan / amber with a faint pink-brown cast: two rounded lobes side by side
  //               across the tip (rolled to face the side camera, ours, so both show), 0.28 mm across together, about
  //               2.8x the haustellum's end; a dark cleft between them and dark pseudotracheal grooves fanning over each
  //               lobe from the tip; on each press the lobes splay apart about hinges at their base and flatten, so the
  //               pad grows at least 50% wider across (setLabellumOpen)
  buildTongueSkinV5(opts = {}) {
    const pb = this.prob;
    this.tongueLook = 'v5';
    const mat = (rough, cc, extra = {}) => {
      const m = new THREE.MeshPhysicalMaterial({ color: new THREE.Color(1, 1, 1), vertexColors: true, roughness: rough, metalness: 0,
        clearcoat: cc, clearcoatRoughness: 0.5, sheen: 0.5, sheenRoughness: 0.65, sheenColor: new THREE.Color('#f2c6a2'), ...extra });
      addRim(m, this.rimArgs[0], this.rimArgs[1] * 0.75, this.rimArgs[2]);
      return m;
    };
    // rostrum (membrane), haustellum, labellum (matte pads)
    this.skinMats = [mat(0.68, 0.04, { sheen: 0.6 }), mat(0.58, 0.12, { sheen: 0.3 }),
      mat(0.8, 0.0, { sheen: 0.28, sheenColor: new THREE.Color('#e9b49c') })];
    const mk = (g, m, name) => { const o = new THREE.Mesh(g, m); o.name = name; o.castShadow = true; o.receiveShadow = true; return o; };
    const LA = pb.La, LB = pb.Lb;
    // the head capsule's tan (manifest body colour 0.59/0.39/0.12, a touch lighter for the membrane) -> the knee
    const ROST = [[0.0, [0.66, 0.46, 0.20]], [0.6, [0.63, 0.43, 0.18]], [1.0, [0.60, 0.41, 0.17]]];
    const HAUS = [[0.0, [0.60, 0.41, 0.17]], [0.5, [0.64, 0.45, 0.22]], [1.0, [0.74, 0.54, 0.34]]];
    const side = this.kneeSide();
    const rost = new THREE.Group(), haus = new THREE.Group();
    const rg = sweptTube({ a0: -0.02, a1: LA + 0.03, r0: 0.092, r1: 0.069, zk: 0.93, grad: ROST });
    // faint transverse folds of the membrane (darker rings every ~0.055 mm) and a lighter underside
    {
      const p = rg.getAttribute('position'), c = rg.getAttribute('color');
      for (let i = 0; i < p.count; i++) {
        const x = p.getX(i), z = p.getZ(i);
        const fold = Math.pow(0.5 + 0.5 * Math.cos((2 * Math.PI * x) / 0.055), 8);
        const k = (1 - 0.1 * fold) * (1 + 0.06 * smoothstep(0.02, -0.08, z));
        c.setXYZ(i, c.getX(i) * k, c.getY(i) * k, c.getZ(i) * k);
      }
    }
    rost.add(mk(rg, this.skinMats[0], 'skin-rostrum'));
    haus.add(mk(sweptTube({ a0: -0.035, a1: LB - 0.06, r0: 0.066, r1: 0.051, zk: 0.95, grad: HAUS, bend: side * 22 * DEG }),
      this.skinMats[1], 'skin-haustellum'));
    const lab = this.buildLabellumV5(LB, opts, mk);
    haus.add(lab.group);
    const wrap = (segName, phi, skinGroup) => {
      const node = this.nodes[segName], mesh = this.segMesh[segName];
      const axis = new THREE.Group();
      axis.rotation.y = -phi;
      const inflate = new THREE.Group();
      inflate.add(skinGroup);
      axis.add(inflate);
      node.add(axis);
      node.remove(mesh);
      const sa = new THREE.Group(), sq = new THREE.Group(), sb = new THREE.Group();
      sa.rotation.y = -phi;
      sb.rotation.y = phi;
      sb.add(mesh); sq.add(sb); sa.add(sq); node.add(sa);
      return { inflate, squash: sq, skinGroup };
    };
    this.skin = { r: wrap('c_rostrum', pb.phiA0, rost), h: wrap('c_haustellum', pb.phiB0, haus), s: -1, lab };
    this.setTongueInflate(0);
    this.setLabellumOpen(0);
  }

  // the v5 labellum, in the haustellum's axis frame (x toward the tip at LB; z across the proboscis in the side view;
  // y toward the far side). Two lobes (k = +1 above the axis, -1 below), each a rounded pad: 0.15 mm long, 0.15 mm
  // across, 0.2 mm deep, its distal face at the tip; vertex colours: tan / amber with a faint pink-brown cast on the oral
  // (distal) surface, a dark cleft on each lobe's inner side, and dark pseudotracheal grooves fanning from the tip
  buildLabellumV5(LB, opts, mk) {
    const press = Math.max(0, Number.isFinite(opts.labPress) ? opts.labPress : 1);
    const AX = 0.075, AZ = 0.088, AY = 0.1;           // lobe semi-axes: along, across (visible), depth
    const ZC = 0.05;                                  // lobe centres at z = +-ZC: 0.276 mm across together, merged
    const base = srgbToLinear([0.80, 0.60, 0.40]), oral = srgbToLinear([0.79, 0.55, 0.45]), dark = srgbToLinear([0.33, 0.20, 0.13]);
    const hinge = { x: LB - 0.13 };
    const group = new THREE.Group();
    group.name = 'skin-labellum';
    const pivots = [];
    for (const k of [1, -1]) {
      const g = new THREE.SphereGeometry(1, 64, 44);
      const pos = g.getAttribute('position');
      const col = new Float32Array(3 * pos.count);
      for (let i = 0; i < pos.count; i++) {
        // unit-sphere coordinates before the turn below: x along the proboscis, y across (becomes z), z depth (becomes
        // -y: z > 0 faces the side camera)
        const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
        // flatten the distal face a little (a pad, not an egg)
        const xf = x > 0 ? x * (1 - 0.28 * x * x) : x;
        pos.setXYZ(i, xf, y, z);
        const wOral = smoothstep(0.0, 0.8, x);
        // the cleft: the lobe's inner side (toward the other lobe, where the two merge), most on the distal half
        const inner = smoothstep(-0.2, -0.62, k * y) * smoothstep(-0.5, 0.3, x);
        // pseudotracheal grooves: dark meridians about the lobe's own x axis (they fan out from the tip in the side
        // view), on the distal two thirds, wide and dark enough to read at 1080p
        const psi = Math.atan2(k * y, z);
        const fr = (psi / (2 * Math.PI)) * 12;
        const d = Math.abs(fr - Math.round(fr));
        const groove = Math.exp(-(d * d) / (0.17 * 0.17)) * smoothstep(-0.3, 0.3, x) * (1 - smoothstep(0.9, 0.99, x));
        for (let c = 0; c < 3; c++) {
          let v = base[c] + (oral[c] - base[c]) * wOral;
          v += (dark[c] - v) * Math.max(0.72 * groove, 0.85 * inner);
          col[3 * i + c] = v;
        }
      }
      g.computeVertexNormals();
      g.setAttribute('color', new THREE.BufferAttribute(col, 3));
      g.scale(AX, AZ, AY);                              // sphere y -> across (z after the turn below), z -> depth
      g.rotateX(Math.PI / 2);                           // (x, y, z) -> (x, -z, y): across now along z, depth along -y
      // each lobe on a pivot at its own centre: its flattened distal face at the tip; on a press it slides outward,
      // flattens along the proboscis and spreads across, staying merged with the other lobe (a pad spreading flat)
      const pivot = new THREE.Group();
      pivot.position.set(LB - AX * 0.72, -0.012, k * ZC);
      const pad = mk(g, this.skinMats[2], 'skin-labellum-lobe');
      pivot.add(pad);
      group.add(pivot);
      pivots.push({ node: pivot, k });
    }
    void hinge;
    return { group, pivots, maxOpen: 6 * DEG, press, LB, a: -1, v5: true, AX, ZC };
  }

  // Taste bristles on one pad: thin dark tapered hairs (45-60 um, as on a real labellum) along the outer rim of its
  // distal half, pointing outward and forward. One instanced mesh per pad (on its hinge, so they open with it).
  labellumHairs(sgn, c, AX, BU, CW, mat) {
    const N = 9;
    const geo = new THREE.CylinderGeometry(0.0011, 0.0036, 1, 6, 1);
    geo.translate(0, 0.5, 0);                         // base at the origin, along +y
    const im = new THREE.InstancedMesh(geo, mat, N);
    im.name = 'skin-labellum-hairs';
    im.castShadow = false;
    im.receiveShadow = true;
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
    const p = new THREE.Vector3(), nrm = new THREE.Vector3(), dir = new THREE.Vector3(), sc = new THREE.Vector3();
    for (let i = 0; i < N; i++) {
      const psi = (-72 + (144 * i) / (N - 1) + 9 * (hash3(i, sgn, 3) - 0.5)) * DEG;   // around the outer rim
      const ux = 0.38 + 0.3 * hash3(i, sgn, 7);
      const u = new THREE.Vector3(ux, sgn * Math.cos(psi), Math.sin(psi)).normalize();
      p.set(AX * u.x, BU * u.y, CW * u.z).add(c);
      nrm.set(u.x / AX, u.y / BU, u.z / CW).normalize();
      dir.copy(nrm).addScaledVector(new THREE.Vector3(1, 0, 0), 0.8).normalize();
      q.setFromUnitVectors(up, dir);
      const len = 0.045 + 0.015 * hash3(i, sgn, 11);
      p.addScaledVector(nrm, -0.004);                  // rooted just inside the surface
      im.setMatrixAt(i, m.compose(p, q, sc.set(1, len, 1)));
    }
    im.instanceMatrix.needsUpdate = true;
    return im;
  }

  // a = 0..1 (how hard the labellum presses on the coin): the pads splay apart about their hinges by a x labOpen (the
  // coin-side pad by (1 - labAsym) of that) and flatten and spread about the tip (labPress 1: up to 30% shorter along
  // the proboscis, 25% wider across; it was 16% / 14% and did not read, CHECK_tongue T1), so the tip stays put
  setLabellumOpen(a) {
    const lab = this.skin && this.skin.lab;
    if (!lab) return;
    const v = clamp(a, 0, 1);
    if (v === lab.a) return;
    lab.a = v;
    if (lab.v5) {
      // v5: the two lobes spread apart in the side view's plane (each slides out 0.042 mm, tilts 6 deg) and each
      // flattens along the proboscis (to 70%, its distal face kept at the tip) and spreads across (to 150%) as it
      // presses (labpress scales it), staying merged: the pad is about 60% wider across at a full press
      const w = v * lab.press;
      for (const p of lab.pivots) {
        const sx = Math.max(0.3, 1 - 0.3 * w);
        p.node.position.set(lab.LB - lab.AX * 0.72 * sx, -0.012, p.k * (lab.ZC + 0.042 * w));
        p.node.rotation.y = -p.k * lab.maxOpen * w;
        p.node.scale.set(sx, 1 + 0.08 * w, 1 + 0.5 * w);
      }
      return;
    }
    for (const p of lab.pivots) p.node.rotation.z = p.sgn * lab.maxOpen * p.k * v;
    // v4: the single pad spreads flat on the coin (shorter along the proboscis, wider across), about the tip
    const sx = Math.max(0.2, 1 - (lab.v4 ? 0.38 : 0.30) * lab.press * v), sp = 1 + (lab.v4 ? 0.32 : 0.25) * lab.press * v;
    lab.group.scale.set(sx, sp, sp);
    lab.group.position.x = lab.LB * (1 - sx);
  }

  // the lap stroke (ours): from the contact tgt {x, z, nx, nz, on} (head frame) lift by l (0..1) x amp along the rim's
  // outward normal; if that would open the knee past kneeMax (deg), the knee stays there and the rest of the stroke
  // comes from the rostrum pitch (a turn about the hinge, away from the coin)
  lapTarget(tgt, l, amp, kneeMax = 40) {
    const pb = this.prob;
    let x = tgt.x + tgt.nx * l * amp, z = tgt.z + tgt.nz * l * amp;
    const dMin = Math.sqrt(pb.La * pb.La + pb.Lb * pb.Lb + 2 * pb.La * pb.Lb * Math.cos(kneeMax * DEG));
    const dx = x - pb.H.x, dz = z - pb.H.z, d = Math.hypot(dx, dz);
    if (d < dMin && d > 1e-6) {
      const phi = Math.atan2(dz, dx);
      const sgn = -Math.sin(phi) * tgt.nx + Math.cos(phi) * tgt.nz > 0 ? 1 : -1;   // turning this way leaves the coin
      const turn = sgn * (dMin - d) / dMin;
      x = pb.H.x + dMin * Math.cos(phi + turn);
      z = pb.H.z + dMin * Math.sin(phi + turn);
    }
    return { x, z, nx: tgt.nx, nz: tgt.nz, on: tgt.on };
  }

  // knee angle (deg) of the proboscis whose tip is at q {x, z} (head frame): 0 = straight
  kneeAt(q) {
    const pb = this.prob, d = Math.hypot(q.x - pb.H.x, q.z - pb.H.z);
    const c = (pb.La * pb.La + pb.Lb * pb.Lb - d * d) / (2 * pb.La * pb.Lb);
    return 180 - Math.acos(clamp(c, -1, 1)) / DEG;
  }

  // hit flash (ours): k = 0..1 tints the whole fly red through the materials' emissive term (the body is not moved)
  setFlash(k) {
    const v = clamp(k, 0, 1);
    if (v === this.flashK) return;
    this.flashK = v;
    for (const m of [this.mats.chitin, this.mats.eye, ...(this.skinMats || [])]) {
      if (!m.emissive) continue;
      m.emissive.setRGB(1.0, 0.09, 0.03);
      m.emissiveIntensity = 1.15 * v;
    }
  }

  // e = extension 0..1: the skin is fully inflated by e = 0.35; the folded meshes shrink to 22% across meanwhile
  setTongueInflate(e) {
    if (!this.skin) return;
    const s = smoothstep(0.0, 0.35, e);
    if (s === this.skin.s) return;
    this.skin.s = s;
    const k = 1 - 0.78 * s;
    for (const p of [this.skin.r, this.skin.h]) {
      p.inflate.scale.set(1, Math.max(1e-3, s), Math.max(1e-3, s));
      p.skinGroup.visible = s > 0.002;
      p.squash.scale.set(1, k, k);
      p.squash.visible = s < 0.995;     // fully inflated: the squashed folded mesh is hidden (its tip poked out as a spike)
    }
  }

  // Where the labellum should touch a coin: coin centre C {x, z} and radius R in the head frame; reach = fraction of
  // the full length. The contact is the lower of the two points of the coin's rim at that distance from the hinge, so
  // the proboscis reaches down and forward, nearly straight. Returns {x, z, nx, nz (outward rim normal), on}.
  coinContact(C, R, reach) {
    const pb = this.prob;
    if (!pb) return null;
    const L = pb.L * reach;
    const dx = C.x - pb.H.x, dz = C.z - pb.H.z, dc = Math.hypot(dx, dz), phiC = Math.atan2(dz, dx);
    if (dc <= R + 1e-3) return null;                              // degenerate: the hinge would be inside the coin
    if (dc - R >= L) {                                            // out of reach: point at it, full length
      return { x: pb.H.x + L * Math.cos(phiC), z: pb.H.z + L * Math.sin(phiC), nx: -Math.cos(phiC), nz: -Math.sin(phiC), on: false };
    }
    const d = Math.min(L, dc + R - 0.01);
    const beta = Math.acos(clamp((d * d + dc * dc - R * R) / (2 * d * dc), -1, 1));
    const phi = phiC - beta;
    const x = pb.H.x + d * Math.cos(phi), z = pb.H.z + d * Math.sin(phi);
    return { x, z, nx: (x - C.x) / R, nz: (z - C.z) / R, on: true };
  }

  // default target (no coin): down and forward, as in a proboscis extension reflex
  restReach(reach) {
    const pb = this.prob, L = pb.L * reach, a = -55 * DEG;
    return { x: pb.H.x + L * Math.cos(a), z: pb.H.z + L * Math.sin(a) };
  }

  // two-link IK: joint angles that put the labellum tip on q {x, z} (head frame), elbow below the hinge-tip line
  solveProboscis(q) {
    const pb = this.prob;
    const dx = q.x - pb.H.x, dz = q.z - pb.H.z;
    const phiP = Math.atan2(dz, dx);
    const d = clamp(Math.hypot(dx, dz), Math.abs(pb.La - pb.Lb) + 1e-4, pb.L - 1e-4);
    const alpha = Math.acos(clamp((pb.La * pb.La + d * d - pb.Lb * pb.Lb) / (2 * pb.La * d), -1, 1));
    const phiA = phiP - alpha;
    const Jx = pb.H.x + pb.La * Math.cos(phiA), Jz = pb.H.z + pb.La * Math.sin(phiA);
    const phiB = Math.atan2(pb.H.z + d * Math.sin(phiP) - Jz, pb.H.x + d * Math.cos(phiP) - Jx);
    const tr = wrapPi(pb.phiA0 - phiA);                          // pitch turns a direction by -angle in the x-z plane
    return { tr, th: wrapPi(pb.phiB0 - phiB - tr) };
  }

  // joint angles for extension e (0 = folded at rest, 1 = tip on target {x, z[, nx, nz]}, head frame). The tip follows
  // a curve from its folded position: down and out first, then onto the target along the rim's outward normal (when
  // given), so it never passes through the coin; IK at every point.
  proboscisPose(target, e) {
    const pb = this.prob;
    if (!pb) return proboscisAngles(e);
    const ee = clamp(e, 0, 1);
    if (ee <= 0) return { 'c_head-c_rostrum-pitch': 0, 'c_rostrum-c_haustellum-pitch': 0 };
    const x0 = pb.H.x + Math.cos(pb.phiA0) * pb.La + pb.tip.x, z0 = pb.H.z + Math.sin(pb.phiA0) * pb.La + pb.tip.z;
    const cx = target.nx !== undefined ? target.x + 0.3 * target.nx : 0.5 * (x0 + target.x);
    const cz = target.nz !== undefined ? target.z + 0.3 * target.nz : 0.5 * (z0 + target.z) - 0.12;
    const s = ee, a = (1 - s) * (1 - s), b = 2 * (1 - s) * s, c = s * s;
    const { tr, th } = this.solveProboscis({ x: a * x0 + b * cx + c * target.x, z: a * z0 + b * cz + c * target.z });
    const k = smoothstep(0, 0.1, ee);                             // exactly the rest pose at e = 0
    return { 'c_head-c_rostrum-pitch': tr * k, 'c_rostrum-c_haustellum-pitch': th * k };
  }

  // world position of the labellum tip (call after setPose and a world-matrix update)
  tipWorld(out = new THREE.Vector3()) {
    if (!this.prob) return this.headWorld(out);
    return this.nodes['c_haustellum'].localToWorld(out.copy(this.prob.tip));
  }

  // world -> head frame (x forward, y left, z up); the head has no joint, so this only needs the group's pose
  toHead(world, out = new THREE.Vector3()) {
    const h = this.nodes['c_head'];
    h.updateWorldMatrix(true, false);
    return h.worldToLocal(out.copy(world));
  }

  headCentreWorld(out = new THREE.Vector3()) {
    const h = this.nodes['c_head'];
    h.updateWorldMatrix(true, false);
    return h.localToWorld(out.copy(this.headInfo ? this.headInfo.centre : new THREE.Vector3(0.24, 0, 0.06)));
  }

  setAxisOrder(order) {
    this.axisOrder = order;
    this.dofs = {};
    for (const seg of this.manifest.segments) {
      if (!seg.parent) continue;
      const right = seg.name.startsWith('r');
      this.dofs[seg.name] = order.map((ax) => ({
        key: `${seg.parent}-${seg.name}-${ax}`,
        axis: AXES[ax].clone().multiplyScalar(right && ax !== 'pitch' ? -1 : 1),
      }));
    }
  }

  // angles: object dof-key -> radians. Missing keys fall back to the neutral pose (legs) or 0.
  setPose(angles) {
    const qa = new THREE.Quaternion();
    for (const seg of this.manifest.segments) {
      if (!seg.parent) continue;
      const node = this.nodes[seg.name];
      node.quaternion.copy(this.baseQuat[seg.name]);
      for (const d of this.dofs[seg.name]) {
        let a = angles[d.key];
        if (a === undefined) a = this.neutral[d.key] || 0;
        if (a !== 0) node.quaternion.multiply(qa.setFromAxisAngle(d.axis, a));
      }
    }
  }

  // world-space head tip (for callouts and the camera)
  headWorld(out = new THREE.Vector3()) {
    const h = this.nodes['c_head'];
    h.updateWorldMatrix(true, false);
    return out.set(0.35, 0, 0.1).applyMatrix4(h.matrixWorld);
  }

  // box of the body (legs included, wings excluded) in the fly's own frame, mm
  bodyBox() {
    return meshBox(this.group, (o) => o.material !== this.mats.wing);
  }

  // v2 look: body meshes also on layer 1 (mask pass, overlay depth), wings only on layer 2 (drawn after the blur)
  setFocusLayers() {
    this.group.traverse((o) => {
      if (!o.isMesh) return;
      if (o.material === this.mats.wing) o.layers.set(2); else o.layers.enable(1);
    });
  }

  // materials that write colour in the main pass (switched to depth-only for the v2 overlay pass)
  bodyMaterials() {
    return this.skinMats ? [this.mats.chitin, this.mats.eye, ...this.skinMats] : [this.mats.chitin, this.mats.eye];
  }
}

// union of the geometry boxes of the meshes under root that pass keep(), in root's own frame
function meshBox(root, keep) {
  root.updateMatrixWorld(true);
  const inv = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const box = new THREE.Box3(), b = new THREE.Box3(), m = new THREE.Matrix4();
  root.traverse((o) => {
    if (!o.isMesh || !keep(o)) return;
    if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
    b.copy(o.geometry.boundingBox).applyMatrix4(m.multiplyMatrices(inv, o.matrixWorld));
    box.union(b);
  });
  return box;
}

// Frankenfly: the fly's files download while the level builds (prefetchNeuroMechFly at the start of main.js); each
// prefetched request is taken once by the loader, so a buffer the rig may change is never handed out twice.
const DECODER = '../../vendor/meshoptimizer-0.22.0/meshopt_decoder.module.js';
const PACKED = 'fly_meshes_v2_mopt';
const early = new Map();
const getJSON = (url) => fetchJSON(url);
const getBuf = (url) => fetch(url).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.arrayBuffer(); });
function take(url, get) {
  const p = early.get(url);
  early.delete(url);
  return p || get(url);
}
function start(url, get) {
  const p = get(url);
  p.catch(() => { /* the loader reports it when it takes this request */ });
  early.set(url, p);
  return p;
}
export function prefetchNeuroMechFly(manifestUrl, opts = {}) {
  const base = manifestUrl.slice(0, manifestUrl.lastIndexOf('/') + 1);
  start(manifestUrl, getJSON).then((man) => start(base + man.bin.file, getBuf)).catch(() => {});
  if (opts.meshes === 'v2' && typeof WebAssembly === 'object') {
    start(base + 'fly_manifest_v2.json', getJSON);
    start(base + PACKED + '.json', getJSON);
    start(base + PACKED + '.bin', getBuf);
    import(DECODER).catch(() => {});
  }
}

// The packed remeshed body: meshoptimizer codecs (16-bit positions in each mesh's box, 16-bit octahedral normals, the
// index codec), decoded into the layout of fly_meshes_v2.bin: float32 xyz, float32 normals, uint16 indices.
async function unpackFlyMeshes(base, man2) {
  const pk = await take(base + PACKED + '.json', getJSON);
  if (pk.source.bytes !== man2.bin.bytes || pk.source.md5 !== man2.bin.md5) throw new Error('made from another body');
  const { MeshoptDecoder } = await import(DECODER);
  if (!MeshoptDecoder.supported) throw new Error('no WebAssembly');
  await MeshoptDecoder.ready;
  const src = new Uint8Array(await take(base + pk.file, getBuf));
  if (src.byteLength !== pk.bytes) throw new Error('size mismatch');
  const out = new ArrayBuffer(man2.bin.bytes);
  const part = ([o, l]) => src.subarray(o, o + l);
  for (const [name, m] of Object.entries(man2.meshes)) {
    const p = pk.meshes[name], n = m.n_vert;
    const q = new Uint8Array(n * 8);
    MeshoptDecoder.decodeVertexBuffer(q, n, 8, part(p.pos));
    const q16 = new Uint16Array(q.buffer), P = new Float32Array(out, m.pos_offset, n * 3);
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) P[i * 3 + k] = p.lo[k] + q16[i * 4 + k] * p.sc[k];
    const o = new Uint8Array(n * 8);
    MeshoptDecoder.decodeVertexBuffer(o, n, 8, part(p.nrm), 'OCTAHEDRAL');
    const o16 = new Int16Array(o.buffer), N = new Float32Array(out, m.nrm_offset, n * 3);
    for (let i = 0; i < n; i++) {
      const x = o16[i * 4], y = o16[i * 4 + 1], z = o16[i * 4 + 2], l = Math.hypot(x, y, z) || 1;
      N[i * 3] = x / l; N[i * 3 + 1] = y / l; N[i * 3 + 2] = z / l;
    }
    MeshoptDecoder.decodeIndexBuffer(new Uint8Array(out, m.idx_offset, m.n_index * 2), m.n_index, 2, part(p.idx));
  }
  return out;
}

export async function loadNeuroMechFly(manifestUrl, opts = {}) {
  const man = await take(manifestUrl, getJSON);
  const base = manifestUrl.slice(0, manifestUrl.lastIndexOf('/') + 1);
  const buf = await take(base + man.bin.file, getBuf).catch((e) => { throw new Error(`fly meshes: ${e.message}`); });
  if (buf.byteLength !== man.bin.bytes) throw new Error('fly meshes: size mismatch');
  // fix round 1: opts.meshes 'v2' also loads the remeshed body (fly_manifest_v2.json + its bin) for drawing
  if (opts.meshes === 'v2') {
    const man2 = await take(base + 'fly_manifest_v2.json', getJSON);
    // Frankenfly: the packed body (tools/pack_fly_mesh.mjs, about 4 MB on the wire instead of 11.8), decoded into the
    // original layout; the raw file is the fallback
    let buf2 = await unpackFlyMeshes(base, man2).catch((e) => { console.warn('packed fly meshes:', e.message); return null; });
    if (!buf2) {
      const r2 = await fetch(base + man2.bin.file);
      if (!r2.ok) throw new Error(`fly meshes v2: HTTP ${r2.status}`);
      buf2 = await r2.arrayBuffer();
    }
    if (buf2.byteLength !== man2.bin.bytes) throw new Error('fly meshes v2: size mismatch');
    return new FlyRig(man, buf, { ...opts, drawManifest: man2, drawBuffer: buf2 });
  }
  return new FlyRig(man, buf, opts);
}

// Backup body: the CC0 low-poly fly (Kohyzazi, Poly Pizza), static, scaled to 2.8 mm. Same interface, no joints.
export async function loadBackupFly(url) {
  const gltf = await new GLTFLoader().loadAsync(url);
  const obj = gltf.scene;
  const box = new THREE.Box3().setFromObject(obj);
  const size = box.getSize(new THREE.Vector3());
  const s = 2.8 / Math.max(size.x, 1e-6);
  const holder = new THREE.Group();
  obj.scale.setScalar(s);
  const c = box.getCenter(new THREE.Vector3()).multiplyScalar(s);
  obj.position.set(-c.x, -c.y, -c.z);
  obj.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  // glTF is y-up; the fly frame is z-up: rotate +90 deg about x
  holder.rotation.x = Math.PI / 2;
  holder.add(obj);
  const group = new THREE.Group();
  group.add(holder);
  return {
    group, root: holder, backup: true,
    setAxisOrder() {}, setPose() {},
    headWorld(out = new THREE.Vector3()) { holder.updateWorldMatrix(true, false); return out.set(1.3, 0, 0).applyMatrix4(group.matrixWorld); },
    bodyBox() { return meshBox(group, () => true); },
    setFocusLayers() { group.traverse((o) => { if (o.isMesh) o.layers.enable(1); }); },
    bodyMaterials() { const s = new Set(); group.traverse((o) => { if (o.isMesh) s.add(o.material); }); return [...s]; },
  };
}

// Tongue (proboscis) extension drawn by the replay from MN9 spikes - ours, not recorded by the sim.
export function proboscisAngles(ext) {
  const e = clamp(ext, 0, 1);
  return { 'c_head-c_rostrum-pitch': -38 * DEG * e, 'c_rostrum-c_haustellum-pitch': -46 * DEG * e };
}
