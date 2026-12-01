// GR pass 2 (2026-11-04): the level tour (GR-4: "We've got coins, mushroom enemies and a flagpole"). A take spec with a
// "tour" block shows the level as built, for display: every coin at the spot the run put it, spinning on the take's own
// clock; the recorded enemies hidden and display enemies walked along scripted paths (ours, never a recorded event);
// and set dressing for perspective views (the level was made for the side camera): a wide outer lawn so no slab edge
// shows from the sky, a soft patchy colour variation on the grass, and scattered tufts, bushes and rocks away from the
// subjects. Everything is a pure function of the take's video time u (deterministic: seeded scatter, no clock).
//
// spec.tour = {
//   coins: 'all' | [ids],  coinSpin: video s per turn (1.6), coinBob: video s per bob (1.8, 0 = none),
//   enemies: [{id: 'e1', path: [[u, x_mm, y_mm], ...] (sim axes: y = the fly's left; the camera side is -y),
//              yaw: deg (sim, 0 = facing +x) or omitted = the direction of travel, ease: 'linear' | 'inOutSine'}],
//   outer: {size: mm, colour: '#..' | 'auto'},  groundNoise: amplitude (0.08), noiseScale: mm (26),
//   scatter: {seed, area: [x0, x1, y0, y1] (sim mm), tufts, clumps, bushes, rocks, exclude: [[x0, x1, y0, y1], ...]},
//   hideFace: true (the soil face rows of the strip: only the side camera needs them) }
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { s2t, rng, range, clamp, simYawToModelRotY } from './util.js';
import { updateEnemy } from './level.js';
import { ease } from './grspec.js';

const QP = '../assets/quaternius_platformer-game-kit/glTF/';
const EXTRA = { rock1: QP + 'Nature/Rock_1.gltf', rock2: QP + 'Nature/Rock_2.gltf', plant: QP + 'Level_and_Mechanics/Plant_Small.gltf' };
const QUAT_UNIT = 1.5;

// world-space value noise on a material (multiplies the albedo): a lawn with soft lighter and darker patches
function patchNoise(mat, amp, scale) {
  if (!mat || mat.userData.tourNoise) return;
  mat.userData.tourNoise = true;
  mat.onBeforeCompile = (sh) => {
    sh.uniforms.uTourAmp = { value: amp };
    sh.uniforms.uTourScale = { value: scale };
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vTourW;')
      .replace('#include <worldpos_vertex>', `#include <worldpos_vertex>
      {
        vec4 tw = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
        tw = instanceMatrix * tw;
        #endif
        vTourW = (modelMatrix * tw).xyz;
      }`);
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>
      varying vec3 vTourW;
      uniform float uTourAmp;
      uniform float uTourScale;
      // gradient (Perlin-style) noise with a quintic fade: no grid creases (value noise with a cubic fade showed the
      // 38 mm grid as faint straight-edged patches on the T4 renders)
      vec2 tGrad(vec2 i) {
        float h = fract(sin(dot(mod(i, 289.0), vec2(127.1, 311.7))) * 43758.5453);
        float a = 6.2831853 * h;
        return vec2(cos(a), sin(a));
      }
      float tNoise(vec2 p) {
        vec2 i = floor(p), f = fract(p);
        vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
        float a = dot(tGrad(i), f), b = dot(tGrad(i + vec2(1.0, 0.0)), f - vec2(1.0, 0.0));
        float c = dot(tGrad(i + vec2(0.0, 1.0)), f - vec2(0.0, 1.0)), d = dot(tGrad(i + vec2(1.0, 1.0)), f - vec2(1.0, 1.0));
        return 0.5 + 0.7 * mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
      }`)
      .replace('#include <color_fragment>', `#include <color_fragment>
      {
        vec2 q = vTourW.xz / uTourScale;
        mat2 rot = mat2(0.8, -0.6, 0.6, 0.8);
        float n = 0.55 * tNoise(q) + 0.30 * tNoise(rot * q * 2.13 + 7.1) + 0.15 * tNoise(rot * rot * q * 4.7 + 3.3);
        diffuseColor.rgb *= 1.0 + uTourAmp * (2.0 * n - 1.0);
      }`);
  };
  mat.needsUpdate = true;
}

function grassMaterials(root) {
  const out = [];
  root.traverse((o) => {
    if (!o.isMesh) return;
    for (const m of Array.isArray(o.material) ? o.material : [o.material]) if (m && /green/i.test(m.name || '') && !out.includes(m)) out.push(m);
  });
  return out;
}

function instancedTinted(model, items) {
  // items: [{m: Matrix4, c: Color}]
  const g = new THREE.Group();
  if (!items.length) return g;
  model.updateMatrixWorld(true);
  const tmp = new THREE.Matrix4();
  model.traverse((o) => {
    if (!o.isMesh) return;
    const im = new THREE.InstancedMesh(o.geometry, o.material, items.length);
    items.forEach((it, i) => { im.setMatrixAt(i, tmp.multiplyMatrices(it.m, o.matrixWorld)); if (it.c) im.setColorAt(i, it.c); });
    im.instanceMatrix.needsUpdate = true;
    if (im.instanceColor) im.instanceColor.needsUpdate = true;
    im.castShadow = true; im.receiveShadow = true; im.frustumCulled = false;
    g.add(im);
  });
  return g;
}

const trs = (pos, rotY, s) => new THREE.Matrix4().compose(pos, new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), rotY),
  new THREE.Vector3(s, s, s));

export async function buildTour(spec, { level, B, world, models }) {
  const T = spec || {};
  const info = { outer: null, scatter: null };
  const loader = new GLTFLoader();
  const extra = {};
  await Promise.all(Object.entries(EXTRA).map(async ([k, u]) => { extra[k] = await loader.loadAsync(u); }));
  const greenMats = [...grassMaterials(models.groundTop.scene), ...grassMaterials(models.groundTopInner.scene)];
  const amp = T.groundNoise ?? 0.08, scale = T.noiseScale ?? 26;
  if (amp > 0) for (const m of greenMats) patchNoise(m, amp, scale);
  // the outer lawn: one big plane just under the strip's top, the strip's own grass colour and the same noise
  if (T.outer !== false) {
    const o = T.outer || {};
    const size = o.size ?? 2400;
    const col = o.colour && o.colour !== 'auto' ? new THREE.Color(o.colour) : (greenMats[0] ? greenMats[0].color.clone() : new THREE.Color('#9dc03a'));
    const mat = new THREE.MeshStandardMaterial({ color: col, roughness: greenMats[0] ? greenMats[0].roughness : 0.8,
      metalness: 0, envMapIntensity: greenMats[0] ? greenMats[0].envMapIntensity : 1 });
    mat.name = 'Green_Light_outer';
    if (amp > 0) patchNoise(mat, amp, scale);
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(size, size), mat);
    plane.rotation.x = -Math.PI / 2;
    const gr = level.ground;
    plane.position.set(((gr.x_min + gr.x_max) / 2) * B, -(o.drop ?? 0.12), 0);
    plane.receiveShadow = true;
    plane.name = 'tour-outer-lawn';
    world.add(plane);
    info.outer = { size, drop: o.drop ?? 0.12, colour: '#' + col.getHexString() };
  }
  // the strip's soil face rows (instanced, no shadow casting) are only for the side view; hidden on request
  if (T.hideFace) {
    world.traverse((o) => { if (o.isInstancedMesh && o.geometry && o.castShadow === false && o.count > 0 && /Dirt/i.test(JSON.stringify((Array.isArray(o.material) ? o.material : [o.material]).map((m) => m.name)))) o.visible = false; });
  }
  // scatter (seeded): grass tufts (single and in clumps), a few bushes and rocks, outside the exclusion boxes
  const S = T.scatter;
  if (S) {
    const r = rng(S.seed || 7);
    const [x0, x1, y0, y1] = S.area || [-60, 200, -140, 140];
    const ex = S.exclude || [];
    const free = (x, y, pad = 0) => !ex.some(([a, b, c, d]) => x > a - pad && x < b + pad && y > c - pad && y < d + pad);
    const base = greenMats[0] ? greenMats[0].color : new THREE.Color('#9dc03a');
    const tint = (k) => new THREE.Color(1, 1, 1).multiplyScalar(k);
    const tufts = [[], [], []];
    const put = (x, y, s) => {
      const k = Math.floor(r() * 3);
      tufts[k].push({ m: trs(s2t(x, y, -0.949 * s), r() * Math.PI * 2, s), c: tint(range(r, 0.78, 1.18)) });
    };
    let nT = 0;
    for (let i = 0; i < (S.tufts || 0); i++) {
      const x = range(r, x0, x1), y = range(r, y0, y1);
      if (free(x, y)) { put(x, y, range(r, 1.6, 3.2)); nT++; }
    }
    for (let i = 0; i < (S.clumps || 0); i++) {
      const cx = range(r, x0, x1), cy = range(r, y0, y1);
      if (!free(cx, cy, 3)) continue;
      const n = 8 + Math.floor(r() * 14), rad = range(r, 1.5, 4.5);
      for (let j = 0; j < n; j++) {
        const a = r() * Math.PI * 2, d = rad * Math.sqrt(r());
        const x = cx + d * Math.cos(a), y = cy + d * Math.sin(a);
        if (free(x, y)) { put(x, y, range(r, 2.0, 3.8)); nT++; }
      }
    }
    tufts.forEach((list, k) => world.add(instancedTinted(models['grass' + (k + 1)].scene, list)));
    const bushes = [], fruit = [], rocks1 = [], rocks2 = [];
    for (let i = 0; i < (S.bushes || 0); i++) {
      const x = range(r, x0, x1), y = range(r, y0, y1);
      if (!free(x, y, 6)) continue;
      (r() < 0.3 ? fruit : bushes).push({ m: trs(s2t(x, y, 0), r() * Math.PI * 2, QUAT_UNIT * range(r, 0.7, 1.15)), c: null });
    }
    for (let i = 0; i < (S.rocks || 0); i++) {
      const x = range(r, x0, x1), y = range(r, y0, y1);
      if (!free(x, y, 3)) continue;
      (r() < 0.6 ? rocks1 : rocks2).push({ m: trs(s2t(x, y, 0.1), r() * Math.PI * 2, QUAT_UNIT * range(r, 0.45, 1.0)), c: null });
    }
    world.add(instancedTinted(models.bush.scene, bushes), instancedTinted(models.bushFruit.scene, fruit),
      instancedTinted(extra.rock1.scene, rocks1), instancedTinted(extra.rock2.scene, rocks2));
    info.scatter = { tufts: nT, bushes: bushes.length + fruit.length, rocks: rocks1.length + rocks2.length, area: [x0, x1, y0, y1], exclude: ex };
  }
  return info;
}

// display enemies: [{id, path: [[u, x, y], ...], yaw?, ease?}] -> the state updateEnemy() takes, at video time u
function enemyAt(e, u) {
  const P = e.path;
  let i = 0;
  while (i < P.length - 2 && u > P[i + 1][0]) i++;
  const a = P[i], b = P[Math.min(i + 1, P.length - 1)];
  const w = u <= P[0][0] ? 0 : u >= P[P.length - 1][0] ? 1 : ease(e.ease || 'linear', (u - a[0]) / Math.max(1e-9, b[0] - a[0]));
  const x = a[1] + (b[1] - a[1]) * w, y = a[2] + (b[2] - a[2]) * w;
  // distance walked so far (drives the walk cycle): the path length up to here
  let dist = 0;
  for (let j = 0; j < i; j++) dist += Math.hypot(P[j + 1][1] - P[j][1], P[j + 1][2] - P[j][2]);
  dist += Math.hypot(x - a[1], y - a[2]);
  const moving = !(u <= P[0][0] || u >= P[P.length - 1][0]) && (Math.abs(b[1] - a[1]) + Math.abs(b[2] - a[2]) > 1e-6);
  const yaw = e.yaw !== undefined && e.yaw !== null ? (e.yaw * Math.PI) / 180 : Math.atan2(b[2] - a[2], b[1] - a[1]);
  return { x, y, z: 0, yaw, state: 1, dist, t: u, walkWeight: moving ? 1 : (e.idle === false ? 1 : 0) };
}

export function tourUpdate(T, u, { coinHolders, enemyHolders, B }) {
  if (!T) return;
  const spin = T.coinSpin ?? 1.6, bob = T.coinBob ?? 1.8;
  const ids = T.coins === 'all' || T.coins === undefined ? Object.keys(coinHolders) : T.coins || [];
  for (const id of Object.keys(coinHolders)) {
    const h = coinHolders[id];
    if (!ids.includes(id)) { h.visible = false; continue; }
    h.visible = true;
    h.scale.setScalar(1);
    h.quaternion.identity();
    h.position.copy(h.userData.base);
    if (bob > 0) h.position.y += 0.06 * B * Math.sin((2 * Math.PI * u) / bob);
    const inner = h.userData.inner;
    inner.rotation.set(0, (2 * Math.PI * u) / spin + (T.coinPhase ?? 0), 0);
    inner.traverse((o) => { if (o.isMesh && o.material) o.material.opacity = 1; });
    if (h.userData.sparks) h.userData.sparks.visible = false;
  }
  const shown = new Set();
  for (const e of T.enemies || []) {
    const hd = enemyHolders[e.id];
    if (!hd) continue;
    const st = enemyAt(e, u);
    updateEnemy(hd, st, B, st.yaw, null);
    shown.add(e.id);
  }
  for (const id of Object.keys(enemyHolders)) if (!shown.has(id)) enemyHolders[id].visible = false;
}

export { clamp, simYawToModelRotY };
