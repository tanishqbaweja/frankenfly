// GR (2026-11-04): the dark studio for GR-3, the body showcase. The NeuroMechFly body (FlyGym, Apache-2.0) posed from a
// recorded run (the legs as our walking program moved them in the run, the root as the physics moved it) on a dark floor
// that fades into the background, with a key light (soft contact-hardening shadow), two rim lights that keep to the
// camera's far side, a dim fill and a small softbox environment for the clearcoat. A perspective camera on eased
// keyframes (orbit: azimuth / elevation / distance / lens around a target), a thin-lens depth of field, crisp wings.
// Per take (spec): the legs light in turn or in their two tripod groups, the feet glint where they touch the floor, the
// proboscis unfolds from the run's tongue-neuron (MN9) spikes, the whole body can turn to dark glass (x-ray) with the
// real MaleCNS central nervous system glowing inside it, and the lights can be ramped for a reveal.
// Everything is a pure function of the frame number (render mode is deterministic).
// Azimuth: 0 = the camera on the fly's right side (as the level's side camera), +90 = in front of it, -90 = behind.
import * as THREE from 'three';
import { fetchJSON, s2t, SIM_TO_THREE, clamp, smoothstep } from './util.js';
import { loadNeuroMechFly } from './fly.js';
import { Recording } from './replay.js';
import { mn9Rate, extension } from './moment.js';
import { TimeMap, keyPair, mixField, envelope, smoothZP, sampleGrid } from './grspec.js';
import { patchPCSS, pcssK } from './pcss.js';
import { loadBrain } from './brain.js';
import { StudioFX } from './studiofx.js';

const DEG = Math.PI / 180;
const LEGS = ['rf', 'lf', 'rm', 'lm', 'rh', 'lh'];                       // "in turn": near side first, front to back
const LEG_SEGS = ['coxa', 'trochanterfemur', 'tibia', 'tarsus1', 'tarsus2', 'tarsus3', 'tarsus4', 'tarsus5'];
const TRIPOD = { lf: 0, rm: 0, lh: 0, rf: 1, lm: 1, rh: 1 };              // the two groups of a tripod gait

// a small dark room with softboxes, as a PMREM environment (the clearcoat's reflections in the studio)
function studioEnvironment(renderer) {
  const sc = new THREE.Scene();
  const room = new THREE.Mesh(new THREE.BoxGeometry(10, 10, 10), new THREE.MeshBasicMaterial({ color: '#0b0e13', side: THREE.BackSide }));
  sc.add(room);
  const box = (w, h, pos, look, c) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: c, side: THREE.DoubleSide }));
    m.position.set(...pos); m.lookAt(...look); sc.add(m);
  };
  box(4.5, 2.2, [1.5, 4.6, 1.5], [0, 0, 0], new THREE.Color(5.0, 4.8, 4.5));    // overhead key softbox
  box(1.6, 3.6, [-4.6, 1.6, -2.0], [0, 0, 0], new THREE.Color(1.6, 2.0, 2.6));  // cool strip, back left
  box(1.6, 3.6, [-3.0, 1.4, 4.4], [0, 0, 0], new THREE.Color(2.2, 2.0, 1.8));   // warm strip, back right
  box(6.0, 1.0, [4.8, 0.6, 0.0], [0, 0, 0], new THREE.Color(0.7, 0.75, 0.8));   // low front bounce
  const pm = new THREE.PMREMGenerator(renderer);
  const tex = pm.fromScene(sc, 0.04).texture;
  pm.dispose();
  return tex;
}

// the floor: dark, matte, receiving the key light's shadow; it fades into the background colour away from the pool
// around the subject, so there is no horizon line; an optional hairline grid (lab paper), faded the same way
function makeFloor(o) {
  const mat = new THREE.MeshStandardMaterial({ color: new THREE.Color(o.color || '#141a21'), roughness: o.roughness ?? 0.78, metalness: 0 });
  const U = { uPool: { value: new THREE.Vector3() }, uPoolR: { value: o.poolR ?? 6.5 }, uBg: { value: new THREE.Color(o.bg || '#090c11') },
    uGrid: { value: o.grid ?? 0 }, uGridMM: { value: o.gridMM ?? 1 } };
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, U);
    sh.vertexShader = sh.vertexShader.replace('void main() {', 'varying vec3 vWp;\nvoid main() {')
      .replace('#include <worldpos_vertex>', '#include <worldpos_vertex>\nvWp = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    sh.fragmentShader = sh.fragmentShader.replace('void main() {', [
      'uniform vec3 uPool; uniform float uPoolR; uniform vec3 uBg; uniform float uGrid; uniform float uGridMM;',
      'varying vec3 vWp;', 'void main() {'].join('\n'))
      .replace('#include <tonemapping_fragment>', [
        '{',
        '  float d = length(vWp.xz - uPool.xz) / uPoolR;',
        '  float k = smoothstep(0.0, 1.0, d);',
        '  if (uGrid > 0.0) {',
        '    vec2 g = abs(fract(vWp.xz / uGridMM - 0.5) - 0.5) / fwidth(vWp.xz / uGridMM);',
        '    float line = 1.0 - min(min(g.x, g.y), 1.0);',
        '    gl_FragColor.rgb += vec3(0.55, 0.65, 0.75) * line * uGrid * (1.0 - k);',
        '  }',
        '}',
        '#include <tonemapping_fragment>'].join('\n'))
      // the fade to the background after tone mapping, so the far floor equals the (untouched) clear colour exactly
      .replace('#include <colorspace_fragment>', [
        '{',
        '  float d2 = length(vWp.xz - uPool.xz) / uPoolR;',
        '  gl_FragColor.rgb = mix(gl_FragColor.rgb, uBg, smoothstep(0.05, 1.0, d2));',
        '}',
        '#include <colorspace_fragment>'].join('\n'));
  };
  mat.customProgramCacheKey = () => 'grfloor';
  const m = new THREE.Mesh(new THREE.CircleGeometry(o.radius ?? 400, 128), mat);
  m.rotation.x = -Math.PI / 2;
  m.receiveShadow = true;
  m.name = 'studio-floor';
  m.userData.U = U;
  return m;
}

// a per-material glow term (legs lighting up): outgoingLight += colour x (0.3 + 0.7 fresnel) x amount
function glowMaterial(base) {
  const m = base.clone();
  // uGlowFill: share of the leg tinted to the glow colour (0 = the body colour kept, only the edges light up)
  const U = { uGlow: { value: 0 }, uGlowCol: { value: new THREE.Color('#e8f2ff') }, uGlowFill: { value: 0.25 }, uGlowRim: { value: 1.0 } };
  const prev = base.onBeforeCompile;
  m.onBeforeCompile = (sh, r) => {
    if (prev) prev.call(base, sh, r);
    Object.assign(sh.uniforms, U);
    sh.fragmentShader = sh.fragmentShader.replace('void main() {', 'uniform float uGlow;\nuniform vec3 uGlowCol;\nuniform float uGlowFill;\nuniform float uGlowRim;\nvoid main() {')
      .replace('#include <opaque_fragment>', [
        '{',
        '  vec3 gV = isOrthographic ? vec3(0.0, 0.0, 1.0) : normalize(vViewPosition);',
        '  float gf = pow(1.0 - clamp(abs(dot(normal, gV)), 0.0, 1.0), 2.2);',
        '  float lum = dot(outgoingLight, vec3(0.2126, 0.7152, 0.0722));',
        '  vec3 tinted = uGlowCol * (0.25 + 1.6 * lum);',
        '  outgoingLight = mix(outgoingLight, tinted, uGlowFill * uGlow) + uGlowCol * (0.05 + 1.15 * gf) * uGlowRim * uGlow;',
        '}',
        '#include <opaque_fragment>'].join('\n'));
  };
  const key = base.customProgramCacheKey ? base.customProgramCacheKey.bind(base) : () => '';
  m.customProgramCacheKey = () => key() + '|glow';
  m.userData.U = U;
  return m;
}

// x-ray (dark glass) term for every body material: the CNS glow reads as inside the body
function xrayInject(mat, U, G) {
  const prev = mat.onBeforeCompile;
  const owner = mat;
  mat.onBeforeCompile = (sh, r) => {
    if (prev) prev.call(owner, sh, r);
    sh.uniforms.uXray = U;
    sh.uniforms.uGlass = G;
    sh.fragmentShader = sh.fragmentShader.replace('void main() {', 'uniform float uXray;\nuniform float uGlass;\nvoid main() {')
      .replace('#include <tonemapping_fragment>', [
        '{',
        '  vec3 xV = isOrthographic ? vec3(0.0, 0.0, 1.0) : normalize(vViewPosition);',
        '  float xf = pow(1.0 - clamp(abs(dot(normal, xV)), 0.0, 1.0), 2.2);',
        '  vec3 glass = (vec3(0.012, 0.024, 0.042) + vec3(0.20, 0.38, 0.58) * xf) * uGlass;',
        '  gl_FragColor.rgb = mix(gl_FragColor.rgb, glass, mix(0.92, 1.0, 1.0 - uGlass) * uXray);',
        '}',
        '#include <tonemapping_fragment>'].join('\n'));
  };
  const key = mat.customProgramCacheKey ? mat.customProgramCacheKey.bind(mat) : () => '';
  mat.customProgramCacheKey = () => key() + '|sxray';
}

export async function runStudio(GR, P) {
  const W = P.render && P.w ? P.w : window.innerWidth;
  const H = P.render && P.h ? P.h : window.innerHeight;
  document.getElementById('overlay').style.display = 'none';
  const msgEl = document.getElementById('msg');
  const canvas = document.getElementById('gl');
  const alpha = !!GR.alpha;
  if (alpha) { document.documentElement.style.background = 'transparent'; document.body.style.background = 'transparent'; }
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: P.render, alpha, powerPreference: 'high-performance' });
  renderer.setPixelRatio(P.render ? Math.max(1, GR.ss || P.ss || 1) : Math.min(2, window.devicePixelRatio || 1));
  renderer.setSize(W, H);
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = GR.exposure ?? 1.0;
  renderer.shadowMap.enabled = true;
  patchPCSS({ blocker: 24, pcf: 64, search: 0.08 });
  renderer.shadowMap.type = THREE.PCFShadowMap;
  if (alpha) renderer.setClearColor(0x000000, 0);

  const recJson = await fetchJSON(GR.rec);
  const rec = new Recording(recJson, {});
  const L = GR.look || {};
  const fly = await loadNeuroMechFly('models/neuromechfly/fly_manifest.json', {
    rim: L.rim ?? 0.22, rimColor: L.rimColor || '#ffd9a8', rimTop: L.rimTop ?? 0.8, rimEyeColor: '#ffb38f',
    tongueTint: 0.55, tongueSkin: true, labRoll: 25, labOpen: 10, labAsym: 0, labPress: 1, labHair: false, tongueLook: 'v5',
    meshes: P.flymesh, colours: P.flycol });
  fly.setAxisOrder(rec.axisOrder);
  const wingVisU = { value: 1 };
  // the wings in the studio: clear membranes (most light passes; the edges and grazing angles catch it)
  {
    const wm = fly.mats.wing;
    wm.opacity = 1;
    wm.envMapIntensity = L.wingEnv ?? 0.5;
    wm.iridescence = 1.0;
    const wA = L.wingAlpha ?? [0.07, 0.5];
    // uWingVis: the wings' visibility (0 while the body is still invisible in GR-3a's dark opening, 1 otherwise)
    wm.onBeforeCompile = (sh) => {
      sh.uniforms.uWingVis = wingVisU;
      sh.fragmentShader = sh.fragmentShader.replace('void main() {', 'uniform float uWingVis;' + String.fromCharCode(10) + 'void main() {')
        .replace('#include <opaque_fragment>', [
        '{',
        '  vec3 wV = isOrthographic ? vec3(0.0, 0.0, 1.0) : normalize(vViewPosition);',
        // the face's own normal (screen derivatives): the wing mesh has a few faces wound the other way, whose
        // smoothed normals made dark shards; the face normal treats both sides alike
        '  vec3 gN = normalize(cross(dFdx(vViewPosition), dFdy(vViewPosition)));',
        '  float wf = pow(1.0 - clamp(abs(dot(gN, wV)), 0.0, 1.0), 2.5);',
        '  outgoingLight = mix(outgoingLight, vec3(0.78, 0.84, 0.92) * (0.35 + 0.65 * wf), 0.6);',
        `  diffuseColor.a = mix(${wA[0].toFixed(3)}, ${wA[1].toFixed(3)}, wf) * uWingVis;`,
        '}',
        '#include <opaque_fragment>'].join(String.fromCharCode(10)));
    };
    wm.customProgramCacheKey = () => 'studiowing' + wA.join(',');
    wm.needsUpdate = true;
  }
  fly.setPose({});
  const flyBox = fly.bodyBox();
  const flyCentreLocal = flyBox.getCenter(new THREE.Vector3());

  const scene = new THREE.Scene();
  const bgCol = new THREE.Color(L.bg || '#090c11');
  scene.background = alpha ? null : bgCol;
  scene.environment = studioEnvironment(renderer);
  scene.environmentIntensity = L.env ?? 0.22;

  // lights (camera-relative unless lightsFixed): key with the soft shadow, two rims on the far side, a dim fill
  const key = new THREE.DirectionalLight(L.keyColor || '#fff1e2', 1);
  key.castShadow = true;
  key.shadow.mapSize.set(4096, 4096);
  const kh = L.shadowHalf ?? 7;
  Object.assign(key.shadow.camera, { left: -kh, right: kh, top: kh, bottom: -kh, near: 0.5, far: 120 });
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.bias = -0.00012;
  key.shadow.normalBias = 0.006;
  key.shadow.radius = pcssK(L.keySoft ?? 4, 2 * kh, 0.5, 120);
  const rimA = new THREE.DirectionalLight(L.rimAColor || '#cfe2ff', 1);
  const rimB = new THREE.DirectionalLight(L.rimBColor || '#ffe4cc', 1);
  const fill = new THREE.HemisphereLight('#8ea6c6', '#07090c', 1);
  scene.add(key, key.target, rimA, rimA.target, rimB, rimB.target, fill);
  for (const l of [key, rimA, rimB, fill]) { l.layers.enable(1); l.layers.enable(2); }

  const floor = GR.floor === false ? null : makeFloor({ ...(GR.floorLook || {}), bg: L.bg || '#090c11' });
  if (floor) scene.add(floor);
  scene.add(fly.group);

  // per-leg glow materials (legs light in turn, tripod groups)
  const legMats = {};
  if (GR.legs) {
    for (const lg of LEGS) {
      const segs = LEG_SEGS.map((s) => fly.segMesh[`${lg}_${s}`]).filter(Boolean);
      if (!segs.length) continue;
      const gm = glowMaterial(segs[0].material);
      for (const m of segs) m.material = gm;
      legMats[lg] = gm;
    }
  }
  // the whole body as dark glass (x-ray) while the CNS glows, and the CNS itself
  const xrayU = { value: 0 }, glassU = { value: 1 };
  if (GR.xray) {
    const seen = new Set();
    fly.group.traverse((o) => {
      if (!o.isMesh || seen.has(o.material) || o.material === fly.mats.wing) return;
      seen.add(o.material);
      xrayInject(o.material, xrayU, glassU);
    });
  }
  const brain = GR.brain ? await loadBrain('models/malecns/outline_shells_all_parts.glb', GR.brain) : null;
  const bodyMats = () => {
    const s = new Set(fly.bodyMaterials());
    for (const m of Object.values(legMats)) s.add(m);
    return [...s];
  };
  fly.setFocusLayers();

  // ---- time: body pose sim time (spec.time), the tongue's sim time (spec.tongue.time), the take length
  const tm = new TimeMap(GR.time, GR.dur);
  const ttm = GR.tongue && GR.tongue.time ? new TimeMap(GR.tongue.time, GR.dur) : null;
  const nFrames = Math.max(1, Math.floor(GR.dur * P.fps + 1e-6));
  const t0s = GR.origin ?? tm.sim(0);
  const o0 = rec.sample(t0s).pos;
  const origin = { x: o0[0], y: o0[1] };
  // smoothed tracks for the camera target (sim frame grid), three.js axes, relative to the origin
  const cx = Float64Array.from(rec.frames, (f) => f.root[0] - origin.x);
  const cz = Float64Array.from(rec.frames, (f) => -(f.root[1] - origin.y));
  const cy = Float64Array.from(rec.frames, (f) => f.root[2]);
  const tau = (GR.camera && GR.camera.tau) ?? 0.15;
  // camera.causal: a forward-only (lagging) follow, so a leap carries the fly across the frame before the camera catches
  // up (a zero-phase follow would start moving before the leap)
  const fwd = (raw, dt, tau) => {
    const out = new Float64Array(raw.length), a = 1 - Math.exp(-dt / tau);
    out[0] = raw[0];
    for (let i = 1; i < raw.length; i++) out[i] = out[i - 1] + a * (raw[i] - out[i - 1]);
    return out;
  };
  const causal = GR.camera && GR.camera.causal;
  const sm = causal ? fwd : smoothZP;
  const tauY = (GR.camera && GR.camera.tauY) ?? (causal ? tau : Math.max(tau, 0.25));
  const sx = sm(cx, rec.dt, tau), sz = sm(cz, rec.dt, tau), sy = sm(cy, rec.dt, tauY);

  // ---- pose the fly at sim time t (body) and tongue time tt
  const tmpV = new THREE.Vector3();
  const tipLocal = new THREE.Vector3(0.0, 0.0, -0.112);
  function pose(t, tt = null) {
    const s = rec.sample(t);
    s2t(s.pos[0] - origin.x, s.pos[1] - origin.y, s.pos[2], fly.group.position);
    fly.group.quaternion.copy(SIM_TO_THREE).multiply(s.quat);
    const ang = s.angles;
    if (fly.prob) {
      let e = 0;
      if (tt !== null) e = extension(mn9Rate(rec, tt, GR.tongue.tau ?? 0.04), GR.tongue.sat ?? 55);
      fly.setTongueInflate(e);
      if (e > 0) Object.assign(ang, fly.proboscisPose(fly.restReach(GR.tongue?.reach ?? 0.96), e));
      else Object.assign(ang, { 'c_head-c_rostrum-pitch': 0, 'c_rostrum-c_haustellum-pitch': 0 });
      if (fly.setLabellumOpen) fly.setLabellumOpen(0);
    }
    fly.setPose(ang);
    fly.group.updateMatrixWorld(true);
    return s;
  }
  const tipWorld = (lg, out) => fly.segMesh[`${lg}_tarsus5`].localToWorld(out.copy(tipLocal));

  // ---- the feet: tip heights over the take (2 ms grid): swing amount per leg, and touchdowns (glints)
  const feet = { swing: {}, events: [] };
  if (GR.legs || GR.glints) {
    const tA = tm.sim(0), tB = tm.sim(GR.dur), step = 0.002;
    const ts = [];
    for (let t = Math.min(tA, tB) - 0.05; t <= Math.max(tA, tB) + 0.05; t += step) ts.push(t);
    const hs = {}, ps = {};
    for (const lg of LEGS) { hs[lg] = new Float64Array(ts.length); ps[lg] = []; }
    ts.forEach((t, i) => {
      pose(t);
      for (const lg of LEGS) { tipWorld(lg, tmpV); hs[lg][i] = tmpV.y; ps[lg].push([tmpV.x, tmpV.z]); }
    });
    for (const lg of LEGS) {
      const h = hs[lg];
      const sorted = Array.from(h).sort((a, b) => a - b);
      const hmin = sorted[Math.floor(0.05 * sorted.length)];
      const sw = new Float64Array(h.length);
      let down = true;
      for (let i = 0; i < h.length; i++) {
        const dh = h[i] - hmin;
        sw[i] = smoothstep(0.02, 0.09, dh);
        if (down && dh > 0.07) down = false;
        else if (!down && dh < 0.025) {
          down = true;
          feet.events.push({ leg: lg, t: ts[i], x: ps[lg][i][0], z: ps[lg][i][1] });
        }
      }
      feet.swing[lg] = { t0: ts[0], step, v: sw, hmin };
    }
  }
  const swingAt = (lg, t) => {
    const s = feet.swing[lg];
    if (!s) return 0;
    const u = (t - s.t0) / s.step;
    const i = clamp(Math.floor(u), 0, s.v.length - 2), f = clamp(u - i, 0, 1);
    return s.v[i] + (s.v[i + 1] - s.v[i]) * f;
  };

  // glint rings (layer 4, crisp, additive): one per touchdown, expanding and fading over glint.len sim s
  const glints = [];
  if (GR.glints) {
    const G = GR.glints;
    const ringGeo = new THREE.RingGeometry(0.82, 1.0, 64);
    const dotTex = (() => {
      const c = document.createElement('canvas'); c.width = c.height = 64;
      const g = c.getContext('2d'); const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
      gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.35, 'rgba(255,240,220,0.45)'); gr.addColorStop(1, 'rgba(255,230,200,0)');
      g.fillStyle = gr; g.fillRect(0, 0, 64, 64);
      const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
    })();
    for (const e of feet.events) {
      const mat = new THREE.MeshBasicMaterial({ color: new THREE.Color(G.color || '#ffe6c4'), transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false, side: THREE.DoubleSide });
      const ring = new THREE.Mesh(ringGeo, mat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(e.x, 0.004, e.z);
      ring.layers.set(4);
      const dm = new THREE.MeshBasicMaterial({ map: dotTex, color: new THREE.Color(G.color || '#ffe6c4'), transparent: true, opacity: 0,
        blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false });
      const dot = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), dm);
      dot.rotation.x = -Math.PI / 2;
      dot.position.set(e.x, 0.005, e.z);
      dot.layers.set(4);
      scene.add(ring, dot);
      glints.push({ e, ring, dot });
    }
  }

  // ---- camera: perspective, eased keys {u, az, el (deg), dist (mm), fov (deg), target, tx, ty, tz}
  const camera = new THREE.PerspectiveCamera(30, W / H, 0.05, 3000);
  const CK = (GR.camera && GR.camera.keys) || [{ u: 0, az: 20, el: 12, dist: 14, fov: 22, target: 'fly' }];
  const headC = new THREE.Vector3(), bodyC = new THREE.Vector3();
  const targetOf = (k, t) => {
    let p;
    if (k.target === 'world') p = new THREE.Vector3(k.x || 0, k.y || 0, k.z || 0);
    else if (k.target === 'head') { fly.headCentreWorld(headC); p = headC.clone(); }
    else {
      p = new THREE.Vector3(sampleGrid(sx, rec.t0, rec.dt, t) + flyCentreLocal.x, sampleGrid(sy, rec.t0, rec.dt, t) + flyCentreLocal.z,
        sampleGrid(sz, rec.t0, rec.dt, t));
      if (k.target === 'legs') p.y = 0.42;
    }
    p.x += k.tx || 0; p.y += k.ty || 0; p.z += k.tz || 0;
    return p;
  };
  function placeCamera(u, t) {
    const { a, b, w } = keyPair(CK, u);
    const az = mixField(a, b, 'az', w, false, 20) * DEG, el = mixField(a, b, 'el', w, false, 12) * DEG;
    const dist = mixField(a, b, 'dist', w, true, 14), fov = mixField(a, b, 'fov', w, false, 22);
    const ta = targetOf(a, t), tb = a === b ? ta : targetOf(b, t);
    const T = ta.lerp(tb, w);
    const dir = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
    camera.fov = fov;
    camera.updateProjectionMatrix();
    camera.position.copy(T).addScaledVector(dir, dist);
    camera.lookAt(T);
    const roll = mixField(a, b, 'roll', w, false, 0) * DEG;
    if (roll) camera.rotateZ(roll);
    camera.updateMatrixWorld();
    return { T, az, el, dist, fov };
  }
  // lights follow the camera's azimuth (unless lightsFixed): key front-left-above, rims behind on both sides
  const lightDir = (az, el) => new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
  function placeLights(c, u) {
    const base = GR.lightsFixed ? 0 : c.az;
    const lk = GR.lights || {};
    const kA = (L.keyAz ?? -55) * DEG, kE = (L.keyEl ?? 50) * DEG;
    const T = c.T;
    const kd = lightDir(base + kA, kE);
    // the shadow frustum follows the target, snapped to whole texels (no crawl)
    const tex = (2 * kh) / 4096;
    key.target.position.copy(T);
    key.position.copy(T).addScaledVector(kd, 60);
    {
      const lz = kd.clone().normalize(), lx = new THREE.Vector3(0, 1, 0).cross(lz).normalize(), ly = lz.clone().cross(lx);
      const a1 = Math.round(T.dot(lx) / tex) * tex, b1 = Math.round(T.dot(ly) / tex) * tex, c1 = T.dot(lz);
      const ts = lx.multiplyScalar(a1).addScaledVector(ly, b1).addScaledVector(lz, c1);
      key.target.position.copy(ts); key.position.copy(ts).addScaledVector(kd, 60);
    }
    key.intensity = (L.key ?? 2.6) * (lk.key ? envelope(lk.key, u) : 1);
    rimA.position.copy(T).addScaledVector(lightDir(base + (L.rimAAz ?? 155) * DEG, (L.rimAEl ?? 28) * DEG), 60);
    rimB.position.copy(T).addScaledVector(lightDir(base + (L.rimBAz ?? -150) * DEG, (L.rimBEl ?? 22) * DEG), 60);
    rimA.target.position.copy(T); rimB.target.position.copy(T);
    rimA.intensity = (L.rimA ?? 3.0) * (lk.rim ? envelope(lk.rim, u) : 1);
    rimB.intensity = (L.rimB ?? 1.6) * (lk.rim ? envelope(lk.rim, u) : 1);
    fill.intensity = (L.fill ?? 0.35) * (lk.fill ? envelope(lk.fill, u) : 1);
    scene.environmentIntensity = (L.env ?? 0.22) * (lk.env ? envelope(lk.env, u) : 1);
    for (const l of [key, rimA, rimB]) { l.target.updateMatrixWorld(); l.updateMatrixWorld(); }
  }

  const fx = new StudioFX(renderer, Math.round(W * renderer.getPixelRatio()), Math.round(H * renderer.getPixelRatio()), { vig: L.vig ?? 0.32 });
  const legCol = new THREE.Color(), colA = new THREE.Color(), colB = new THREE.Color();
  function draw(u) {
    const t = tm.sim(u);
    const tt = ttm ? ttm.sim(u) : null;
    pose(t, tt);
    const c = placeCamera(u, t);
    placeLights(c, u);
    if (floor) { floor.userData.U.uPool.value.set(c.T.x, 0, c.T.z); }
    // legs: in turn (seq) or tripod groups (swing-lit)
    if (GR.legs) {
      const G = GR.legs;
      if (G.mode === 'tripod') {
        colA.set(G.colA || '#eef3f8'); colB.set(G.colB || '#7fc0ee');
        const on = G.amount ? envelope(G.amount, u) : 1;
        for (const lg of LEGS) {
          const m = legMats[lg]; if (!m) continue;
          m.userData.U.uGlowCol.value.copy(TRIPOD[lg] === 0 ? colA : colB);
          m.userData.U.uGlowFill.value = G.fill ?? 0.8; m.userData.U.uGlowRim.value = G.rim ?? 0.7;
          m.userData.U.uGlow.value = on * ((G.base ?? 0.45) + (1 - (G.base ?? 0.45)) * swingAt(lg, t));
        }
      } else {
        legCol.set(G.color || '#e6f1ff');
        const order = G.order || LEGS;
        order.forEach((lg, i) => {
          const m = legMats[lg]; if (!m) return;
          const s0 = G.start + i * (G.stagger ?? 0.13);
          const up = smoothstep(s0, s0 + (G.rise ?? 0.16), u);
          const settle = G.settle ? 1 - (1 - G.settle) * smoothstep(s0 + 0.35, s0 + 1.4, u) : 1;
          const off = G.off ? 1 - smoothstep(G.off[0], G.off[1], u) : 1;
          m.userData.U.uGlowCol.value.copy(legCol);
          m.userData.U.uGlowFill.value = G.fill ?? 0.18; m.userData.U.uGlowRim.value = G.rim ?? 1.0;
          m.userData.U.uGlow.value = up * settle * off * (G.level ?? 1);
        });
      }
    }
    // glints
    if (glints.length) {
      const len = GR.glints.len ?? 0.075, rmax = GR.glints.r ?? 0.2;
      for (const g of glints) {
        const d = (t - g.e.t) / len;
        const on = d >= 0 && d <= 1;
        g.ring.visible = on; g.dot.visible = on;
        if (!on) continue;
        const k = 1 - Math.pow(1 - d, 2);
        const r = 0.035 + (rmax - 0.035) * k;
        g.ring.scale.set(r, r, r);
        g.ring.material.opacity = (GR.glints.gain ?? 0.9) * (1 - d) * (1 - d);
        g.dot.scale.setScalar(0.16 * (1 - 0.5 * d));
        g.dot.material.opacity = (GR.glints.gain ?? 0.9) * 0.8 * (1 - smoothstep(0, 0.6, d));
      }
    }
    // x-ray body + CNS glow
    const xr = GR.xray ? envelope(GR.xray, u) : 0;
    xrayU.value = xr;
    glassU.value = GR.glass ? envelope(GR.glass, u) : 1;
    wingVisU.value = 1 - xr * (1 - Math.min(1, glassU.value / 0.85));   // wings appear with the glass body
    let brainOn = false;
    if (brain) {
      fly.nodes['c_head'].updateWorldMatrix(true, false);
      brain.update(fly.nodes['c_head'].matrixWorld, envelope(GR.brain.amount, u), 0);
      brainOn = true;
    }
    // depth of field: focus on the target (or a fixed distance), aperture eased by keys
    const D = GR.camera || {};
    const focus = D.focusKeys ? envelope(D.focusKeys, u) : c.dist + (D.focusOffset ?? 0);
    const ap = D.apertureKeys ? envelope(D.apertureKeys, u) : (D.aperture ?? 0.1);
    fly.group.updateMatrixWorld(true);
    const bc = flyBox.getCenter(bodyC).applyMatrix4(fly.group.matrixWorld);
    const v = bc.clone().project(camera);
    const keep = D.keepFly === false ? [] : [{ x: bc.x, y: bc.y, z: bc.z, r: D.keepR ?? 0.0 }].filter((k) => k.r > 0);
    if (alpha) {
      // an alpha element (the turntable): drawn straight to the transparent canvas, no floor, no depth of field (the
      // whole fly is in focus), wings in the same pass
      renderer.setRenderTarget(null);
      renderer.setClearColor(0x000000, 0);
      renderer.clear();
      camera.layers.set(0);
      camera.layers.enable(2);
      renderer.render(scene, camera);
      camera.layers.set(0);
    } else {
      fx.render(scene, camera, { focus, aperture: ap, maxBlur: D.maxBlur ?? 26, farBlur: D.farBlur ?? 22, keep,
        ctr: { x: (v.x * 0.5 + 0.5) * W * renderer.getPixelRatio(), y: (-v.y * 0.5 + 0.5) * H * renderer.getPixelRatio() },
        vig: L.vig ?? 0.32, bodyMaterials: bodyMats() });
    }
    if (brainOn) brain.render(renderer, camera);
    if (P.sync) { const gl = renderer.getContext(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); }
    return { t, c };
  }

  renderer.compile(scene, camera);
  draw(0);
  msgEl.classList.add('hidden');
  const flyScreenBox = () => {
    const bb = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
    const p = new THREE.Vector3();
    for (let i = 0; i < 8; i++) {
      p.set(i & 1 ? flyBox.max.x : flyBox.min.x, i & 2 ? flyBox.max.y : flyBox.min.y, i & 4 ? flyBox.max.z : flyBox.min.z)
        .applyMatrix4(fly.group.matrixWorld).project(camera);
      const x = (p.x * 0.5 + 0.5) * W, y = (-p.y * 0.5 + 0.5) * H;
      bb.x0 = Math.min(bb.x0, x); bb.x1 = Math.max(bb.x1, x); bb.y0 = Math.min(bb.y0, y); bb.y1 = Math.max(bb.y1, y);
    }
    return bb;
  };
  Object.assign(window.REPLAY, {
    ready: true, nFrames,
    renderFrame(k) { const r = draw(k / P.fps); return { k, t: r.t }; },
    flyScreenBox,
    info: { width: W, height: H, fps: P.fps, durVideo: GR.dur, renderer: (() => { try { const gl = renderer.getContext(); const e = gl.getExtension('WEBGL_debug_renderer_info'); return e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'webgl'; } catch (e) { return 'unknown'; } })(),
      gr: { id: GR.id, mode: 'studio', dur: GR.dur, nFrames, origin: [origin.x, origin.y], simAt: Array.from({ length: Math.floor(GR.dur) + 1 }, (_, i) => [i, +tm.sim(i).toFixed(4)]),
        touchdowns: feet.events.length, glints: glints.length, brain: brain ? { scale: brain.scale, sizeMM: brain.sizeMM } : null, alpha } },
  });
}
