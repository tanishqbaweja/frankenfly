// Fly level replay: loads a level + a recording, builds the scene and either plays it (interactive) or exposes a
// deterministic frame renderer for headless capture (?render=1): window.REPLAY.renderFrame(k).
// Two looks (js/util.js LOOKS): v2 (default) frames the fly as the subject (tighter follow camera with event-driven
// push-ins, depth of field and haze on the far layers, a vignette that follows the fly, a contact shadow, a warmer
// rim, an opening cue); ?look=v1 is the first look, drawn exactly as before.
// v2 also plays each coin touch as a moment (js/moment.js, js/coinfx.js): close-up on the head, extra slow motion
// (a time warp: video time is no longer linear in sim time), the proboscis reaching the coin from the MN9 rate, the coin
// dissolving into sparkles, labels, and the pull-back.
// Run-1 pass (2026-11-02; js/game.js, js/hitfx.js): real recordings. A coin counts only when it is licked (decided from
// the MN9 spikes, never from the coin state); a coin touched but not licked stays in the level and the fly walks past
// it; coins pop in when our level code places them; recorded hits get a game-style hit (red flash, pop, the enemy
// vanishes; the body follows the recording exactly); a score panel; the run tag and the report's labels; the eye-view
// panel only when the eye is the brain's input.
// Fix pass (2026-11-02, game/RUN1_FIX_NOTES.txt; README.txt "FIX PASS"): the camera lives in js/camera.js (pure
// functions of sim time): F1 the close-up locks on the head; F9 a causal follow around jumps with fitted pull-outs;
// F2 a dodged enemy pops and enemies/coins hide the fly's wings; F7 enemy labels from the frame entry; F10 the block
// row drawn where it fits the framing; intro=1 an establishing shot.
// Run-2 pass (2026-11-02, game/RUN2_BUILD_NOTES.txt; README.txt "RUN 2 PASS"): T1 coin-fitted close-ups, T2 the v5
// proboscis, T3 the intro's push about the frame centre and a 1.6 s ease, T4-T6 labels, T5 entry pull-outs (causal);
// level run 2: the moving sky stripes (js/sky.js), the walking chip (js/run2.js), the run-2 raster, eye view and labels,
// the run-2 establishing shot (introrun=1) and the split screen's compact HUD (compact=1).
// Fix1 pass (2026-11-02, game/RUN2_FIX_NOTES.txt; README.txt "FIX1 PASS"): the "?" row's gap over the recorded leaps
// (rowjumpgap, js/rowgap.js), escape spikes that start no jump (gfrepeat), the first coin's level-code line (coincode),
// pops named on time (popname), the walking chip in video time (walkclock), the split screen's label rows
// (compactlabels) and the run-2 intro's tag from frame 0 (introtag).
// Run-3 pass (2026-11-02, game/RUN3_BUILD_NOTES.txt; README.txt "RUN 3 PASS"): level run 3 (no shortcut, honest coins),
// behind URL parameters whose 'auto' resolves to the old values for runs 1-2 (js/run3.js resolveRun3): coin moments from
// the coin states, the coin as a gauge of our sugar-input clock (coinlook=drain), the coin fixed where our level code put
// it, the touching-part callout, the proboscis extended down from the MN9 rate (no laps), close-ups that hold the whole
// coin (closefit=whole) and end causally (holdmode=activity), the run-3 labels, raster rows, eye title and score.
// Run-3 fix pass (2026-11-02, game/RUN3_FIX_NOTES.txt): the drained coin drawn opaque and a used-up coin shrunk away
// (coinglass=frost), the coin sugar lines ending with their input (coinlineend=input), the callout's hold in video time
// (coclock=video), 89301's hit count without "every enemy" (scrhits=all); each 'auto' resolves in js/run3.js.
import * as THREE from 'three';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import { params, fetchJSON, s2t, SIM_TO_THREE, clamp, smoother, smoothstep } from './util.js';
import { loadModels, buildLevel, updateParallax, updateCoin, updateEnemy } from './level.js';
import { loadNeuroMechFly, loadBackupFly, proboscisAngles, prefetchNeuroMechFly } from './fly.js';
import { Recording } from './replay.js';
import { Hud } from './hud.js';
import { FocusFX } from './focus.js';
import { Moments, TimeWarp, mn9Rate, extension, labelAlpha } from './moment.js';
import { CoinFX, easeOutBack } from './coinfx.js';
import { Game, wiringOf, eyeIsBrainInput } from './game.js';
import { HitFX } from './hitfx.js';
import { CameraPath } from './camera.js';
import { SkyStripes } from './sky.js';
import { WalkChip, isRun2 } from './run2.js';
import { leapGapBlocks, hideBlockInstances } from './rowgap.js';
import { resolveRun3, CoinDrain, ContactCallouts, coinFacts } from './run3.js';
// GR pass (2026-11-04, game/level_gr only): close renders driven by a take spec (?gr=takes/<take>.json)
import { loadSpec, TimeMap, keyPair, mixField, envelope, smoothZP, sampleGrid } from './grspec.js';
import { patchPCSS, pcssK } from './pcss.js';
import { loadBrain } from './brain.js';
import { PathCamera } from './pathcam.js';
// GR pass 2 (2026-11-04): the level tour (GR-4), display coins and enemies on the take's clock, set dressing
import { buildTour, tourUpdate } from './tour.js';
// GR pass 2: GR-6, the forehead-pizza gag (an illustration)
import { PizzaGag } from './gag.js';
// Frankenfly: the embed bridge (play / pause / seek / rate from the Lab page)
import { createEmbedClock } from './embed.js';

const P = params();
const EMBED = new URLSearchParams(location.search).get('embed') === '1';   // Frankenfly
const HDR_URL = '../assets/polyhaven_kloofendal-48d-partly-cloudy-puresky/kloofendal_48d_partly_cloudy_puresky_1k.hdr';
const BACKUP_FLY_URL = '../assets/polypizza_fly-kohyzazi/Fly_Kohyzazi.glb';
const SKY = { top: '#4f9de3', mid: '#8fc8ef', horizon: '#dff0fb' };
const RIM = { v1: '#fff1d6', v2: '#ffd59a' };
const CUE_S = 1.4;                  // opening cue length (video seconds)
const msgEl = document.getElementById('msg');
const say = (t) => { msgEl.textContent = t; msgEl.classList.remove('hidden'); };
window.REPLAY = { ready: false, error: null };

function skyTexture() {
  const c = document.createElement('canvas');
  c.width = 4; c.height = 512;
  const g = c.getContext('2d');
  const gr = g.createLinearGradient(0, 0, 0, 512);
  gr.addColorStop(0.0, SKY.top);
  gr.addColorStop(0.55, SKY.mid);
  gr.addColorStop(1.0, SKY.horizon);
  g.fillStyle = gr;
  g.fillRect(0, 0, 4, 512);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// soft elliptical contact shadow (greyscale alpha map: white centre, black rim)
function contactShadowMesh(opacity) {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  g.fillStyle = '#000';
  g.fillRect(0, 0, 128, 128);
  const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  gr.addColorStop(0.0, 'rgb(255,255,255)');
  gr.addColorStop(0.3, 'rgb(210,210,210)');
  gr.addColorStop(0.62, 'rgb(92,92,92)');
  gr.addColorStop(1.0, 'rgb(0,0,0)');
  g.fillStyle = gr;
  g.fillRect(0, 0, 128, 128);
  const mat = new THREE.MeshBasicMaterial({ color: '#160e04', alphaMap: new THREE.CanvasTexture(c), transparent: true,
    opacity, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4 });
  const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat);
  m.rotation.x = -Math.PI / 2;
  m.renderOrder = 1;
  m.name = 'contact-shadow';
  return m;
}

// blocks=auto (v2): the view width (in blocks) that never cuts the floating block row with the top edge: the row is
// either fully above the frame at <= 10 blocks (run 1's level: blocks raised over the 12 mm enemies), or fully in
// view with its top at least 72 px (at 1080p) under the frame top at the peak push-in (the test level: 11.5)
export function autoBlocks(level, B, aspect, g, anchorH, zmax) {
  const blocks = level.blocks || [];
  if (!blocks.length) return { W: 10, mode: 'none' };
  const rowBot = Math.min(...blocks.map((b) => b.z)) * B + 0.0125 * B;     // blocks are drawn at 0.975 about their centre
  const rowTop = Math.max(...blocks.map((b) => b.z + 1)) * B - 0.0125 * B;
  const top = (W, z) => anchorH * (1 - 1 / z) + (1 - g) * (W * B * aspect) / z;
  for (let W = 10; W >= 9.5 - 1e-9; W -= 0.05) if (rowBot >= top(W, 1) + 0.15) return { W: +W.toFixed(2), mode: 'above' };
  for (let W = 10; W <= 13 + 1e-9; W += 0.25) {
    const pxPerMM = 1080 / ((W * B * aspect) / zmax);
    if (rowTop + 72 / pxPerMM <= top(W, zmax)) return { W, mode: 'shown' };
  }
  return { W: 10, mode: 'none' };
}

async function main() {
  // GR pass: a take spec can set the recording, the level, URL-parameter overrides (spec.params), a time map, a
  // keyframed camera, set dressing and the brain glow; mode 'studio' is the dark studio of GR-3 (js/studio.js)
  const GR = P.gr ? await loadSpec(P.gr) : null;
  if (GR) {
    const q = new URLSearchParams(location.search);      // a URL parameter beats the spec's (look benches)
    if (GR.rec && !q.has('rec')) P.rec = GR.rec;
    if (GR.level && !q.has('level')) P.level = GR.level;
    for (const [k, v] of Object.entries(GR.params || {})) if (!q.has(k)) P[k] = v;
    if (GR.mode === 'studio') {
      const { runStudio } = await import('./studio.js');
      return runStudio(GR, P);
    }
  }
  if (P.clean) document.getElementById('overlay').style.display = 'none';   // GR: the HUD fully off
  const W = P.render && P.w ? P.w : window.innerWidth;
  const H = P.render && P.h ? P.h : window.innerHeight;
  document.documentElement.style.fontSize = `${16 * (P.uiscale > 0 ? P.uiscale : H / 1080)}px`;
  const canvas = document.getElementById('gl');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: P.msaa, preserveDrawingBuffer: P.render,
    powerPreference: 'high-performance' });
  // GR: ss = supersampling in render mode (the canvas is drawn at ss x the size and shown at 1x)
  renderer.setPixelRatio(P.render ? Math.max(1, P.ss || 1) : Math.min(2, window.devicePixelRatio || 1));
  renderer.setSize(W, H);
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = P.exposure;
  renderer.shadowMap.enabled = P.shadow > 0;
  renderer.shadowMap.type = { basic: THREE.BasicShadowMap, pcf: THREE.PCFShadowMap, vsm: THREE.VSMShadowMap }[P.shadowType] ?? THREE.PCFSoftShadowMap;
  if (P.pcss > 0) { patchPCSS(); renderer.shadowMap.type = THREE.PCFShadowMap; }   // GR: soft contact-hardening shadows

  // Frankenfly: the fly's files (the largest download) start now, in parallel with the level, the recording and the sky
  if (P.fly !== 'backup') prefetchNeuroMechFly('models/neuromechfly/fly_manifest.json', { meshes: P.flymesh });
  say('loading level and recording...');
  const [level, recJson] = await Promise.all([fetchJSON(P.level), fetchJSON(P.rec)]);
  // run-3 pass: resolve the run-3 'auto' parameters (runs 1-2 get their old values) before anything is built from them
  const R3 = resolveRun3(P, recJson);
  const rec = new Recording(recJson, { camTau: P.camtau, camEdge: P.look !== 'v1' || P.push > 0 || P.flyx !== null,
    causalDepth: P.causal > 0, clipSpikes: P.spikeclip === '1' });
  const run2 = isRun2(recJson);
  const B = level.block_mm;
  const wiring = wiringOf(recJson, P);
  const realRun = wiring === 'real' || wiring === 'scrambled';

  // ---- auto parameters (run-1 pass): pitch from how far the action leaves the walking line, then what follows it
  const cc0 = level.camera || {};
  const offLine = realRun && (rec.offLine.fly > 5 || rec.offLine.enemies > 5);
  const pitchDeg = P.pitch ?? (offLine ? 0 : (cc0.pitch_deg ?? 0));
  const flatView = Math.abs(pitchDeg) < 0.5;
  if (P.doffg === 'auto') P.doffg = flatView ? 0.15 : 0.5;
  if (P.cshadow === 'auto') P.cshadow = flatView ? 0 : 0.4;
  // which parts of the v2 look are on (all off for ?look=v1 unless a parameter turns one on)
  const POST = P.dof > 0 || P.haze > 0 || P.vig > 0 || P.glow > 0 || P.outline > 0;
  const CAM2 = P.look !== 'v1' || P.push > 0 || P.flyx !== null;

  say('loading models...');
  const [models, hdr] = await Promise.all([
    loadModels((d, n) => say(`loading models ${d}/${n}...`)),
    new RGBELoader().loadAsync(HDR_URL),
  ]);

  const scene = new THREE.Scene();
  scene.background = skyTexture();
  const pmrem = new THREE.PMREMGenerator(renderer);
  hdr.mapping = THREE.EquirectangularReflectionMapping;
  scene.environment = pmrem.fromEquirectangular(hdr).texture;
  scene.environmentIntensity = 0.9;
  hdr.dispose();
  pmrem.dispose();

  // sun from the upper left, slightly in front of the scene, so front faces are lit and shadows fall right/back
  const sunOffset = new THREE.Vector3(-34, 62, 48);
  const sun = new THREE.DirectionalLight('#fff0d8', 2.3);
  sun.castShadow = P.shadow > 0;
  const shadowHalf = 34;
  if (sun.castShadow) {
    sun.shadow.mapSize.set(P.shadow, P.shadow);
    const sc = sun.shadow.camera;
    sc.left = -shadowHalf; sc.right = shadowHalf; sc.top = shadowHalf; sc.bottom = -shadowHalf;
    sc.near = 1; sc.far = 260;
    sun.shadow.bias = -0.0004;
    sun.shadow.normalBias = 0.03;
  }
  scene.add(sun, sun.target);
  const hemi = new THREE.HemisphereLight('#d6ecff', '#7d9a4a', 0.35);
  scene.add(hemi);

  const introOn = P.intro > 0;
  const built = buildLevel(level, models, { sky: { horizon: new THREE.Color(SKY.horizon) }, pitch: (pitchDeg * Math.PI) / 180,
    groundExtra: introOn ? 6 : ((GR && GR.dress && GR.dress.groundExtra) || 0), highClouds: introOn });   // fix round 1: a take may deepen the soil (GR-4a's wide view)
  scene.add(built.world, built.background);
  // GR pass 2: the tour's set dressing (outer lawn, grass variation, scatter); its coins and enemies are posed in draw()
  const tourInfo = GR && GR.tour ? await buildTour(GR.tour, { level, B: level.block_mm, world: built.world, models }) : null;
  // run-2 pass B1: the moving sky stripes (our stimulus, sky_drift), at infinity behind the level
  const skyOn = P.sky === 'auto' ? !!rec.sky : P.sky !== '0' && P.sky !== 'false';
  const sky = skyOn ? new SkyStripes(W, H, { period: P.skyperiod, band: P.skyband, dark: P.skydark }) : null;
  if (sky) scene.add(sky.mesh);

  say('loading the fly...');
  const rimDefault = P.look === 'v1' && P.rim === 0.55 && P.rimtop === 0;
  const tongueOpts = { tongueTint: P.tonguetint, tongueSkin: P.tongueskin > 0 && P.tongue === 'mn9',
    labRoll: P.labroll, labOpen: P.labopen, labAsym: P.labasym, labPress: P.labpress, labHair: P.labhair > 0,
    tongueLook: P.tonguelook, meshes: P.flymesh, colours: P.flycol };
  const flyOpts = rimDefault ? { ...tongueOpts } : { rim: P.rim, rimColor: RIM[P.look] || RIM.v2,
    rimTop: P.rimtop, rimEyeColor: P.look === 'v1' ? '#ffb199' : '#ffb38f', ...tongueOpts };
  let fly;
  try {
    fly = P.fly === 'backup' ? await loadBackupFly(BACKUP_FLY_URL) : await loadNeuroMechFly('models/neuromechfly/fly_manifest.json', flyOpts);
  } catch (e) {
    console.warn('NeuroMechFly mesh failed, using the backup fly:', e);
    fly = await loadBackupFly(BACKUP_FLY_URL);
  }
  fly.setAxisOrder(rec.axisOrder);
  // body box in the fly's own frame, neutral pose, before it is placed: centre for the overlays, size for the cue
  // and the contact shadow (the replay sets the recorded pose every frame)
  fly.setPose({});
  const flyBox = fly.bodyBox();
  const flyCentreLocal = flyBox.getCenter(new THREE.Vector3());
  const flySize = flyBox.getSize(new THREE.Vector3());
  const flyRadius = 0.5 * Math.hypot(flySize.x, flySize.z);
  scene.add(fly.group);

  // the head centre in the fly's own frame (neutral pose, group at the origin): the close-up camera locks on it (F1)
  fly.group.position.set(0, 0, 0);
  fly.group.quaternion.identity();
  fly.group.updateMatrixWorld(true);
  const headLocal = typeof fly.headCentreWorld === 'function' ? fly.headCentreWorld(new THREE.Vector3()) : fly.headWorld(new THREE.Vector3());
  // F1 lock point (closelock): eye = the centre of the eye that faces the camera (the head rocks a few degrees as the fly
  // walks, so a lock on the head's centre still left the eye 0.31 mm off it moving 44-47 px per hold); head = the
  // head's centre. The coins at the mouth ride with the same point.
  let lockLocal = headLocal.clone(), lockName = 'head centre';
  if (P.closelock !== 'head' && fly.segMesh) {
    const eyeC = (name) => {
      const mesh = fly.segMesh[name];
      if (!mesh || !mesh.geometry) return null;
      if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
      return mesh.localToWorld(mesh.geometry.boundingBox.getCenter(new THREE.Vector3()));
    };
    const L = eyeC('l_eye'), R = eyeC('r_eye');
    const q0 = SIM_TO_THREE.clone().multiply(rec.sample(rec.t0).quat);
    const zL = L ? L.clone().applyQuaternion(q0).z : -Infinity, zR = R ? R.clone().applyQuaternion(q0).z : -Infinity;
    const e = zR >= zL ? R : L;
    if (e) { lockLocal = e; lockName = zR >= zL ? 'right eye centre' : 'left eye centre'; }
  }
  const restZ = rec.frames[0].root[2];                       // thorax height when standing (mm)
  const coinHolders = built.coins;
  const enemyHolders = built.enemies;
  let fx = null;
  const OVERLAY = 4;                                           // sparks, rings, hit pops (drawn after the blur)
  const occluderMats = [];
  if (POST) {
    // layers: 0 main pass, 1 fly body (mask, overlay depth), 2 the wings (drawn after the blur), 3 enemies and coins
    // (depth only in the wing pass, so they hide the wings: fix pass F2), 4 coin sparks, rings and hit pops
    fly.setFocusLayers();
    for (const id of Object.keys(coinHolders)) coinHolders[id].userData.sparks.traverse((o) => { if (o.isSprite) o.layers.set(OVERLAY); });
    for (const l of [sun, hemi]) { l.layers.enable(1); l.layers.enable(2); }
    const addOcc = (root) => root.traverse((o) => {
      if (!o.isMesh) return;
      o.layers.enable(3);
      for (const m of Array.isArray(o.material) ? o.material : [o.material]) if (!occluderMats.includes(m)) occluderMats.push(m);
    });
    for (const id of Object.keys(enemyHolders)) addOcc(enemyHolders[id]);
    for (const id of Object.keys(coinHolders)) addOcc(coinHolders[id].userData.inner);
    const dpr = renderer.getPixelRatio();
    fx = new FocusFX(renderer, Math.round(W * dpr), Math.round(H * dpr), {
      dof: P.dof, dofNear: P.dofnear, dofScale: P.dofscale, dofFg: P.doffg, haze: P.haze, hazeColor: SKY.horizon,
      vig: P.vig, glow: P.glow, outline: P.outline, msaa: P.msaa });
  }
  // GR pass 2: GR-6's pizza (ours, an illustration); its bonk ring is drawn after the blur (overlay layer)
  const gag = GR && GR.gag ? new PizzaGag(GR.gag, built.world, POST ? OVERLAY : 0) : null;
  const gagHead = new THREE.Vector3();
  const cshadow = P.cshadow > 0 ? contactShadowMesh(P.cshadow) : null;
  if (cshadow) scene.add(cshadow);

  // ---- coin moments: timeline from the recording, slow-motion warp, coin visuals (all off in look=v1)
  const moments = new Moments(rec, P);
  // run-3 pass: per moment, the facts the labels need (first sugar-switching part, mouthpart input, graze, restart)
  if (R3.on) for (const m of moments.list) m.facts = coinFacts(rec, m, P);
  const warp = new TimeWarp(rec, P.speed, P.slowmo, moments);
  const game = new Game(rec, level, moments, warp, P);
  const TONGUE = P.tongue === 'mn9' && fly.prob ? 'mn9' : P.tongue === 'v1' || (P.tongue === 'mn9' && !fly.prob) ? 'v1' : 'off';
  const coinFX = {};
  // run-3 pass (coinlook=drain): every coin is a gauge of our sugar-input clock (a coin without a moment keeps its gold)
  const drainMode = P.coinlook === 'drain';
  const drain = drainMode ? new CoinDrain(rec, P.drainlen) : null;
  if (P.coineat > 0 && drainMode) {
    for (const id of Object.keys(coinHolders)) {
      const c = rec.coinIds.indexOf(id);
      const m = moments.forCoin(id) || { id, c, T: Infinity, Tend: Infinity, licked: false, contact: false, pseudo: true };
      // fix pass (coinglass=frost, look M1): the drained part opaque, a used-up coin shrinks away (see = the run-3 pass)
      coinFX[id] = new CoinFX(coinHolders[id], m, moments, { look: 'drain', drain, ring: P.touchring > 0, layer: POST ? OVERLAY : 0,
        glass: P.coinglass, frostCol: P.frostcol, frostRough: P.frostrough, frostGlow: P.frostglow });
      coinFX[id].spawnT = game.placed[id] ?? null;
      coinFX[id].addTo(built.world);
    }
  } else if (P.coineat > 0) {
    for (const m of moments.list) {
      const h = coinHolders[m.id];
      if (!h) continue;
      coinFX[m.id] = new CoinFX(h, m, moments, { sparkles: P.sparkles, ring: P.touchring > 0, layer: POST ? OVERLAY : 0,
        eatArea: P.eatarea > 0, eatEdge: P.eatedge > 0, eatFrom: P.eatfrom, suck: P.suck, bites: P.bites, wobble: P.wobble });
      coinFX[m.id].spawnT = game.placed[m.id] ?? null;
      coinFX[m.id].addTo(built.world);
    }
  }
  // per moment, at the touch (the fly's recorded pose at T): the head centre (close-up focus); the coin's depth shift
  // (its centre coinz mm behind the head's midline from its first appearance, so the labellar pads show in front of
  // its face; a coin that is not licked then moves on back to coinback mm, so the fly walks past it); the head's
  // inverse pose (a licked coin stays with the head while the tongue is on it); where the tongue will touch the coin
  // (in the coin's model space) and where the head touches it (ring)
  const headM = new THREE.Matrix4();
  {
    const cw = new THREE.Vector3(), tw = new THREE.Vector3(), hw = new THREE.Vector3(), yAx = new THREE.Vector3();
    for (const m of moments.list) {
      const s = rec.sample(m.T);
      s2t(s.pos[0], s.pos[1], s.pos[2], fly.group.position);
      fly.group.quaternion.copy(SIM_TO_THREE).multiply(s.quat);
      fly.setPose(s.angles);
      fly.group.updateMatrixWorld(true);
      m.rootT = s.pos.slice();
      m.rootEnd = rec.sample(m.Tend).pos.slice();
      m.F = typeof fly.headCentreWorld === 'function' ? fly.headCentreWorld(new THREE.Vector3()) : fly.headWorld(new THREE.Vector3());
      const h = coinHolders[m.id], cf = coinFX[m.id];
      m.dz = 0; m.dzBack = 0;
      if (!h) continue;
      m.R = h.userData.spec.diameter * B / 2 * 0.999;
      if (P.coinride === 'fixed') {
        // run-3 pass: the coin stays where our level code put it (the sensor volume never moves), drawn coinpass mm
        // behind the head's midline at the touch so the fly is in front of it (depth only decides what is in front in
        // this orthographic side view); the ring flashes at the part that switched our input on
        const headZ = m.F.z;
        m.dz = headZ - P.coinpass - h.userData.base.z;
        m.coinPosT = h.userData.base.clone();
        m.coinPosT.z += m.dz;
        if (cf) {
          const ev = (rec.rec.events || []).find((e) => e.type === 'coin_touch' && e.id === m.id);
          const tars = ev && Array.isArray(ev.geoms) ? ev.geoms.find((g) => /tarsus/.test(g)) : null;
          let part = null, name = 'head';
          if (m.facts && m.facts.firstPart === 'foot' && tars && fly.segMesh && fly.segMesh[tars]) { part = fly.segMesh[tars]; name = tars; }
          else if (fly.segMesh && fly.segMesh['c_haustellum']) { part = fly.segMesh['c_haustellum']; name = 'c_haustellum'; }
          if (part) {
            if (!part.geometry.boundingBox) part.geometry.computeBoundingBox();
            part.localToWorld(cf.touchPoint.copy(part.geometry.boundingBox.getCenter(new THREE.Vector3())));
          } else fly.headWorld(cf.touchPoint);
          m.touchPart = name;
        }
        continue;
      }
      if (fly.nodes && fly.nodes['c_head']) {
        const head = fly.nodes['c_head'];
        head.updateWorldMatrix(true, false);
        yAx.setFromMatrixColumn(head.matrixWorld, 1).normalize();          // the head's left (+y), in three.js axes
        const yHead = fly.toHead(h.userData.base, new THREE.Vector3()).y;
        if (Math.abs(yAx.z) > 0.3) {
          if (cf) m.dz = (P.coinz - yHead) / yAx.z;
          if (cf && !m.licked) m.dzBack = (Math.max(P.coinback, P.coinz) - P.coinz) / yAx.z;
        }
        m.headInv = head.matrixWorld.clone().invert();
      }
      if (cf && fly.prob) {
        h.position.copy(h.userData.base);
        h.position.z += m.dz;
        h.quaternion.identity();
        h.scale.setScalar(1);
        h.userData.inner.rotation.set(0, 0, 0);
        h.updateMatrixWorld(true);
        m.coinPosT = h.position.clone();
        const ch = fly.toHead(h.position, new THREE.Vector3());
        const ct = fly.coinContact({ x: ch.x, z: ch.z }, m.R, P.reach) || fly.restReach(P.reach);
        fly.nodes['c_head'].localToWorld(cw.set(ct.x, 0, ct.z));
        const local = h.userData.inner.worldToLocal(cw.clone());
        fly.headWorld(hw);
        tw.copy(hw).sub(h.position).setLength(m.R).add(h.position);
        cf.setContact(local, tw);
        cf.touchRel = tw.clone().sub(m.coinPosT);
        m.contactWorld = cw.clone();
        m.contactHead = { x: ct.x, z: ct.z, on: !!ct.on };
      } else if (cf) {
        m.coinPosT = h.userData.base.clone();
        m.coinPosT.z += m.dz;
        cf.touchPoint.copy(m.coinPosT);
      }
    }
    fly.setPose({});
  }
  const lab = moments.list.map((m) => ({ uT: warp.videoAt(m.T), uMove: m.tMove === null ? null : warp.videoAt(m.tMove),
    uOut: warp.videoAt(m.tOut) }));
  const MOMENT_HUD = P.closeup > 0 || P.coinlabels > 0 || P.mn9hl > 0 || warp.active;   // look=v1: the HUD as before

  // ---- recorded hits: where the enemy touched the fly (head or thorax), and where the enemy's centre was; dodged
  // enemies' pops (fix pass F2): where the enemy is when its dodge is counted
  let hitFX = null;
  const dodgePops = [];
  if (game.dodgePopOn) {
    for (const e of game.enemies) {
      if (e.dodgeT === null) continue;
      const ei = rec.enemyIds.indexOf(e.id), en = rec.sample(e.dodgeT).enemies[ei];
      if (en) dodgePops.push({ t: e.dodgeT, at: s2t(en.x, en.y, en.z + 3.6), size: 5, enemy: e.id });
    }
  }
  if ((P.hitfx > 0 && game.hits.length) || dodgePops.length) {
    const hs = [];
    const gc = new THREE.Vector3();
    for (const h of P.hitfx > 0 ? game.hits : []) {
      const s = rec.sample(h.t);
      s2t(s.pos[0], s.pos[1], s.pos[2], fly.group.position);
      fly.group.quaternion.copy(SIM_TO_THREE).multiply(s.quat);
      fly.setPose(s.angles);
      fly.group.updateMatrixWorld(true);
      const thorax = /thorax/.test(h.geom);
      if (!thorax && typeof fly.headCentreWorld === 'function') fly.headCentreWorld(gc);
      else fly.group.getWorldPosition(gc);
      const ei = rec.enemyIds.indexOf(h.enemy), e = s.enemies[ei];
      const spec = (level.enemies || []).find((x) => x.id === h.enemy) || {};
      const eR = spec.bounding_sphere?.radius_mm ?? 0.5 * (spec.height || 4) * B;
      const eH = spec.bounding_sphere?.centre_height_mm ?? eR;
      const ec = e ? s2t(e.x, e.y, e.z + eH, new THREE.Vector3()) : gc.clone();
      const at = gc.clone().add(ec.clone().sub(gc).setLength(thorax ? 0.45 : 0.32));
      hs.push({ t: h.t, at, enemyCentre: ec, enemyR: eR });
    }
    fly.setPose({});
    hitFX = new HitFX(hs, POST ? OVERLAY : 0, dodgePops, game.popDodge);
    hitFX.addTo(built.world);
  }

  // ---- camera: orthographic side view, ground line at a fixed screen height, follows the fly
  const cc = level.camera || {};
  const groundFrac = P.ground ?? cc.ground_line_from_bottom ?? 0.2;
  const anchorH = Math.max(0, restZ + flyCentreLocal.z);       // the fly's body centre above the ground (mm)
  // jumps: a real run's escape jump moves the fly about 20-25 mm back in 80 ms, two thirds of the frame, so the camera
  // pulls out around it (pulljump) and the enemy crossing the spot it left stays in view; else the 8% push-in
  const pullJumps = realRun && P.pulljump > 0 && rec.eventTimes('jump_start').length > 0;
  const pushMax = 1 + Math.max(pullJumps ? 0 : P.pushjump, game.hits.length ? P.pushhit : 0) * P.push;
  const auto = P.blocks === 'auto' ? autoBlocks(level, B, H / W, groundFrac, anchorH, pushMax) : null;
  const blocksN = auto ? auto.W : (P.blocks ?? cc.view_width_blocks ?? 14);
  const viewW = blocksN * B;
  const viewH = (viewW * H) / W;
  const pitch = (pitchDeg * Math.PI) / 180;
  const lead = (cc.lead ?? 0.12) * viewW;
  const xMin = (level.bounds?.x_min ?? 0) * B + viewW / 2;
  const xMax = (level.bounds?.x_max ?? 40) * B - viewW / 2;
  // GR: let, so a take's perspective path camera (camera.mode = 'path') can stand in for the side camera
  let camera = new THREE.OrthographicCamera(-viewW / 2, viewW / 2, viewH / 2, -viewH / 2, 1, 1200);
  const up = new THREE.Vector3(0, Math.cos(pitch), -Math.sin(pitch));
  const back = new THREE.Vector3(0, Math.sin(pitch), Math.cos(pitch));
  const target = new THREE.Vector3();
  const lightDir = sunOffset.clone().normalize();
  const lx = new THREE.Vector3(0, 1, 0).cross(lightDir).normalize();
  const ly = lightDir.clone().cross(lx);
  const texel = (2 * shadowHalf) / Math.max(1, P.shadow);

  let shadowF = 1;
  function snapShadow(cx, f = 1) {
    // shadow frustum follows the view, snapped to whole shadow texels (no edge crawl while scrolling); in the coin
    // close-up it shrinks by f, so the head's shadow on the tongue gets finer texels
    if (sun.castShadow && f !== shadowF) {
      const sc = sun.shadow.camera, hh = shadowHalf / f;
      sc.left = -hh; sc.right = hh; sc.top = hh; sc.bottom = -hh;
      sc.updateProjectionMatrix();
      shadowF = f;
    }
    // GR: the PCSS penumbra scale for this frustum (the sun's apparent radius P.pcss degrees); finer texels need less
    // bias, so the bias shrinks with the frustum (a leg tip's shadow stays on the tip)
    if (sun.castShadow && P.pcss > 0) {
      sun.shadow.radius = pcssK(P.pcss, 2 * shadowHalf / f, sun.shadow.camera.near, sun.shadow.camera.far);
      sun.shadow.bias = -0.0004 / Math.max(1, f);
      sun.shadow.normalBias = 0.03 / Math.max(1, f);
    }
    const tx = f === 1 ? texel : texel / f;
    const t = new THREE.Vector3(cx + 4 / f, 0, 0);
    const a = Math.round(t.dot(lx) / tx) * tx, b = Math.round(t.dot(ly) / tx) * tx, c = t.dot(lightDir);
    const ts = lx.clone().multiplyScalar(a).addScaledVector(ly, b).addScaledVector(lightDir, c);
    sun.target.position.copy(ts);
    sun.position.copy(ts).addScaledVector(sunOffset, 1.6);
    sun.target.updateMatrixWorld();
  }

  // v1 camera (unchanged)
  function placeCamera(flyCamX) {
    const cx = clamp(flyCamX + lead, xMin, Math.max(xMin, xMax));
    target.set(cx, 0, 0).addScaledVector(up, viewH * (0.5 - groundFrac));
    camera.position.copy(target).addScaledVector(back, 500);
    camera.lookAt(target);
    camera.updateMatrixWorld();
    snapShadow(cx);
    return cx;
  }

  // v2 camera (js/camera.js, pure functions of sim time): the fly at flyX from the left; gentle push-ins around the
  // recording's events zoom about the fly's resting centre; real runs pull out around each jump, with a causal follow
  // there (F9); the coin close-up locks on the head (F1)
  const flyX = P.flyx ?? 0.5 - (cc.lead ?? 0.12);
  const zoomClose = (viewH * P.closehead) / ((fly.headInfo && fly.headInfo.height) || 0.68);
  // the enemy's half width on screen (mm): its model's box, as level.js scales it (+0.3 mm for the walk's sway)
  let enemyHalfW = 5.3;
  {
    const h0 = Object.values(enemyHolders)[0];
    if (h0) {
      const bb = new THREE.Box3();
      h0.traverse((o) => { if (o.isMesh && o.geometry) { if (!o.geometry.boundingBox) o.geometry.computeBoundingBox(); bb.union(o.geometry.boundingBox); } });
      const sc = h0.children[0] ? h0.children[0].scale.x : 1;
      if (!bb.isEmpty() && sc > 0) enemyHalfW = 0.5 * Math.max(bb.max.x - bb.min.x, bb.max.z - bb.min.z) * sc + 0.3;
    }
  }
  const camPath = new CameraPath({ rec, game, P, level, B, viewW, viewH, W, H, flyX, groundFrac, anchorH, pitch, zoomClose,
    realRun, pullJumps, camEdge: CAM2, camera2: CAM2, headLocal: [lockLocal.x, lockLocal.y, lockLocal.z],
    flyHalfW: 0.5 * flySize.x + 0.3, enemyHalfW });
  const pushes = camPath.pushes;
  // ---- GR pass: the keyframed close camera (spec.camera.keys over the take's video time u). Each key puts a target
  // point at screen fractions (fx from the left, fy from the top) with a view width wb (blocks); between keys the
  // values ease (log space for the width). Targets: 'fly' = the body centre on a zero-phase smoothed track at its resting
  // height (no gait bob), 'head' = the eye the close-ups lock on (lightly smoothed), 'world' = a fixed point [x, h] mm.
  // Mixed targets blend with the same eased weight, so a push from the body to the face lands on the face.
  let grCam = null;
  if (GR && GR.camera && GR.camera.keys && GR.camera.keys.length) {
    const tauF = GR.camera.tau ?? 0.12, tauH = GR.camera.headTau ?? 0.03;
    const xs = Float64Array.from(rec.frames, (f) => f.root[0] + flyCentreLocal.x);
    const zs = Float64Array.from(rec.frames, (f) => -f.root[1]);
    // fix round 1: camera.causal = a forward-only (lagging) follow of the fly, so a leap carries the fly across the frame
    // before the camera catches up (the zero-phase follow starts moving before the leap); causalTau (sim s)
    const fwdS = (raw, dt, tau) => {
      const out = new Float64Array(raw.length), al = 1 - Math.exp(-dt / Math.max(1e-6, tau));
      out[0] = raw[0];
      for (let i = 1; i < raw.length; i++) out[i] = out[i - 1] + al * (raw[i] - out[i - 1]);
      return out;
    };
    const causalF = !!GR.camera.causal;
    const fxT = causalF ? fwdS(xs, rec.dt, GR.camera.causalTau ?? tauF) : smoothZP(xs, rec.dt, tauF);
    const fzT = causalF ? fwdS(zs, rec.dt, GR.camera.causalTau ?? tauF) : smoothZP(zs, rec.dt, tauF);
    const hT = [0, 1, 2].map((i) => smoothZP(camPath.head[i], rec.dt, tauH));
    const cP = Math.cos(pitch), sP = Math.sin(pitch);
    const keys = GR.camera.keys.map((k) => ({ ...k }));
    const targetAt = (k, t) => {
      if (k.target === 'head') {
        const x = sampleGrid(hT[0], rec.t0, rec.dt, t), y = sampleGrid(hT[1], rec.t0, rec.dt, t), z = sampleGrid(hT[2], rec.t0, rec.dt, t);
        return { x: x + (k.dx || 0), h: y * cP - z * sP + (k.dh || 0) };
      }
      if (k.target === 'world') return { x: k.x, h: k.h };
      const x = sampleGrid(fxT, rec.t0, rec.dt, t), z = sampleGrid(fzT, rec.t0, rec.dt, t);
      return { x: x + (k.dx || 0), h: anchorH * cP - z * sP + (k.dh || 0) };
    };
    grCam = {
      keys,
      frame(u, t) {
        const { a, b, w } = keyPair(keys, u);
        const wb = mixField(a, b, 'wb', w, true, 6);
        const vw = wb * B, vh = (vw * H) / W;
        const fx = mixField(a, b, 'fx', w, false, 0.4), fy = mixField(a, b, 'fy', w, false, 0.55);
        const ta = targetAt(a, t), tb = a === b ? ta : targetAt(b, t);
        const tx = ta.x + (tb.x - ta.x) * w, th = ta.h + (tb.h - ta.h) * w;
        const cx = tx + (0.5 - fx) * vw;
        const cy = th + (fy - 0.5) * vh;                     // the target sits fy of the height below the frame top
        const zoom = viewW / vw;
        const sf = Math.max(1, Math.min(P.grshadowmax, (10 * B) / vw));
        return { cx, cy, vw, vh, zoom, sf, wb, cw: 0, mom: null, F: null };
      },
    };
  }
  // GR: depth of field by view width, spec.camera.dof = [[wb, max blur px, sharp half-width mm, scale mm], ...]
  const grDofKeys = GR && GR.camera && GR.camera.dof ? GR.camera.dof.slice().sort((p, q) => p[0] - q[0]) : null;
  const grDof = grDofKeys ? (wb) => {
    const k = grDofKeys;
    if (wb <= k[0][0]) return k[0].slice(1);
    for (let i = 0; i < k.length - 1; i++) {
      if (wb <= k[i + 1][0]) {
        const x = (Math.log(wb) - Math.log(k[i][0])) / (Math.log(k[i + 1][0]) - Math.log(k[i][0]));
        return [1, 2, 3].map((j) => k[i][j] + (k[i + 1][j] - k[i][j]) * x);
      }
    }
    return k[k.length - 1].slice(1);
  } : null;
  // GR: the brain glow (models/malecns: MaleCNS v1.0 neuropil shells, CC BY 4.0)
  const brain = GR && GR.brain ? await loadBrain(GR.brain.url || 'models/malecns/outline_shells_all_parts.glb', GR.brain) : null;
  // GR: the scripted perspective path (camera.mode = 'path', js/pathcam.js) for tours (GR-4); look targets 'fly' (the
  // body centre on its smoothed track) and 'head' (the eye the close-ups lock on)
  let pathCam = null, pathParallaxX = 0;
  if (GR && GR.camera && GR.camera.mode === 'path') {
    pathCam = new PathCamera(GR.camera, W / H, (name, t) => {
      if (name === 'head') { const h = camPath.headAt(t); return new THREE.Vector3(h.x, h.y, h.z); }
      const s0 = rec.sample(t);
      return s2t(s0.pos[0] + flyCentreLocal.x, s0.pos[1], s0.pos[2] + flyCentreLocal.z, new THREE.Vector3());
    });
    camera = pathCam.camera;
    pathParallaxX = pathCam.frame(0, GR.time ? new TimeMap(GR.time, GR.dur).sim(0) : (P.start || rec.t0)).look.x;
  }
  if (brain && GR.brain.xray !== false) {
    // the head capsule and eyes turn to dark glass while it glows; the clones join the depth-only overlay pass
    const xm = brain.xray(fly);
    const orig = fly.bodyMaterials.bind(fly);
    fly.bodyMaterials = () => [...orig(), ...xm];
  }
  // T1: each coin close-up framed so the coin's top stays coinmargin px inside the frame (the eye lock is kept); the coin
  // rides with the lock point while the close-up holds, so its top's height above the lock point is the one at the touch
  {
    const cP = Math.cos(pitch), sP = Math.sin(pitch), LT = new THREE.Vector3(), Ln = new THREE.Vector3(), Lc = new THREE.Vector3();
    const up = (v) => v.y * cP - v.z * sP;
    for (const m of moments.list) {
      m.closeFit = null;
      if (!m.coinPosT || !m.R) continue;
      camPath.headAt(m.T, LT);
      const dTop = up(m.coinPosT) + m.R - up(LT);
      // the coin's top (screen up, mm) at sim time t, as draw() places it (an upper bound: the eating and the bob only
      // lower it); null once a licked coin is gone
      const coinTop = (t) => {
        if (m.licked && t > m.Tend) return null;
        const k = m.licked ? 1 : clamp((Math.min(t, m.Tend) - m.T) / 0.02, 0, 1);
        camPath.headAt(m.licked ? t : Math.min(t, m.Tend), Ln);
        return up(m.coinPosT) + m.R + k * (up(Ln) - up(LT));
      };
      // the smallest margin (px) between the coin's top and the frame top over the whole close-up, for a framing
      const check = (zoom, cy) => {
        let worst = Infinity;
        for (let t = m.T; t <= m.tOut + P.closeout; t += 0.002) {
          const w = moments.close(m, t);
          if (!(w > 0)) continue;
          const top = coinTop(t);
          if (top === null) continue;
          camPath.headAt(t, Lc);
          const fr = camPath.frame(t, rec.sample(t), { w, F: Lc, zoom, y: cy });
          worst = Math.min(worst, ((fr.cy + fr.vh / 2 - top) / fr.vh) * H);
        }
        return worst;
      };
      if (P.closefit === 'whole') {
        // run-3 pass: the whole coin in the close-up (its top cointop px under the frame top, the ground under it
        // groundmargin px above the frame bottom), from the coin's fixed place and the lock point's track over the
        // close-up (the fly walks or stands in it)
        if (!m.close) continue;
        // causal: from the lock point at the touch only, with fitslack mm of room for the head's bob and drift during
        // the close-up (the coin is fixed; the eye moved -0.24 to +0.21 mm in level run 3's close-ups); nothing after
        // the touch decides the framing (the run-2 coin fit used the coin's whole track)
        const cTop = up(m.coinPosT) + m.R, gUp = -m.coinPosT.z * sP;
        const slack = Number.isFinite(P.fitslack) ? P.fitslack : 0.25;
        const dT = cTop - up(LT) + slack, dB = up(LT) - gUp + slack;
        const mT = P.cointop, mB = P.groundmargin;
        const checkW = (zoom, cy) => {
          let worst = Infinity;
          for (let t = m.T; t <= m.tOut + P.closeout; t += 0.002) {
            const w = moments.close(m, t);
            if (!(w > 0.999)) continue;                       // the hold (the eases blend toward the follow framing)
            camPath.headAt(t, Lc);
            const fr = camPath.frame(t, rec.sample(t), { w, F: Lc, zoom, y: cy });
            const pxmm = H / fr.vh;
            worst = Math.min(worst, (fr.cy + fr.vh / 2 - cTop) * pxmm - (mT * H) / 1080, (gUp - (fr.cy - fr.vh / 2)) * pxmm - (mB * H) / 1080);
          }
          return worst;
        };
        m.closeFit = camPath.fitWhole(dT, dB, null);
        // for the checks only (never used for drawing): the worst margin deficit over the actual close-up (>= 0 = held)
        m.closeFit.qaWorstPx = +checkW(m.closeFit.zoom, m.closeFit.closey).toFixed(1);
        continue;
      }
      m.closeFit = camPath.fitClose(dTop, P.coinfit > 0 && P.coinride !== 'pose' ? check : null);
    }
  }
  // the on-screen width factor of a popping enemy (as level.js updateEnemy scales it)
  const popScale = (pop) => {
    if (!pop) return 1;
    if (pop.kind === 'dodge') return pop.p < 0.22 ? 1.05 : Math.pow(Math.max(0, 1 - (pop.p - 0.22) / 0.78), 1.7);
    if (pop.p < 0.3) return 1.16;
    const k = (pop.p - 0.3) / 0.7;
    return 1.16 * Math.pow(Math.max(0, 1 - k), 2) * (1 + 1.5 * k);
  };
  // the frame at sim time s.t: the follow framing, the coin close-up on the head (F1; T1 fit), the intro blend
  const focusTmp = new THREE.Vector3();
  function camFrame(s, intro = null) {
    const mom = moments.at(s.t);
    const cw = mom && P.closeup > 0 && mom.F ? moments.close(mom, s.t) : 0;
    const F = cw > 0 ? camPath.headAt(s.t, focusTmp) : null;
    const fit = cw > 0 && mom.closeFit ? mom.closeFit : null;
    const fr = camPath.frame(s.t, s, cw > 0 ? { w: cw, F, zoom: fit ? fit.zoom : undefined, y: fit ? fit.closey : undefined } : null, intro);
    fr.cw = cw; fr.mom = mom; fr.F = F;
    return fr;
  }
  // F7: when each enemy is on screen (sim times) in the camera as it is now
  const enemyWindows = () => {
    const win = {};
    for (const e of game.enemies) {
      if (e.start === null) continue;
      const ei = rec.enemyIds.indexOf(e.id);
      const eH = ((level.enemies || []).find((x) => x.id === e.id)?.height ?? 4) * B;
      const tEnd = Math.min(rec.t1, game.popEnd(e.id) ?? e.gone ?? rec.t1);
      let enter = null, exit = null;
      for (let t = e.start; t <= tEnd + 1e-9; t += rec.dt / 2) {
        const s = rec.sample(t), en = s.enemies[ei];
        if (!en || en.state === 2) continue;
        const pop = game.enemyPop(e.id, t);
        if (pop && pop.p >= 1) continue;
        const fr = camFrame(s), half = enemyHalfW * popScale(pop);
        if (en.x + half > fr.cx - fr.vw / 2 && en.x - half < fr.cx + fr.vw / 2 && eH > fr.cy - fr.vh / 2 && 0 < fr.cy + fr.vh / 2) {
          if (enter === null) enter = t;
          exit = t;
        }
      }
      win[e.id] = { enter, exit };
    }
    return win;
  };
  // T5 (pullstart=entry): one pull-out per enemy from its frame entry in the camera without these pull-outs, or from its
  // escape spike if that is earlier; the same rule in real and scrambled runs (nothing keyed to a future spike)
  let entryWin0 = null;
  if (realRun && CAM2 && camPath.entryPulls) {
    entryWin0 = enemyWindows();
    camPath.setEnemyPulls(game.enemies.filter((e) => e.start !== null).map((e) => {
      const J = camPath.jumps.find((x) => x.enemy === e.id) || null;
      const w = entryWin0[e.id] || {};
      return { enemy: e.id, enter: w.enter ?? null, ts: J ? J.ts : null, J,
        gone: game.popEnd(e.id) ?? (Number.isFinite(w.exit) ? w.exit : e.gone) };
    }));
  }
  // F9: each jump's pan and pull-out, fitted so the fly's leap and the incoming enemy stay in frame
  camPath.fitJumps((J, t) => {
    const e = rec.sample(t).enemies[rec.enemyIds.indexOf(J.enemy)];
    if (!e || e.state === 2) return null;
    const pop = game.enemyPop(J.enemy, t);
    if (pop && pop.p >= 1) return null;
    return { x: e.x, half: enemyHalfW * popScale(pop), on: true };
  }, (J) => game.popEnd(J.enemy) ?? J.land + 0.3, (J) => (entryWin0 && entryWin0[J.enemy] && Number.isFinite(entryWin0[J.enemy].enter) ? entryWin0[J.enemy].enter : J.ts));

  // F10: the floating block row. frame = drawn where it fits the normal framing (its top rowmargin under the frame top
  // at the tightest push-in; set rowy mm behind the walking line), only when the eye is not the brain's input; when the
  // eye IS the brain's input the scenery is never moved (drawn where the level puts it)
  const eyeInput = eyeIsBrainInput(recJson);
  // run-2 pass: level run 2's eyes are the brain's input, but its optics never drew the blocks ("coins, blocks and
  // scenery not drawn"), so the row is decoration there too and may sit where it fits the framing (in its pull-outs it
  // was cut by the frame top, behind the labels and the score)
  const eyeDrewBlocks = eyeInput && !/blocks[^.]*not drawn|not drawn[^.]*blocks/i.test(String((recJson.eye && recJson.eye.what) || ''));
  let rowMode = P.blockrow === 'auto' ? (eyeDrewBlocks ? '1' : 'frame') : String(P.blockrow);
  if (eyeDrewBlocks && rowMode === 'frame') rowMode = '1';
  if (rowMode === 'hide') rowMode = auto && auto.mode === 'above' && pullJumps ? '0' : '1';
  const rowInfo = { mode: rowMode, moved: false };
  if (rowMode === '0') for (const g of built.blockGroups || []) g.visible = false;
  else if (rowMode === 'frame' && (level.blocks || []).length) {
    const jumpPush = rec.eventTimes('jump_start').length && !pullJumps ? P.pushjump : 0;
    const zFit = 1 + P.push * Math.max(P.pushhit, jumpPush);
    const rowBot = Math.min(...level.blocks.map((b) => b.z)) * B + 0.0125 * B;
    const rowTop = Math.max(...level.blocks.map((b) => b.z + 1)) * B - 0.0125 * B;
    // T6 (rowclear=labels): the row's top under the label stack (4 rows: 11.1 rem from the top) + rowgap px at the
    // tightest push-in, so the label pills never sit over the "?" row; top = the fix pass (rowmargin under the frame top)
    const rem = (16 * (P.uiscale > 0 ? P.uiscale : H / 1080));
    const clearMM = P.rowclear === 'labels' ? ((11.1 * rem + P.rowgap) / H) * (viewH / zFit) : P.rowmargin;
    const topAt = camPath.frameTop(zFit) - Math.max(P.rowmargin, clearMM);
    Object.assign(rowInfo, { zFit, frameTopAtZFit: +camPath.frameTop(zFit).toFixed(3), levelBottom: +rowBot.toFixed(3), levelTop: +rowTop.toFixed(3) });
    if (rowTop > topAt) {
      const dz = topAt - rowTop;
      for (const g of built.blockGroups || []) g.position.set(0, dz, -P.rowy);
      Object.assign(rowInfo, { moved: true, bottom: +(rowBot + dz).toFixed(3), top: +(rowTop + dz).toFixed(3), behindMM: P.rowy });
    }
  }
  // fix1 (look check M1, rowjumpgap=1): leave out the blocks whose screen box meets a recorded leap (js/rowgap.js), as the
  // row is placed now; decided once per run (static scenery). rowjumpgap=0 = the whole row (the run-2 pass)
  const gapInfo = { rowjumpgap: P.rowjumpgap, pad: P.rowjumppad, left: [] };
  if (P.rowjumpgap > 0 && rowMode !== '0' && (level.blocks || []).length && game.jumps.length) {
    const g0 = (built.blockGroups || [])[0];
    gapInfo.left = leapGapBlocks({ level, B, rec, jumps: game.jumps.map((j) => ({ ts: Math.min(j.ts ?? j.t, j.t), land: j.land })),
      boxMin: flyBox.min, boxMax: flyBox.max, pad: P.rowjumppad, pitch, offset: g0 ? g0.position.clone() : new THREE.Vector3() });
    gapInfo.hidden = hideBlockInstances(built.blockGroups || [], level, gapInfo.left.map((b) => b.i));
  }
  // GR: set dressing for one take (spec.dress.blockrow = {dx, dy, dz} mm in three.js axes: x along the level, y up, z
  // toward the camera; visible). The "?" / brick row is scenery: not physical, and not drawn in run 2's or run 3's eye
  // input, so a take may move it where its frame needs it (the replays already move it: blockrow=frame)
  if (GR && GR.dress && GR.dress.blockrow) {
    const d = GR.dress.blockrow;
    for (const g of built.blockGroups || []) { g.visible = d.visible !== false; g.position.set(d.dx || 0, d.dy || 0, d.dz || 0); }
    rowInfo.gr = d;
  }
  // GR: the flagpole (pole, flag and brick base; scenery: the finish is a position test in the sim, not an object) moved
  // in depth for a take (spec.dress.flagpole = {dz} mm, negative = behind the walking line), so a fly walking past its
  // base stays the sharp subject and the base reads as soft scenery behind it
  if (GR && GR.dress && GR.dress.flagpole) {
    const fp = built.world.getObjectByName('flagpole');
    if (fp) { fp.position.x += GR.dress.flagpole.dx || 0; fp.position.z += GR.dress.flagpole.dz || 0; }
  }

  function placeCamera2(fr) {
    const { cx, cy, vw, vh, sf } = fr;
    camera.left = -vw / 2; camera.right = vw / 2; camera.top = vh / 2; camera.bottom = -vh / 2;
    camera.updateProjectionMatrix();
    target.set(cx, 0, 0).addScaledVector(up, cy);
    camera.position.copy(target).addScaledVector(back, 500);
    camera.lookAt(target);
    camera.updateMatrixWorld();
    snapShadow(cx, sf);
    return { cx, zoom: fr.zoom, pxPerMM: H / vh };
  }

  // F7: when each enemy is on screen (sim times, from the final camera); its labels start at the frame entry
  if (realRun && CAM2) game.setEnemyWindows(enemyWindows());

  // eye-view panel: auto = only when the recording's eye columns are the brain's input (run 1: no)
  const eyeData = recJson.eye && recJson.eye.columns && recJson.eye.frames ? recJson.eye : null;
  const eyeShow = P.inset === 'auto' ? eyeInput : !!P.inset;
  const eyeHonest = !!eyeData;
  const eyeFrames = new Map();
  const eyeFrameAt = (t) => {
    if (!eyeData) return null;
    const k = clamp(Math.round((t - (eyeData.t0 || 0)) / (eyeData.dt || 1 / 60)), 0, (eyeData.frames.length || 1) - 1);
    if (!eyeFrames.has(k)) {
      const b = atob(eyeData.frames[k]), a = new Uint8Array(b.length);
      for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i);
      eyeFrames.set(k, a);
    }
    return eyeFrames.get(k);
  };
  // run-2 pass: raster rows, walking chip, stripes chip
  // (run 1's recordings list DNg100 too, silent: its walking was our program, so its rows stay run 1's)
  const rasterSet = P.raster === 'auto' ? (run2 ? 'run2' : 'run1') : P.raster;
  const walkOn = P.walkchip === 'auto' ? rec.hasWalk : P.walkchip === '1';
  const walkChip = walkOn ? new WalkChip(rec, P, warp) : null;     // fix1: walkclock=video counts in video time (warp)
  // run-3 pass: arm F's walking chip is fixed (walkchip=always: our walking program is always on there)
  const walkAlways = P.walkchip === 'always';
  const hud = new Hud(rec, P, { wiring, game, eyeShow, eyeHonest, eyeInput, eyeData: eyeData ? eyeData.columns : null,
    run2: game.run2, run3: game.run3, arm: R3.arm, rasterSet, walkChip, walkAlways, skyChip: !!sky && P.skychip > 0 });
  // run-3 pass (contacts=1): which part touches a coin (the frames' "contact" and "taste"), one callout at a time; fix pass
  // (coclock=video, labels M2): its hold counts in video time; coantenna=first: the antenna's callout only before the coin's
  // first sugar input
  const contactCallouts = P.contacts === '1' ? new ContactCallouts(rec, (level.coins || []).map((c) => ({ id: c.id,
    c: rec.coinIds.indexOf(c.id), x: c.x * B, placed: game.placed[c.id] ?? null })),
  { hold: P.cohold, confirm: P.coconfirm, V: (tt) => warp.videoAt(tt), headX: headLocal.x, clock: P.coclock, speed: P.speed, antenna: P.coantenna }) : null;
  hud.resize();
  const cueOn = !introOn && (P.cue === 'auto' ? !!recJson.synthetic : !!P.cue);

  // ---- intro (establishing shot, intro=1): wide on the whole level while the run waits at its start (introhold video
  // seconds), then the camera eases into the normal framing as the run starts (introease; the sim speed ramps from 0 to
  // the base speed), with a thin ring and "the fly" on the fly; the HUD fades in with the ease
  const tStart = P.start || rec.t0;
  const iH = Math.max(0, P.introhold), iE = Math.max(0.2, P.introease);
  const introLen = introOn ? iH + iE : 0;
  const introRun = introOn && P.introrun > 0;
  // T3: the wide shot is introwide mm wider on the right and its hold pushes in about the frame centre (intropush=centre)
  const xa = (level.bounds?.x_min ?? 0) * B + 2, xb = (level.bounds?.x_max ?? 48) * B + 2 + (P.intropush === 'centre' ? Math.max(0, P.introwide) : 0);
  const wideVW = xb - xa, wideVH = (wideVW * H) / W, wideG = 0.22;
  const wide = { cx: 0.5 * (xa + xb), cy: wideVH * (0.5 - wideG), vw: wideVW, vh: wideVH };
  const pushAmt = Math.max(0, P.intropushamt);
  const wideEnd = camPath.wideHold(wide, pushAmt);                  // the wide frame at the end of the hold
  // introrun=1 (run 2): the run plays at the base speed through the hold and the ease; else it waits at its start and
  // the speed ramps up in the ease
  const introSimEnd = introRun ? tStart + P.speed * introLen : tStart + P.speed * iE * 0.5;   // sim time at the ease end
  const introSim = (u) => {
    if (introRun) return tStart + P.speed * u;
    if (u < iH) return tStart;
    const x = clamp((u - iH) / iE, 0, 1);
    return tStart + P.speed * iE * (x * x * x - 0.5 * x * x * x * x);   // integral of the speed ramp (smoothstep)
  };
  const introState = (u) => {
    if (!introOn || u >= introLen) return null;
    const x = clamp((u - iH) / iE, 0, 1);
    let w, wd;
    if (P.intropush === 'centre') {
      // the hold: the wide frame pushed in about its centre by up to intropushamt (w = 1); the ease from there
      wd = u < iH ? camPath.wideHold(wide, pushAmt * smoothstep(0, 1, u / Math.max(1e-6, iH))) : wideEnd;
      w = u < iH ? 1 : 1 - smoother((u - iH) / iE);
    } else {
      // the fix pass: a 3-4% push-in toward the fly over the hold, then the ease
      wd = wide;
      w = u < iH ? 1 - 0.035 * smoothstep(0, 1, u / Math.max(1e-6, iH)) : 0.965 * (1 - smoother((u - iH) / iE));
    }
    const speed = introRun ? P.speed : u < iH ? 0 : P.speed * x * x * (3 - 2 * x);
    // fix1 (labels check M2, introtag=1 with introrun=1): the recorded run already plays in the hold, so the run tag and
    // the walking chip are on from frame 0 and the rest of the HUD (label slots, raster, eye view, score, time chip) is
    // in by introlabels video s (fixed times, not keyed to any event); introtag=0 = all of it fades in with the ease
    const early = introRun && P.introtag > 0;
    const uL = Math.max(0.6, P.introlabels);
    return { w, wide: wd, speed, hud: early ? smoothstep(uL - 0.6, uL, u) : smoothstep(iH, iH + 0.6 * iE, u), tag: early ? 1 : null,
      ring: P.introring > 0 ? smoothstep(0.25, 0.75, u) * (1 - smoothstep(iH + 0.2 * iE, iH + 0.6 * iE, u)) : 0,
      pulse: u >= 0.45 && u < iH ? ((u - 0.45) % 1.3) / 1.3 : -1 };
  };
  // run-2 pass: the stripes chip at video time u (while the recorded stripes move, with short fades)
  const driftsV = ((rec.skyDrift && rec.skyDrift.windows_s) || []).map(([a, b]) => [a, b]);
  const skyChipAlpha = (t, u, uOf) => {
    let a = 0;
    for (const [d0, d1] of driftsV) {
      if (t < d0 - 0.2 || t > d1 + 0.3) continue;
      const u0 = uOf(d0), u1 = uOf(d1);
      if (u < u0 || u > u1 + 0.4) continue;
      a = Math.max(a, Math.min(smoothstep(0, 0.2, u - u0), 1 - smoothstep(0, 0.4, u - u1)));
    }
    return a;
  };

  // the enemy faces where it walks on screen (v2), turned toward the camera by enemyturn degrees
  const turn = (P.enemyturn * Math.PI) / 180;
  const faceYaw = (e) => (P.enemyface === 'screen' ? -Math.PI / 2 + (Math.PI / 2 - turn) * clamp(e.screenDir, -1, 1) : null);

  // ---- draw the replay at sim time t (videoT = seconds since the clip start, for the opening cue)
  const v = new THREE.Vector3();
  const flyC = new THREE.Vector3();
  const syncPx = new Uint8Array(4);
  const keep = [];
  const coinH = new THREE.Vector3(), tipW = new THREE.Vector3(), focusF = new THREE.Vector3();
  const actA = new THREE.Vector3(), actB = new THREE.Vector3();
  const cPos = new THREE.Vector3(), cQuat = new THREE.Quaternion(), lockM = new THREE.Matrix4(), tmpM = new THREE.Matrix4();
  const tmpS = new THREE.Vector3();
  const hNow = new THREE.Vector3(), hAtT = new THREE.Vector3();
  function draw(t, videoT = 0, intro = null) {
    const s = rec.sample(t);
    const mom = moments.at(s.t);
    const mi = mom ? moments.list.indexOf(mom) : -1;
    const u = warp.videoAt(s.t);
    // fly body (recorded pose); a recorded hit flashes it red (ours; the pose is never changed)
    s2t(s.pos[0], s.pos[1], s.pos[2], fly.group.position);
    fly.group.quaternion.copy(SIM_TO_THREE).multiply(s.quat);
    fly.group.updateMatrixWorld(true);
    if (typeof fly.setFlash === 'function') fly.setFlash(P.hitfx > 0 ? game.flash(s.t) : 0);
    // the head's world pose now (the head has no joint: the recorded thorax pose fixes it)
    if (fly.nodes && fly.nodes['c_head']) { fly.nodes['c_head'].updateWorldMatrix(true, false); headM.copy(fly.nodes['c_head'].matrixWorld); }
    // enemies (a recorded hit: the enemy pops and vanishes at the contact)
    for (const e of s.enemies) if (e && enemyHolders[e.id]) updateEnemy(enemyHolders[e.id], e, B, faceYaw(e), game.enemyPop(e.id, s.t));
    // coins: pop in when placed; a touched coin's depth shift; a licked coin stays with the head (coinlock); one that
    // is not licked moves back and stays; a coin that nobody touched spins and bobs at its spot
    for (const c of s.coins) {
      const h = coinHolders[c.id];
      if (!h) continue;
      const sp = game.spawn(c.id, s.t);
      const cf = coinFX[c.id];
      if (cf && cf.drainMode) {
        // run-3 pass: fixed where our level code put it, coinpass mm behind the head's midline (a coin without a moment:
        // behind the walking line); its look follows our sugar-input clock (CoinFX.updateDrain)
        if (cf.m.coinPosT) cPos.copy(cf.m.coinPosT);
        else { cPos.copy(h.userData.base); cPos.z = Math.min(cPos.z, -P.coinpass); }
        cf.update(s.t, cPos, null, sp);
        continue;
      }
      if (cf) {
        const m = cf.m;
        cQuat.identity();
        if (s.t < m.T) {
          cPos.copy(h.userData.base);
          cPos.z += m.dz;
          cPos.y += 0.06 * B * (Math.cos((2 * Math.PI * (s.t - m.T)) / 0.9) - 1);       // bob, at rest at the touch
        } else if (m.licked && P.coinlock > 0 && m.headInv && m.coinPosT) {
          if (P.coinride === 'pose') {
            lockM.multiplyMatrices(headM, m.headInv);                                 // head now x (head at T)^-1
            cPos.copy(m.coinPosT).applyMatrix4(lockM);
            lockM.decompose(tmpS, cQuat, tmpS);
          } else {
            // fix pass F1: the head centre's translation only (the close-up camera locks on the head centre, so the
            // coin holds still; the head's walking wobble no longer swings it)
            camPath.headAt(s.t, hNow);
            camPath.headAt(m.T, hAtT);
            cPos.copy(m.coinPosT).add(hNow.sub(hAtT));
          }
        } else {
          cPos.copy(m.coinPosT || h.userData.base);
          if (!m.licked) {
            // not licked: it stays at the head (the head's translation, its bob included, since the close-up camera
            // now locks on the head: fix pass F1) while the sugar drive is on, so the close-up shows it at the mouth
            // with the tongue folded; it drops back (coinback) in the last 0.12 s and is left where it is,
            // uncollected: the fly walks on past it, in front of it
            if (P.coinlock > 0 && m.rootT && m.rootEnd) {
              const k = clamp((Math.min(s.t, m.Tend) - m.T) / 0.02, 0, 1);
              camPath.headAt(Math.min(s.t, m.Tend), hNow);
              camPath.headAt(m.T, hAtT);
              cPos.addScaledVector(hNow.sub(hAtT), k);
            }
            cPos.z += m.dzBack * smoothstep(m.Tend - 0.12, m.Tend, s.t);
            if (s.t > m.Tend) cPos.y += 0.06 * B * (Math.cos((2 * Math.PI * (s.t - m.Tend)) / 0.9) - 1) * smoothstep(m.Tend, m.Tend + 0.3, s.t);
          }
        }
        cf.update(s.t, cPos, cQuat, sp);
      } else {
        const scale = sp === null ? 1 : sp <= 0 ? 0 : sp >= 1 ? 1 : easeOutBack(sp);
        updateCoin(h, c.state, s.t, c.touch, B, scale);
      }
    }
    // GR pass 2: the tour shows every coin and the display enemies on the take's own clock (video time)
    if (GR && GR.tour) tourUpdate(GR.tour, videoT, { coinHolders, enemyHolders, B });
    // fix round 1: a take may hide coins that are not its subject (GR-11: the half-drained coin from an earlier touch)
    if (GR && GR.dress && GR.dress.hideCoins) {
      const hc = GR.dress.hideCoins;
      for (const id of Object.keys(coinHolders)) if (hc === 'all' || (Array.isArray(hc) && hc.includes(id))) coinHolders[id].visible = false;
    }
    // tongue (ours): extension from the smoothed MN9 rate; aimed at the moment's coin (lapping once on it, the
    // labellar pads opening on it), else a generic reach down and forward. look=v1: the old leaky-trace rule.
    if (TONGUE === 'mn9') {
      // GR pass 2: a take may script the extension (spec.tongue = [[u, 0..1], ...]: an ILLUSTRATION, GR-6a)
      const e = GR && GR.tongue ? envelope(GR.tongue, videoT) : extension(mn9Rate(rec, s.t, P.mn9tau), P.mn9sat);
      fly.setTongueInflate(e);
      let open = 0;
      if (e > 0 && P.tongueaim === 'down') {
        // run-3 pass (tongueaim=down): its mouthparts are already in the coin, so the proboscis (ours) extends down and
        // forward from the head with the MN9 rate, nothing more: no aim at the coin, no laps, the pads closed
        Object.assign(s.angles, fly.proboscisPose(fly.restReach(P.reach), e));
      } else if (e > 0) {
        let tgt = null;
        if (mom && coinHolders[mom.id] && mom.R) {
          const h = coinHolders[mom.id], cfm = coinFX[mom.id];
          fly.toHead(cfm ? h.position : h.userData.base, coinH);
          if (cfm && mom.licked && cfm.contactSet && P.coinlock > 0 && P.coinride !== 'pose' && s.t >= mom.T) {
            // fix pass F1/F3: the pads aim at the touch-time contact point on the coin (the bottom of the bite notch),
            // which rides with the coin; the rim's outward normal there, in the head frame
            actA.copy(cfm.cHolder).add(h.position);
            fly.toHead(actA, actB);
            tgt = { x: actB.x, z: actB.z, nx: (actB.x - coinH.x) / mom.R, nz: (actB.z - coinH.z) / mom.R, on: true };
          } else tgt = fly.coinContact({ x: coinH.x, z: coinH.z }, mom.R, P.reach);
          if (tgt && tgt.on) {
            open = moments.labOpen(mom, s.t, e);
            if (P.lapamp > 0) tgt = fly.lapTarget(tgt, moments.lap(mom, s.t), P.lapamp, P.lapknee);
          }
        }
        Object.assign(s.angles, fly.proboscisPose(tgt || fly.restReach(P.reach), e));
      }
      if (fly.setLabellumOpen) fly.setLabellumOpen(open);
    } else if (TONGUE === 'v1') {
      const mn9 = rec.trace(['MN9_R', 'MN9_L'], s.t, 0.09);
      Object.assign(s.angles, proboscisAngles(1 - Math.exp(-mn9 / 3)));
    }
    fly.setPose(s.angles);
    // camera (follow framing, the coin close-up locked on the head, the intro's wide shot), parallax; GR: the keyframed
    // close camera over the take's video time
    const fr = grCam ? grCam.frame(videoT, s.t) : CAM2 ? camFrame(s, intro) : null;
    const cw = fr ? fr.cw : 0;
    if (cw > 0) focusF.copy(fr.F);
    // GR path mode: the perspective camera on its spline; the parallax layers stay put (a real perspective gives the
    // depth), the sky stripes (a screen-fixed band made for the side view) are hidden, the shadow follows the look point
    const pf = pathCam ? pathCam.frame(videoT, s.t) : null;
    const cam = pf ? { cx: pf.look.x, zoom: 1, pxPerMM: H / (2 * pf.dist * Math.tan((pf.fov * Math.PI) / 360)) }
      : CAM2 ? placeCamera2(fr) : { cx: placeCamera(s.camX), zoom: 1, pxPerMM: H / viewH };
    if (pf) snapShadow(pf.look.x, pf.shadowF ?? GR.camera.shadowF ?? 1);
    updateParallax(built.parallax, pf ? (GR.camera.parallaxX ?? pathParallaxX) : cam.cx, s.t);
    if (sky && pf) sky.mesh.visible = false;
    else if (sky) {
      // the ground line's screen height (canvas px from the bottom) under the camera's target
      v.copy(target).setY(0).setZ(-(level.walking_line_y ?? 0) * B).project(camera);
      const groundPx = (v.y * 0.5 + 0.5) * H;
      const vwNow = CAM2 ? fr.vw : viewW, vhNow = CAM2 ? fr.vh : viewH;
      sky.update(camera, target, back, vwNow, vhNow, rec.skyAt(s.t), groundPx, 1);
    }
    fly.group.updateMatrixWorld(true);
    flyC.copy(flyCentreLocal).applyMatrix4(fly.group.matrixWorld);
    if (gag) {
      if (typeof fly.headCentreWorld === 'function') fly.headCentreWorld(gagHead); else fly.headWorld(gagHead);
      gag.update(videoT, gagHead, 0);
    }
    // coin sparkles and rings, hit pops (after the pose: they need the labellum tip and the zoom)
    const dprNow = renderer.getPixelRatio();
    if (P.coineat > 0) {
      if (fly.prob) fly.tipWorld(tipW); else fly.headWorld(tipW);
      for (const id in coinFX) coinFX[id].updateFX(s.t, tipW, cam.pxPerMM * dprNow);
    }
    if (hitFX) hitFX.update(s.t);
    if (cshadow) {
      const h = Math.max(0, s.pos[2] - restZ);                  // hop height (mm): the shadow fades and spreads
      const k = Math.exp(-h / 1.6);
      cshadow.visible = k > 0.02;
      cshadow.position.set(flyC.x, 0.03, flyC.z);
      cshadow.scale.set(1.2 * flySize.x * (1 + 0.12 * h), 6.5 * (1 + 0.12 * h), 1);
      cshadow.material.opacity = P.cshadow * k;
    }
    v.copy(flyC).project(camera);
    const flyMid = { x: (v.x * 0.5 + 0.5) * W, y: (-v.y * 0.5 + 0.5) * H };
    let vigC = flyMid;
    if (fx && cw > 0) {
      // close-up: macro depth of field, and the vignette centred between the head and the coin
      fx.setDof(P.dof * (1 + (P.closedof - 1) * cw), P.dofnear + (P.closenear - P.dofnear) * cw,
        P.dofscale + (P.closescale - P.dofscale) * cw);
      actA.copy(focusF).project(camera);
      actB.copy(coinHolders[mom.id] ? coinHolders[mom.id].position : focusF).project(camera);
      const ax = ((actA.x + actB.x) * 0.25 + 0.5) * W, ay = (-(actA.y + actB.y) * 0.25 + 0.5) * H;
      vigC = { x: flyMid.x + (ax - flyMid.x) * cw, y: flyMid.y + (ay - flyMid.y) * cw };
    } else if (fx && intro) {
      // the wide shot: a wide lens (less blur), the vignette centred on the frame
      fx.setDof(P.dof * clamp(viewW / (W / cam.pxPerMM), 0.2, 1), P.dofnear, P.dofscale);
      vigC = { x: flyMid.x + (0.5 * W - flyMid.x) * intro.w, y: flyMid.y + (0.5 * H - flyMid.y) * intro.w };
    } else if (fx && pf) {
      const d = pf.dof || GR.camera.dof || [12, 2.0, 30];        // path mode: [max blur px, sharp half-width mm, scale mm]
      fx.setDof(d[0], d[1], d[2]);
      vigC = { x: 0.5 * W, y: 0.5 * H };
    } else if (fx && grDof && fr) {
      // GR: the depth of field follows the view width (a closer lens: a stronger blur and a thinner sharp zone)
      const d = grDof(fr.wb);
      fx.setDof(d[0], d[1], d[2]);
    } else if (fx) fx.setDof(P.dof, P.dofnear, P.dofscale);
    let brainOn = false;
    if (brain && fly.nodes && fly.nodes['c_head']) {
      fly.nodes['c_head'].updateWorldMatrix(true, false);
      const ba = envelope(GR.brain.amount, videoT);
      brain.update(fly.nodes['c_head'].matrixWorld, ba, GR.brain.xrayAmount ? envelope(GR.brain.xrayAmount, videoT) : ba);
      brainOn = true;
    }
    if (fx) {
      keep.length = 0;
      keep.push({ x: flyC.x, y: flyC.y, z: flyC.z, r: flyRadius + 0.6 });
      // run-3 pass (coinkeep=1): the close-up's coin stays sharp (it sits coinpass mm behind the focus plane)
      if (P.coinkeep > 0 && drainMode && mom && cw > 0 && coinHolders[mom.id] && coinHolders[mom.id].visible) {
        const hp = coinHolders[mom.id].position;
        keep.push({ x: hp.x, y: hp.y, z: hp.z, r: 1.45 * (mom.R || 1.05) });
      }
      for (const e of s.enemies) {
        const hd = enemyHolders[e?.id];
        if (!hd || !hd.visible || keep.length >= 4) continue;
        const eh = hd.userData.spec.height * B;
        keep.push({ x: hd.position.x, y: hd.position.y + 0.5 * eh, z: hd.position.z, r: 0.85 * eh });
      }
      const dpr = renderer.getPixelRatio();
      // focus plane: the fly's (smoothed) depth, or the level's walking line (focus=line)
      const focusZ = pf ? pf.dist + (pf.focusOffset ?? GR.camera.focusOffset ?? 0) : P.focus === 'line' ? -(level.walking_line_y ?? 0) * B : -s.depth;
      fx.render(scene, camera, { flyPx: { x: vigC.x * dpr, y: vigC.y * dpr }, keep, focusZ, persp: !!pf, bodyMaterials: fly.bodyMaterials(),
        occluderMaterials: occluderMats });
    } else {
      renderer.render(scene, camera);
    }
    // GR: the real brain glowing through the head (spec.brain.amount: [[u, 0..1], ...] over video time; updated before
    // the main pass so the x-ray head and the glow belong to the same frame)
    if (brainOn) brain.render(renderer, camera);
    if (P.sync) { const gl = renderer.getContext(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, syncPx); }
    // overlays
    fly.headWorld(v);
    v.project(camera);
    const flyScreen = { x: (v.x * 0.5 + 0.5) * W, y: (-v.y * 0.5 + 0.5) * H };
    const cue = cueOn ? { x: flyMid.x, y: flyMid.y - 0.15 * cam.pxPerMM, r: (flyRadius + 0.05) * cam.pxPerMM, u: videoT, len: CUE_S } : null;
    let momInfo = null;
    if (mom && MOMENT_HUD) {
      const L = lab[mi];
      momInfo = { hl: P.mn9hl > 0 ? moments.highlight(mom, s.t) : 0,
        inset: 1 - (1 - clamp(P.closeinset, 0, 1)) * cw,
        touch: P.coinlabels > 0 ? labelAlpha(u, L.uT, L.uT + 2.4) : 0,
        tongue: P.coinlabels > 0 && L.uMove !== null && TONGUE !== 'off' ? labelAlpha(u, L.uMove, L.uOut + 0.1, 0.25, 0.35) : 0,
        quiet: P.coinlabels > 0 };
    }
    // a recorded hit just now: the callout over the fly (0.35 s of sim time)
    let hit = null;
    if (P.hitfx > 0) for (const hh of game.hits) { const d = s.t - hh.t; if (d >= 0 && d < 0.35) hit = { geom: hh.geom, a: 1 - smoothstep(0.25, 0.35, d) }; }
    // run-3 pass: the touching part's callout and the head's top on screen (the callout sits above it)
    let contact = null, headTop;
    if (contactCallouts) {
      contact = contactCallouts.state(s.t, u, (tt) => warp.videoAt(tt));
      if (contact) {
        fly.headCentreWorld(v);
        v.y += 0.6 * ((fly.headInfo && fly.headInfo.height) || 0.68);
        v.project(camera);
        headTop = (-v.y * 0.5 + 0.5) * H;
      }
    }
    const speedNow = intro ? intro.speed : warp.active ? warp.speedAt(s.t) : P.speed;
    // fix1 (introtag=1): with the run tag on from frame 0, the label slots fade in with the rest of the HUD (intro.hud)
    let labs = game.labelsAt(u);
    if (intro && intro.tag !== null && intro.hud < 1) {
      labs = Object.fromEntries(Object.entries(labs).map(([k, v]) => [k, v ? { key: v.key, a: v.a * intro.hud } : v]));
    }
    hud.update(s.t, speedNow, flyScreen, H, cue, momInfo,
      { labels: labs, score: game.score(s.t, u), hit, eye: hud.eyeCanvas ? eyeFrameAt(s.t) : undefined, ramp: !!intro && !introRun,
        walk: walkChip ? walkChip.at(s.t) : null, sky: sky ? skyChipAlpha(s.t, u, (tt) => warp.videoAt(tt)) : 0,
        rc: game.rcalloutAt(u), contact, headTop });
    if (introOn) {
      // the intro's marker: a thin ring on the fly (at least 26 px across at 1080p), a slow echo pulse, "the fly"
      let mk = null;
      if (intro && intro.ring > 0.003) {
        const R = Math.max((26 * H) / 1080, 1.55 * (flyRadius + 0.05) * cam.pxPerMM);
        mk = { x: flyMid.x, y: flyMid.y, r: R, a: 0.92 * intro.ring, label: true,
          echo: intro.pulse >= 0 ? 0.5 * intro.ring * (1 - smoothstep(0, 1, intro.pulse)) : 0, echoR: 1 + 0.55 * smoother(intro.pulse) };
      }
      hud.setIntro(intro ? intro.hud : 1, mk, intro ? intro.tag : (introRun && P.introtag > 0 ? 1 : null));
    }
    return s;
  }

  // ---- warm up (compile shaders) and expose the API
  if (CAM2) placeCamera2(camFrame(rec.sample(rec.t0))); else placeCamera(rec.camTrack[0]);
  renderer.compile(scene, camera);
  draw(tStart, 0, introState(0));
  msgEl.classList.add('hidden');

  // frame k -> sim time: linear (k / fps * speed) without coin moments; with them, through the slow-motion warp; with
  // the intro, its hold and ease first (the run then goes on from where the ease left it)
  const uStart = warp.videoAt(tStart);
  const uAfter = introOn ? warp.videoAt(introSimEnd) : uStart;
  const simOfVideo = (uu) => {
    if (introOn && uu < introLen) return introSim(uu);
    const x = uAfter + (uu - introLen);
    return warp.active ? warp.simAt(x) : (introOn ? introSimEnd : tStart) + (uu - introLen) * P.speed;
  };
  // GR: a take's own time map (spec.time) replaces the replay's (its slow-motion warp included)
  const grTime = GR && GR.time ? new TimeMap(GR.time, GR.dur) : null;
  const simOfFrame = grTime ? (k) => grTime.sim(k / P.fps) : (k) => simOfVideo(k / P.fps);
  const durVideo = grTime ? GR.dur : P.dur || introLen + (warp.active ? warp.videoAt(rec.t1) - uAfter : (rec.t1 - (introOn ? introSimEnd : tStart)) / P.speed);
  const nFrames = Math.max(1, Math.floor(durVideo * P.fps + 1e-6));
  const videoOfSim = grTime ? (tSim) => grTime.videoOf(tSim) ?? Infinity : (tSim) => introLen + warp.videoAt(tSim) - uAfter;
  const frameOf = (tSim) => Math.round(videoOfSim(tSim) * P.fps);
  const frameAtOrAfter = (tSim) => Math.ceil(videoOfSim(tSim) * P.fps - 1e-6);
  const momInfoOut = moments.summary().map((m, i) => ({ ...m, frames: Object.fromEntries(Object.entries({
    touch: moments.list[i].T, firstMN9: moments.list[i].s1, tongueMoves: moments.list[i].tMove, tongueOnCoin: moments.list[i].tc,
    end: moments.list[i].Tend, lastMN9: moments.list[i].sN, closeOut: moments.list[i].tOut,
    closeOutDone: moments.list[i].tOut + P.closeout }).map(([k, x]) => [k, x === null ? null : frameOf(x)])) }));
  // stills (render_job keeps these frames as PNGs): each licked coin with the tongue fully out (its second press on
  // the coin) and at its first bite (a quarter lap after the first press: the first notch, the pads lifting), each coin
  // touched but not licked (the tongue folded, the close-up in), each jump at its escape-neuron spike (the first frame
  // that shows it) and at its apex, each hit; with the intro, its first frame, the end of the ease and the last frame
  const stills = [];
  const addStillK = (name, k, t) => { if (k >= 0 && k < nFrames) stills.push({ name, t: +t.toFixed(4), frame: k }); };
  const addStill = (name, t) => addStillK(name, frameOf(t), t);
  for (const m of moments.list) {
    if (m.licked) {
      addStill(`coin_${m.id}_tongue_full`, Math.min(m.tc + (P.laps > 0 ? 1 / P.laps : 0.03), m.Tend - 0.05));
      if (P.eatfrom === 'contact' && m.tc !== null) addStill(`coin_${m.id}_first_bite`, Math.min(m.tc + (P.laps > 0 ? 0.25 / P.laps : 0.03), m.Tend - 0.05));
    } else addStill(`coin_${m.id}_tongue_folded`, m.T + 0.15);
  }
  game.jumps.forEach((j, i) => {
    const J = camPath.jumps.find((x) => Math.abs(x.tj - j.t) < 1e-6);
    if (J) addStillK(`jump${i + 1}_spike`, frameAtOrAfter(J.ts), J.ts);
    let tz = j.t, zz = -Infinity;
    for (let t = j.t; t <= j.land; t += 0.001) { const z = rec.sample(t).pos[2]; if (z > zz) { zz = z; tz = t; } }
    addStill(`jump${i + 1}_apex`, tz);
  });
  game.hits.forEach((h, i) => addStill(`hit${i + 1}_${h.enemy}`, h.t + 0.012));
  if (introOn) {
    addStillK('intro_first', 0, tStart);
    addStillK('intro_ease_end', Math.round(introLen * P.fps), simOfVideo(introLen));
    addStillK('intro_last', nFrames - 1, simOfFrame(nFrames - 1));
  }
  // run-2 pass: the middle of each drift window, the first walking command, each escape spike with no enemy
  for (const [d0, d1] of ((rec.skyDrift && rec.skyDrift.windows_s) || [])) {
    if (d0 < rec.t1) addStill(`drift_${d0.toFixed(1)}`, Math.min(rec.t1, 0.5 * (d0 + d1)));
  }
  if (rec.walkCmd) {
    const w = rec.walkCmd, i = w.mode.findIndex((m) => m === 1);
    if (i >= 0) addStill('walk_start', w.t[i] + 0.05);
  }
  game.noEnemy.forEach((t, i) => addStillK(`no_enemy_spike${i + 1}`, frameAtOrAfter(t), t));
  stills.sort((a, b) => a.frame - b.frame);
  Object.assign(window.REPLAY, {
    ready: true,
    nFrames,
    frameOf,
    info: { width: W, height: H, fps: P.fps, speed: P.speed, tStart, durVideo,
      simSeconds: simOfFrame(nFrames) - tStart,
      moments: { closeup: P.closeup, closecoins: P.closecoins, slowmo: P.slowmo, slowin: P.slowin, warp: warp.active, tongue: TONGUE,
        coineat: P.coineat, eatarea: P.eatarea, eatedge: P.eatedge, suck: P.suck, bites: P.bites, reach: P.reach,
        lapamp: P.lapamp, lapknee: P.lapknee, labroll: P.labroll, labopen: P.labopen, labasym: P.labasym, labpress: P.labpress,
        labhair: P.labhair, tonguelook: fly.tongueLook || null, coinz: P.coinz, coinback: P.coinback, wobble: P.wobble,
        eatfrom: P.eatfrom, closetau: P.closetau, closelock: lockName, coinride: P.coinride, zoomClose: +zoomClose.toFixed(3), list: momInfoOut,
        coinfit: P.coinfit, coinmargin: P.coinmargin, causal: P.causal,
        closeFit: moments.list.map((m) => (m.closeFit ? { id: m.id, dTopMM: +m.closeFit.dTop.toFixed(4), zoom: +m.closeFit.zoom.toFixed(3),
          closey: +m.closeFit.closey.toFixed(4), fitted: m.closeFit.fitted } : { id: m.id })) },
      game: { ...game.summary(), coinspawn: P.coinspawn, hitfx: P.hitfx, pushhit: P.pushhit, score: hud.scoreOn ? 1 : 0,
        dodgepop: P.dodgepop, poplen: P.poplen, enemylabels: P.enemylabels, labmax: P.labmax, scrline: P.scrline,
        eyeInset: eyeShow ? (eyeHonest ? 'drawn' : 'placeholder') : 'hidden', eyeIsBrainInput: eyeInput,
        labelset: game.run2 ? 'run2' : 'run1', earlyJumps: [...game.early], noEnemySpikes: game.noEnemy, hitlabel: P.hitlabel,
        dangerend: P.dangerend },
      run2: { isRun2: run2, sky: sky ? { period: P.skyperiod, band: P.skyband, dark: P.skydark, windows: (rec.skyDrift && rec.skyDrift.windows_s) || [],
        speedDegS: rec.skyDrift ? rec.skyDrift.speed_deg_s : null } : null, walkChip: walkChip ? walkChip.summary() : null,
        raster: rasterSet, compact: P.compact, uiscale: P.uiscale, timechip: P.timechip,
        pulls: (camPath.pulls || []).map((p) => ({ enemy: p.enemy, a: +p.a.toFixed(4), b: +p.b.toFixed(4), c: +p.c.toFixed(4), d: +p.d.toFixed(4), amp: +p.amp.toFixed(3) })),
        entryUnpulled: entryWin0 },
      // fix1 pass: the row's gap over the leaps, the walking chip's clock, the escape spikes that start no jump, the pops
      // named by their jump label, the split screen's rows, the intro's tag
      fix1: { rowGap: gapInfo, walkclock: walkChip ? walkChip.clock : null, gfrepeat: P.gfrepeat, gfRepeat: game.gfRepeat,
        popname: P.popname, popByJump: game.popByJump || [], coincode: P.coincode, compactlabels: P.compact > 0 ? P.compactlabels : null,
        compactRows: hud.compactRows || null, introtag: introOn ? P.introtag : null, introlabels: introOn ? P.introlabels : null },
      // run-3 pass: what was resolved and built for level run 3 (null for runs 1-2)
      run3: R3.on ? { arm: R3.arm, coinmoment: P.coinmoment, coingap: P.coingap, coinlook: P.coinlook, tongueaim: P.tongueaim,
        holdmode: P.holdmode, closequiet: P.closequiet, closefit: P.closefit, cointop: P.cointop, groundmargin: P.groundmargin,
        coinride: P.coinride, coinpass: P.coinpass, contacts: P.contacts, cohold: P.cohold, coconfirm: P.coconfirm,
        coincount: P.coincount, spikeclip: P.spikeclip, spikesClipped: rec.spikesClipped ?? null, walkchip: P.walkchip,
        drain: drain ? drain.summary() : null, callouts: contactCallouts ? contactCallouts.summary() : null,
        facts: moments.list.map((m) => ({ id: m.id, usedUp: !!m.usedUp, touchPart: m.touchPart || null, ...(m.facts || {}) })),
        // fix pass (game/RUN3_FIX_NOTES.txt): look M1 coinglass, labels M1 coinlineend (each sugar line's end), M2 coclock,
        // M3 scrhits
        fix: { coinglass: P.coinglass, frostcol: P.frostcol, frostrough: P.frostrough, frostglow: P.frostglow, coinlineend: P.coinlineend,
          coclock: P.coclock, coantenna: P.coantenna, scrhits: P.scrhits,
          sugarLines: moments.list.map((m) => (m.sugarLine ? { id: m.id, key: m.sugarLine.key, end: +m.sugarLine.end.toFixed(4), why: m.sugarLine.why } : { id: m.id })) } } : null,
      stills,
      intro: introOn ? { hold: iH, ease: iE, frames: Math.round(introLen * P.fps), simAtEaseEnd: +introSimEnd.toFixed(4),
        run: introRun, push: P.intropush, pushAmt, widenMM: P.intropush === 'centre' ? P.introwide : 0,
        wide: { x0: +xa.toFixed(2), x1: +xb.toFixed(2), groundFromBottom: wideG }, ring: P.introring } : null,
      synthetic: !!recJson.synthetic, wiring, label: recJson.label || null, fly: fly.backup ? 'backup (Kohyzazi, CC0)' : 'NeuroMechFly',
      three: THREE.REVISION, viewWidthMM: viewW, renderer: rendererInfo(renderer),
      look: { name: P.look, post: POST, camera2: CAM2, blocks: viewW / B, blocksParam: P.blocks, blocksMode: auto ? auto.mode : null,
        blockRow: rowInfo, blockRowHidden: rowMode === '0', eyeDrewBlocks, jumpcam: camPath.mode, jumpFit: camPath.fit || [], enemyHalfW: +enemyHalfW.toFixed(2),
        pullJumps, pulljump: P.pulljump, pullfit: P.pullfit, flyx: flyX, ground: groundFrac,
        pitch: pitchDeg, focus: P.focus, doffg: P.doffg, camtau: P.camtau,
        push: P.push, pushjump: P.pushjump, pushcoin: P.pushcoin, pushes: pushes.map((p) => [p.a, p.b, p.c, p.d, p.amp].map((x) => +x.toFixed(4))),
        dof: P.dof, haze: P.haze, vig: P.vig, cshadow: P.cshadow, rim: P.rim, rimtop: P.rimtop, glow: P.glow, outline: P.outline,
        cue: cueOn, insetpos: P.insetpos, enemyface: P.enemyface, enemyturn: P.enemyturn,
        offLine: { fly: +rec.offLine.fly.toFixed(2), enemies: +rec.offLine.enemies.toFixed(2) },
        flyBodyMM: [+flySize.x.toFixed(3), +flySize.y.toFixed(3), +flySize.z.toFixed(3)], anchorH: +anchorH.toFixed(3) },
      stats: fx && fx.stats ? { ...fx.stats, programs: renderer.info.programs.length, geometries: renderer.info.memory.geometries,
        textures: renderer.info.memory.textures }
        : { calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, programs: renderer.info.programs.length,
          geometries: renderer.info.memory.geometries, textures: renderer.info.memory.textures } },
    renderFrame(k) {
      const uu = k / P.fps;
      const t = simOfFrame(k);
      const s = draw(t, uu, introState(uu));
      return { k, t: s.t };
    },
    // GR pass 2: the screen boxes (px) of the fly's body and of every enemy drawn in the last renderFrame - the GR-5
    // compositor brackets the enemy in the game view (render_job.py records them per frame for a post pass)
    screenBoxes() {
      const out = { fly: window.REPLAY.flyScreenBox(), enemies: {} };
      const bb = new THREE.Box3(), p = new THREE.Vector3();
      for (const id of Object.keys(enemyHolders)) {
        const hd = enemyHolders[id];
        if (!hd.visible) continue;
        hd.updateMatrixWorld(true);
        bb.setFromObject(hd, true);
        if (bb.isEmpty()) continue;
        const b = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
        for (let i = 0; i < 8; i++) {
          p.set(i & 1 ? bb.max.x : bb.min.x, i & 2 ? bb.max.y : bb.min.y, i & 4 ? bb.max.z : bb.min.z).project(camera);
          const x = (p.x * 0.5 + 0.5) * W, y = (-p.y * 0.5 + 0.5) * H;
          b.x0 = Math.min(b.x0, x); b.x1 = Math.max(b.x1, x); b.y0 = Math.min(b.y0, y); b.y1 = Math.max(b.y1, y);
        }
        out.enemies[id] = b;
      }
      return out;
    },
    // GR: the fly's body box on screen after the last renderFrame (px; legs in, wings out) - for the size checks
    flyScreenBox() {
      const bb = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
      const p = new THREE.Vector3();
      for (let i = 0; i < 8; i++) {
        p.set(i & 1 ? flyBox.max.x : flyBox.min.x, i & 2 ? flyBox.max.y : flyBox.min.y, i & 4 ? flyBox.max.z : flyBox.min.z)
          .applyMatrix4(fly.group.matrixWorld).project(camera);
        const x = (p.x * 0.5 + 0.5) * W, y = (-p.y * 0.5 + 0.5) * H;
        bb.x0 = Math.min(bb.x0, x); bb.x1 = Math.max(bb.x1, x); bb.y0 = Math.min(bb.y0, y); bb.y1 = Math.max(bb.y1, y);
      }
      return bb;
    },
  });
  if (GR) {
    const ev = {};
    if (grTime) {
      for (const [name, ts] of Object.entries(GR.events || {})) ev[name] = { sim: ts, u: grTime.videoOf(ts), frame: frameOf(ts) };
    }
    window.REPLAY.info.gr = { id: GR.id, mode: 'level', dur: durVideo, nFrames, events: ev,
      simAt: grTime ? Array.from({ length: Math.floor(GR.dur) + 1 }, (_, i) => [i, +grTime.sim(i).toFixed(4)]) : null,
      camera: grCam ? grCam.keys : null, brain: brain ? { scale: brain.scale, sizeMM: brain.sizeMM, emBox: brain.emBox } : null,
      pcss: P.pcss, ss: P.ss, exposure: P.exposure, clean: P.clean, tour: tourInfo };
  }

  if (!P.render) {
    // Frankenfly: the interactive loop runs on js/embed.js's clock (play / pause / seek / rate from the parent Lab page,
    // window.REPLAY.now each frame); standalone it behaves as before (plays at once and loops)
    const clock = createEmbedClock({ simOfVideo, videoOfSim, t0: tStart, t1: rec.t1, durVideo, embed: EMBED });
    window.REPLAY.control = clock.control;
    const loop = (now) => {
      const { t, u } = clock.tick(now);
      // Frankenfly: asleep while the Lab is not the view on screen (the parent sets it), so a hidden replay does not
      // take the graphics card from the Operating table's live brain
      if (!window.REPLAY.sleeping) draw(t, u, introState(u));
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    clock.ready({ t0: tStart, t1: rec.t1, durVideo });
  }
}

function rendererInfo(r) {
  try {
    const gl = r.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  } catch (e) { return 'unknown'; }
}

main().catch((e) => {
  console.error(e);
  say('Error: ' + (e && e.message ? e.message : e));
  window.REPLAY.error = String(e && e.stack ? e.stack : e);
});
