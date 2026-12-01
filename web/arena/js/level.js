// Builds the level from a level JSON (ours) with the downloaded CC0 models (Quaternius; see ../assets/LICENSES.txt).
// Scene units: millimetres. Level positions are in blocks in the sim frame; s2t() converts to three.js (y up).
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import { s2t, rng, range, lerp, smoothstep, simYawToModelRotY } from './util.js';

const QP = '../assets/quaternius_platformer-game-kit/glTF/';
const NEUTRAL = new URLSearchParams(location.search).get('neutral') === '1';   // Frankenfly
export const MODEL_URLS = {
  groundTop: QP + 'Modular_Platforms_3D/Cube_Grass_Side_Tall.gltf',
  groundTopInner: QP + 'Modular_Platforms_3D/Cube_Grass_Center_Tall.gltf',
  groundFace: QP + 'Modular_Platforms_3D/Cube_Grass_SideCenter_Tall.gltf',
  brick: QP + 'Cubes/Cube_Bricks.gltf',
  // Frankenfly: with ?neutral=1 (the Lab's default) the '?' blocks become plain crates and the pipes stone grey, so
  // the level reads as a generic platformer, not as any particular game
  question: QP + (NEUTRAL ? 'Cubes/Cube_Crate.gltf' : 'Cubes/Cube_Question.gltf'),
  pipeStraight: QP + 'Level_and_Mechanics/Pipe_Straight.gltf',
  pipeEnd: QP + 'Level_and_Mechanics/Pipe_End.gltf',
  coin: QP + 'Powerups_and_Pickups/Coin.gltf',
  bush: QP + 'Nature/Bush.gltf',
  bushFruit: QP + 'Nature/Bush_Fruit.gltf',
  tree: QP + 'Nature/Tree.gltf',
  grass1: QP + 'Nature/Grass_1.gltf',
  grass2: QP + 'Nature/Grass_2.gltf',
  grass3: QP + 'Nature/Grass_3.gltf',
  cloud1: QP + 'Nature/Cloud_1.gltf',
  cloud2: QP + 'Nature/Cloud_2.gltf',
  cloud3: QP + 'Nature/Cloud_3.gltf',
  tower: QP + 'Level_and_Mechanics/Tower.gltf',
  mushnub: '../assets/quaternius_ultimate-monsters/glTF/Blob/Mushnub.gltf',
};

const QUAT_UNIT = 1.5;   // Quaternius cubes are 2 units wide; 1 block = 3 mm
const tmpM = new THREE.Matrix4();

export async function loadModels(onProgress) {
  const loader = new GLTFLoader();
  const out = {};
  const keys = Object.keys(MODEL_URLS);
  let done = 0;
  await Promise.all(keys.map(async (k) => {
    out[k] = await loader.loadAsync(MODEL_URLS[k]);
    done += 1;
    if (onProgress) onProgress(done, keys.length);
  }));
  return out;
}

function recolour(root, map) {
  root.traverse((o) => {
    if (!o.isMesh) return;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    for (const m of mats) {
      const spec = map[m.name];
      if (!spec) continue;
      if (spec.color) m.color.set(spec.color);
      if (spec.emissive) { m.emissive.set(spec.emissive); m.emissiveIntensity = spec.emissiveIntensity ?? 1; }
      if (spec.roughness !== undefined) m.roughness = spec.roughness;
    }
  });
}

function tuneMaterials(root, { roughness = 0.62, envIntensity = 1.0 } = {}) {
  root.traverse((o) => {
    if (!o.isMesh) return;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    for (const m of mats) {
      if (m.isMeshStandardMaterial) { m.roughness = Math.max(m.roughness, roughness); m.envMapIntensity = envIntensity; }
    }
  });
}

// One InstancedMesh per mesh of a model, with each instance = matrices[i] * (mesh's matrix inside the model).
function instanced(model, matrices, { cast = true, receive = true } = {}) {
  const group = new THREE.Group();
  if (!matrices.length) return group;
  model.updateMatrixWorld(true);
  model.traverse((o) => {
    if (!o.isMesh) return;
    const im = new THREE.InstancedMesh(o.geometry, o.material, matrices.length);
    for (let i = 0; i < matrices.length; i++) im.setMatrixAt(i, tmpM.multiplyMatrices(matrices[i], o.matrixWorld));
    im.instanceMatrix.needsUpdate = true;
    im.castShadow = cast;
    im.receiveShadow = receive;
    im.frustumCulled = false;
    group.add(im);
  });
  return group;
}

function trs(pos, rotY = 0, scale = 1) {
  const s = typeof scale === 'number' ? new THREE.Vector3(scale, scale, scale) : scale;
  return new THREE.Matrix4().compose(pos, new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), rotY), s);
}

function hazeColour(hex, haze, sky) {
  return new THREE.Color(hex).lerp(sky, haze);
}

// Mushnub's cap is blue in the CC0 atlas; turn the blue swatches warm red-brown (a canvas edit at load time).
function recolourAtlas(tex) {
  const img = tex.image;
  const c = document.createElement('canvas');
  c.width = img.width; c.height = img.height;
  const ctx = c.getContext('2d');
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(0, 0, c.width, c.height);
  const p = d.data;
  for (let i = 0; i < p.length; i += 4) {
    const r = p[i] / 255, g = p[i + 1] / 255, b = p[i + 2] / 255;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b), l = (mx + mn) / 2, dd = mx - mn;
    if (dd < 0.08) continue;
    const s = dd / (1 - Math.abs(2 * l - 1));
    let h;
    if (mx === r) h = 60 * (((g - b) / dd) % 6); else if (mx === g) h = 60 * ((b - r) / dd + 2); else h = 60 * ((r - g) / dd + 4);
    if (h < 0) h += 360;
    if (h > 180 && h < 255 && s > 0.25) {
      const k = 0.55 + 0.9 * l;                     // keep the swatch's relative lightness
      p[i] = Math.min(255, 184 * k); p[i + 1] = Math.min(255, 82 * k); p[i + 2] = Math.min(255, 46 * k);
    }
  }
  ctx.putImageData(d, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.flipY = tex.flipY; t.colorSpace = THREE.SRGBColorSpace; t.wrapS = tex.wrapS; t.wrapT = tex.wrapT;
  t.magFilter = tex.magFilter; t.minFilter = tex.minFilter; t.needsUpdate = true;
  return t;
}

function hillGeometry(colourTop, colourBottom) {
  // upper half of a sphere; vertex colours lighter at the top
  const g = new THREE.SphereGeometry(1, 48, 24, 0, Math.PI * 2, 0, Math.PI / 2);
  const pos = g.getAttribute('position');
  const col = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i);
    const c = colourBottom.clone().lerp(colourTop, smoothstep(0.0, 1.0, y));
    col[3 * i] = c.r; col[3 * i + 1] = c.g; col[3 * i + 2] = c.b;
  }
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  return g;
}

export function buildLevel(level, models, { sky, pitch = 0, groundExtra = 0, highClouds = false }) {
  const lift = (depthMM) => -depthMM * Math.tan(pitch);   // keeps background layers where a pitch-0 camera puts them
  const B = level.block_mm;
  const world = new THREE.Group(); world.name = 'world-layer';
  const parallax = [];                 // [{group, factor, drift}]
  const v = new THREE.Vector3();

  // ---- material tweaks and recolours (INDEX.txt suggestions)
  for (const k of Object.keys(models)) tuneMaterials(models[k].scene);
  if (!NEUTRAL) recolour(models.question.scene, { Blue: { color: '#c98b05' }, Blue_Dark: { color: '#f4bb12' }, White: { color: '#fff8e8' } });
  recolour(models.brick.scene, { Red: { color: '#b8562e' }, Red_Dark: { color: '#6f2c18' } });
  for (const k of ['pipeStraight', 'pipeEnd']) recolour(models[k].scene, NEUTRAL   // Frankenfly: stone grey when neutral
    ? { Pipe: { color: '#6b7884' }, Pipe_Light: { color: '#9aa6b2' } } : { Pipe: { color: '#2e9e3e' }, Pipe_Light: { color: '#5bcb5f' } });
  recolour(models.coin.scene, { Gold: { color: '#ffc21a', emissive: '#7a4a00', emissiveIntensity: 0.55, roughness: 0.35 },
    Gold_Dark: { color: '#d48a00', emissive: '#4a2a00', emissiveIntensity: 0.4, roughness: 0.4 } });

  // ---- ground: grass-topped strip, 2 blocks deep, several blocks wide in y (front face toward the camera); the intro's
  // wide shot (fix pass) shows more soil: groundExtra blocks of face rows below it (out of frame in the normal framing)
  const gr = level.ground;
  const depth = gr.depth + Math.max(0, Math.round(groundExtra));
  const top = [], inner = [], face = [];
  for (let xi = gr.x_min; xi < gr.x_max; xi++) {
    const x = (xi + 0.5) * B;
    for (let yi = gr.y_front; yi < gr.y_back; yi++) {
      const y = (yi + 0.5) * B;
      s2t(x, y, -0.5 * B, v);
      (yi === gr.y_front ? top : inner).push(trs(v.clone(), 0, QUAT_UNIT));
    }
    for (let zi = 1; zi < depth; zi++) face.push(trs(s2t(x, (gr.y_front + 0.5) * B, -(zi + 0.5) * B), 0, QUAT_UNIT));
  }
  world.add(instanced(models.groundTop.scene, top));
  world.add(instanced(models.groundTopInner.scene, inner, { cast: false }));
  world.add(instanced(models.groundFace.scene, face, { cast: false }));
  // a dark back-stop under the strip so no sky shows through seams
  const under = new THREE.Mesh(new THREE.BoxGeometry((gr.x_max - gr.x_min) * B, (depth - 0.02) * B, (gr.y_back - gr.y_front - 0.1) * B),
    new THREE.MeshStandardMaterial({ color: '#7a3d1a', roughness: 1 }));
  under.position.copy(s2t((gr.x_min + gr.x_max) / 2 * B, (gr.y_front + gr.y_back) / 2 * B, -depth / 2 * B));
  world.add(under);

  // ---- floating blocks
  const byType = { brick: [], question: [] };
  for (const b of level.blocks || []) byType[b.type]?.push(trs(s2t(b.x * B, b.y * B, (b.z + 0.5) * B), 0, QUAT_UNIT * 0.975));
  const blockGroups = [instanced(models.brick.scene, byType.brick), instanced(models.question.scene, byType.question)];
  for (const g of blockGroups) world.add(g);

  // ---- pipes (straight body + rim on top), scaled to the level's diameter and height
  for (const p of level.pipes || []) {
    const sXZ = (p.diameter * B) / 2.08;
    const rimH = 2.22 * sXZ * 0.55;                         // squash the rim a little
    const bodyH = Math.max(0.2, p.height * B - rimH);
    const g = new THREE.Group();
    const body = models.pipeStraight.scene.clone(true);
    body.scale.set(sXZ, bodyH / 2.0, sXZ); body.position.y = bodyH / 2;
    const rim = models.pipeEnd.scene.clone(true);
    rim.scale.set(sXZ * 1.02, 0.55 * sXZ, sXZ * 1.02); rim.position.y = bodyH + 1.0 * 0.55 * sXZ;
    g.add(body, rim);
    g.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
    g.position.copy(s2t(p.x * B, p.y * B, 0));
    world.add(g);
  }

  // ---- coins (animated by the replay)
  const coins = {};
  for (const c of level.coins || []) {
    const obj = models.coin.scene.clone(true);
    const s = (c.diameter * B) / 1.92;
    obj.scale.setScalar(s);
    obj.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = false; o.material = o.material.clone(); o.material.transparent = true; } });
    const holder = new THREE.Group();
    holder.add(obj);
    holder.position.copy(s2t(c.x * B, c.y * B, c.z * B));
    const sparks = new THREE.Group();
    for (let i = 0; i < 8; i++) {
      const sp = new THREE.Sprite(sparkMaterial());
      sp.userData.dir = new THREE.Vector3(Math.cos((i / 8) * Math.PI * 2 + 0.3), Math.sin((i / 8) * Math.PI * 2 + 0.3), 0.2);
      sparks.add(sp);
    }
    sparks.visible = false;
    sparks.position.copy(holder.position);
    world.add(sparks);
    holder.userData = { base: holder.position.clone(), spec: c, inner: obj, sparks };
    world.add(holder);
    coins[c.id] = holder;
  }

  // ---- enemies (skinned Mushnub clones; the replay sets pose and animation time)
  const enemies = {};
  const mn = models.mushnub;
  let atlas = null;
  for (const e of level.enemies || []) {
    const obj = SkeletonUtils.clone(mn.scene);
    obj.traverse((o) => {
      if (!o.isMesh) return;
      o.castShadow = true; o.receiveShadow = true; o.frustumCulled = false;
      o.material = o.material.clone();
      if (o.material.map) { atlas = atlas || recolourAtlas(o.material.map); o.material.map = atlas; }
      o.material.roughness = 0.6;
    });
    const s = (e.height * B) / 3.30;
    obj.scale.setScalar(s);
    const holder = new THREE.Group();
    holder.add(obj);
    const mixer = new THREE.AnimationMixer(obj);
    const clip = (n) => mn.animations.find((a) => a.name === n);
    const walk = mixer.clipAction(clip('Walk')); const idle = mixer.clipAction(clip('Idle'));
    walk.play(); idle.play();
    holder.userData = { spec: e, mixer, walk, idle, walkDur: clip('Walk').duration, idleDur: clip('Idle').duration };
    world.add(holder);
    enemies[e.id] = holder;
  }

  // ---- decor on the ground: bushes, trees, grass tufts
  const d = level.decor || {};
  const bushM = [], fruitM = [];
  for (const b of d.bushes || []) (b.fruit ? fruitM : bushM).push(trs(s2t(b.x * B, b.y * B, 0), 0, QUAT_UNIT * (b.scale || 1)));
  world.add(instanced(models.bush.scene, bushM));
  world.add(instanced(models.bushFruit.scene, fruitM));
  const treeM = [];
  for (const t of d.trees || []) treeM.push(trs(s2t(t.x * B, t.y * B, 0), 0.4 * t.x, (t.height * B) / 8.63));
  world.add(instanced(models.tree.scene, treeM));
  if (d.grass) {
    const r = rng(d.grass.seed || 1);
    const tufts = [[], [], []];
    const n = Math.round((gr.x_max - gr.x_min) * (d.grass.per_block || 0.5));
    for (let i = 0; i < n; i++) {
      const x = range(r, gr.x_min, gr.x_max) * B;
      const y = range(r, d.grass.y_band[0], d.grass.y_band[1]) * B;
      const k = Math.floor(r() * 3);
      const s = range(r, 1.8, 2.6);
      tufts[k].push(trs(s2t(x, y, -0.949 * s), r() * Math.PI * 2, s));
    }
    tufts.forEach((list, k) => world.add(instanced(models['grass' + (k + 1)].scene, list, { cast: false })));
  }

  // ---- goal: flagpole (built here: pole, ball, pennant, base) and the castle (Quaternius tower)
  if (level.goal?.flagpole) {
    const f = level.goal.flagpole;
    const H = f.height * B;
    const g = new THREE.Group();
    const metal = new THREE.MeshStandardMaterial({ color: '#d9dde3', roughness: 0.35, metalness: 0.6 });
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, H, 20), metal);
    pole.position.y = H / 2;
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.42, 24, 16), new THREE.MeshStandardMaterial({ color: '#f2c230', roughness: 0.35, metalness: 0.3 }));
    ball.position.y = H + 0.3;
    const shape = new THREE.Shape(); shape.moveTo(0, 0); shape.lineTo(-3.4, -1.15); shape.lineTo(0, -2.3); shape.lineTo(0, 0);
    const pennant = new THREE.Mesh(new THREE.ExtrudeGeometry(shape, { depth: 0.08, bevelEnabled: false }),
      new THREE.MeshStandardMaterial({ color: '#2fb35a', roughness: 0.6 }));
    pennant.position.set(-0.08, H - 0.4, -0.04);
    const base = models.brick.scene.clone(true); base.scale.setScalar(QUAT_UNIT * 0.6); base.position.y = 0.9;
    g.add(pole, ball, pennant, base);
    g.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
    g.position.copy(s2t(f.x * B, f.y * B, 0));
    g.name = 'flagpole';                      // GR pass: found by name for set dressing
    world.add(g);
  }
  if (level.goal?.castle) {
    const c = level.goal.castle;
    const t = models.tower.scene.clone(true);
    t.scale.setScalar((c.height * B) / 14.6);
    t.position.copy(s2t(c.x * B, c.y * B, 0));
    t.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
    world.add(t);
  }

  // ---- background layers (parallax; no shadows): hills and clouds
  const bg = new THREE.Group(); bg.name = 'background';
  const hills = d.hills;
  if (hills) {
    const r = rng(hills.seed || 1);
    for (const L of hills.layers) {
      const grp = new THREE.Group();
      const base = hazeColour(L.colour, L.haze, sky.horizon);
      const geo = hillGeometry(base.clone().offsetHSL(0, 0.02, 0.06), base.clone().offsetHSL(0, -0.02, -0.07));
      const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, envMapIntensity: 0.7 });
      for (let x = -60; x < 200;) {
        const w = range(r, L.width[0], L.width[1]) * B;
        const h = range(r, L.height[0], L.height[1]) * B;
        const m = new THREE.Mesh(geo, mat);
        m.scale.set(w / 2, h + 2.5, Math.min(w / 2, 12));
        m.position.set(x + w / 2, -4.0 + lift(L.y_mm), -L.y_mm);
        grp.add(m);
        x += w * range(r, 0.55, 0.8) + range(r, L.gap[0], L.gap[1]) * B * 0.5;
      }
      bg.add(grp);
      parallax.push({ group: grp, factor: L.parallax, drift: 0 });
    }
  }
  const cl = d.clouds;
  if (cl) {
    const r = rng(cl.seed || 1);
    const grp = new THREE.Group();
    const cloudMat = new THREE.MeshStandardMaterial({ color: hazeColour('#ffffff', 0.06, sky.horizon), roughness: 0.95,
      emissive: new THREE.Color('#dfe9f5'), emissiveIntensity: 0.28, envMapIntensity: 0.8 });
    for (let x = -60; x < 200;) {
      const k = 1 + Math.floor(r() * 3);
      const c = models['cloud' + k].scene.clone(true);
      c.traverse((o) => { if (o.isMesh) o.material = cloudMat; });
      const s = range(r, cl.scale[0], cl.scale[1]) * 1.6;
      c.scale.setScalar(s);
      c.position.set(x, range(r, cl.z[0], cl.z[1]) * B + lift(cl.y_mm), -cl.y_mm);
      grp.add(c);
      x += range(r, cl.gap[0], cl.gap[1]) * B;
    }
    bg.add(grp);
    parallax.push({ group: grp, factor: cl.parallax, drift: cl.drift_mm_s || 0 });
    // the intro's wide shot (fix pass): a sparse higher layer of the same clouds, far back; above the frame in the
    // normal framing
    if (highClouds) {
      const r2 = rng((cl.seed || 1) + 7001);
      const g2 = new THREE.Group();
      for (let x = -60; x < 230;) {
        const k = 1 + Math.floor(r2() * 3);
        const c = models['cloud' + k].scene.clone(true);
        c.traverse((o) => { if (o.isMesh) o.material = cloudMat; });
        c.scale.setScalar(range(r2, 1.1, 1.9) * 1.6);
        c.position.set(x, range(r2, 9.5, 17) * B + lift(cl.y_mm + 30), -(cl.y_mm + 30));
        g2.add(c);
        x += range(r2, 9, 17) * B;
      }
      bg.add(g2);
      parallax.push({ group: g2, factor: Math.max(0, cl.parallax - 0.04), drift: (cl.drift_mm_s || 0) * 0.8 });
    }
  }

  return { world, background: bg, parallax, coins, enemies, blockGroups };
}

// ---- per-frame updates -------------------------------------------------------------------------------------------
export function updateParallax(parallax, camX, tSim) {
  for (const p of parallax) p.group.position.x = camX * (1 - p.factor) + p.drift * tSim;
}

const COIN_SPIN_S = 0.40;     // one turn per 0.4 s of sim time
const COIN_POP_S = 0.16;      // pop-up after a touch (sim s)

// spawnScale (run-1 pass): 0 = not placed yet (hidden), 0..1 = popping in, 1 or undefined = shown
export function updateCoin(holder, state, tSim, tTouch, B, spawnScale = 1) {
  const inner = holder.userData.inner;
  if (state === 0) {
    holder.userData.sparks.visible = false;
    holder.visible = spawnScale > 0;
    holder.position.copy(holder.userData.base);
    holder.position.y += 0.06 * B * Math.sin((2 * Math.PI * tSim) / 0.9);
    inner.rotation.y = (2 * Math.PI * tSim) / COIN_SPIN_S;
    setOpacity(inner, 1);
    holder.scale.setScalar(Math.max(1e-3, spawnScale));
    return;
  }
  const dt = Math.max(0, tSim - (tTouch ?? tSim));
  updateSparks(holder.userData.sparks, dt, B);
  const u = Math.min(1, dt / COIN_POP_S);
  if (u >= 1) { holder.visible = false; return; }
  holder.visible = true;
  holder.position.copy(holder.userData.base);
  holder.position.y += 1.3 * B * (1 - (1 - u) * (1 - u));
  inner.rotation.y = (2 * Math.PI * tSim) / COIN_SPIN_S + 5 * Math.PI * u;
  setOpacity(inner, 1 - smoothstep(0.55, 1.0, u));
  holder.scale.setScalar(1 + 0.25 * u);
}

let sparkTex = null;
function sparkMaterial() {
  if (!sparkTex) {
    const c = document.createElement('canvas');
    c.width = c.height = 64;
    const g = c.getContext('2d');
    const grd = g.createRadialGradient(32, 32, 0, 32, 32, 30);
    grd.addColorStop(0, 'rgba(255,255,240,1)');
    grd.addColorStop(0.25, 'rgba(255,236,150,0.95)');
    grd.addColorStop(1, 'rgba(255,200,60,0)');
    g.fillStyle = grd;
    g.beginPath();
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2, r = i % 2 ? 9 : 31;
      g.lineTo(32 + r * Math.cos(a), 32 + r * Math.sin(a));
    }
    g.closePath();
    g.fill();
    sparkTex = new THREE.CanvasTexture(c);
    sparkTex.colorSpace = THREE.SRGBColorSpace;
  }
  return new THREE.SpriteMaterial({ map: sparkTex, transparent: true, depthWrite: false, toneMapped: false });
}

function updateSparks(sparks, dt, B) {
  const u = dt / 0.14;
  if (dt < 0 || u >= 1) { sparks.visible = false; return; }
  sparks.visible = true;
  const e = 1 - (1 - u) * (1 - u);
  for (const sp of sparks.children) {
    sp.position.copy(sp.userData.dir).multiplyScalar(0.85 * B * e);
    sp.scale.setScalar(0.55 * B * (1 - 0.6 * u));
    sp.material.opacity = 1 - smoothstep(0.45, 1.0, u);
    sp.material.rotation = 3 * u;
  }
}

function setOpacity(obj, a) {
  obj.traverse((o) => { if (o.isMesh) o.material.opacity = a; });
}

export function updateEnemy(holder, st, B, yawOverride = null, pop = null) {
  // st: {x, y, z (sim mm), yaw, state, dist (mm walked), t}; yawOverride (sim rad) replaces the recorded heading.
  // pop (ours): {kind, p}. kind 'hit' (run-1 pass, at a recorded hit): the enemy squashes, then shrinks to nothing;
  // kind 'dodge' (fix pass F2, once a dodge is counted): a small hop-squash, then it shrinks to nothing. Both scale about
  // the enemy's feet (fix pass F8: it never lifts off the ground). p >= 1 = gone for the rest of its walk (instead of
  // passing through the fly or walking back across it, as the visual-only sphere does in the sim)
  const ud = holder.userData;
  const p = pop === null || pop === undefined ? null : typeof pop === 'number' ? pop : pop.p;
  const kind = pop && typeof pop === 'object' ? pop.kind : 'hit';
  if (!st || st.state === 2 || (p !== null && p >= 1)) { holder.visible = false; return; }
  holder.visible = true;
  holder.position.copy(s2t(st.x, st.y, st.z));
  holder.scale.set(1, 1, 1);
  if (p !== null && p > 0) {
    let sy, sxz;
    if (kind === 'dodge') {
      if (p < 0.22) { const k = p / 0.22; sy = 1 - 0.14 * Math.sin(Math.PI * k); sxz = 1 + 0.05 * Math.sin(Math.PI * k); }
      else { const k = (p - 0.22) / 0.78, g = Math.pow(1 - k, 1.7); sy = g; sxz = g; }
    } else if (p < 0.3) { const k = p / 0.3; sy = 1 - 0.28 * k; sxz = 1 + 0.16 * k; }
    else { const k = (p - 0.3) / 0.7, g = Math.pow(1 - k, 2) * (1 + 1.5 * k); sy = 0.72 * g; sxz = 1.16 * g; }
    holder.scale.set(Math.max(1e-3, sxz), Math.max(1e-3, sy), Math.max(1e-3, sxz));
  }
  holder.rotation.y = simYawToModelRotY(yawOverride ?? st.yaw);
  const strideMM = 2.6 * ud.spec.height * B / 3.0;          // body travel per walk cycle
  const wWalk = st.walkWeight;
  ud.walk.time = ((st.dist / strideMM) * ud.walkDur) % ud.walkDur;
  ud.idle.time = ((st.t * 2.2) % ud.idleDur + ud.idleDur) % ud.idleDur;
  ud.walk.setEffectiveWeight(wWalk);
  ud.idle.setEffectiveWeight(1 - wWalk);
  ud.mixer.update(0);
}
