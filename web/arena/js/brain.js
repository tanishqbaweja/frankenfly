// GR (2026-11-04): the real MaleCNS v1.0 central nervous system (neuropil shells: central brain, both optic lobes and,
// optionally, the nerve cord; Berg et al., Cell 2026, CC BY 4.0; models/malecns/) drawn as a glow inside the fly. The
// shells are placed in the head frame of the NeuroMechFly body (x forward, y left, z up, mm; the head has no joint, so
// the nerve cord rides along in the thorax): MaleCNS axes are x lateral (the fly's right at low x), y dorsal to ventral,
// z brain toward the nerve cord, in micrometres, so fly (x, y, z) = (-z_em, +x_em, -y_em) x scale. The scale fits the
// brain's width (both optic lobes) to `width` mm inside the head capsule (0.75 mm wide with the eyes); the optic lobes
// then sit just under the eyes, as in a real fly, and the nerve cord lands in the ventral thorax (one rigid transform).
// Drawn after the scene with no depth test (it shows through the body): an additive fresnel glow (edges bright).
// While it glows, the head capsule and eyes turn to dark glass (xray(), the x-ray look), so the glow reads as inside.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const VERT = /* glsl */`
varying vec3 vN;
varying vec3 vV;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vN = normalize(normalMatrix * normal);
  vV = isOrthographic ? vec3(0.0, 0.0, 1.0) : normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}`;
const GLOW = /* glsl */`
uniform vec3 uCore;
uniform vec3 uRim;
uniform float uAmount;
uniform float uPow;
uniform float uFill;
varying vec3 vN;
varying vec3 vV;
void main() {
  float f = 1.0 - abs(dot(normalize(vN), normalize(vV)));
  float rim = pow(f, uPow);
  vec3 c = (uCore * uFill * (0.35 + 0.65 * f) + uRim * rim) * uAmount;
  gl_FragColor = vec4(c, 1.0);
}`;

export class BrainGlow {
  // opts: {width (mm), centre: [x, y, z] head frame mm, parts: [...], vnc: 0..1 (the nerve cord's share of the glow),
  //        core, rim, pow, fill}
  constructor(gltf, opts = {}) {
    this.opts = opts;
    const brainParts = ['shell_CB', 'shell_OL(L)', 'shell_OL(R)'];
    const meshes = [];
    gltf.scene.traverse((o) => { if (o.isMesh) meshes.push(o); });
    const nameOf = (o) => o.name || (o.parent && o.parent.name) || '';
    const brain = meshes.filter((o) => brainParts.includes(nameOf(o)));
    const vnc = meshes.filter((o) => nameOf(o) === 'shell_VNC_neuropil');
    const box = new THREE.Box3();
    for (const o of brain) { o.geometry.computeBoundingBox(); box.union(o.geometry.boundingBox); }
    const c = box.getCenter(new THREE.Vector3()), sz = box.getSize(new THREE.Vector3());
    this.emBox = { min: box.min.toArray().map((v) => +v.toFixed(1)), max: box.max.toArray().map((v) => +v.toFixed(1)) };
    const s = (opts.width ?? 0.62) / Math.max(1e-6, sz.x);         // micrometre -> mm, fitted to the brain's width
    this.scale = s;
    const R = new THREE.Matrix4().set(0, 0, -1, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1);
    const ctr = opts.centre || [0.2, 0, 0.08];
    this.M = new THREE.Matrix4().makeTranslation(ctr[0], ctr[1], ctr[2]).multiply(R)
      .multiply(new THREE.Matrix4().makeScale(s, s, s)).multiply(new THREE.Matrix4().makeTranslation(-c.x, -c.y, -c.z));
    const mk = (fill) => new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: GLOW, transparent: true, depthTest: false,
      depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, toneMapped: false,
      uniforms: { uCore: { value: new THREE.Color(opts.core || '#3f9fe8') }, uRim: { value: new THREE.Color(opts.rim || '#cfeeff') },
        uAmount: { value: 0 }, uPow: { value: opts.pow ?? 2.4 }, uFill: { value: fill } } });
    this.brainMat = mk(opts.fill ?? 0.55);
    this.vncMat = mk(opts.fill ?? 0.55);
    this.vncShare = opts.vnc ?? 0;
    this.group = new THREE.Group();
    this.group.name = 'cns-glow';
    const add = (o, mat, M) => {
      const m = new THREE.Mesh(o.geometry, mat);
      m.matrixAutoUpdate = false; m.matrix.copy(M); m.frustumCulled = false; m.renderOrder = 11;
      this.group.add(m);
    };
    for (const o of brain) add(o, this.brainMat, this.M);
    // the dissected CNS was imaged with its neck connective stretched, so the nerve cord is placed on its own: the same
    // scale and turn, then moved by vncOffset (head frame, mm) into the ventral thorax, where it lies in a fly
    const vo = opts.vncOffset || [0, 0, 0];
    const MV = new THREE.Matrix4().makeTranslation(vo[0], vo[1], vo[2]).multiply(this.M);
    if (this.vncShare > 0) for (const o of vnc) add(o, this.vncMat, MV);
    this.group.visible = false;
    this.scene = new THREE.Scene();
    this.holder = new THREE.Group();
    this.holder.matrixAutoUpdate = false;
    this.holder.add(this.group);
    this.scene.add(this.holder);
    this.sizeMM = [+(sz.z * s).toFixed(3), +(sz.x * s).toFixed(3), +(sz.y * s).toFixed(3)];   // x, y, z in the head frame
    this.xrayU = { value: 0 };
    this.xrayMats = [];
  }

  // the head capsule and the eyes turn to dark glass while the brain glows (cloned materials, so the rest of the body
  // keeps its look); returns the clones (they must join the body's depth-only overlay pass)
  xray(fly, segs = ['c_head', 'l_eye', 'r_eye']) {
    const U = this.xrayU, clones = new Map();
    for (const name of segs) {
      const mesh = fly.segMesh && fly.segMesh[name];
      if (!mesh) continue;
      const base = mesh.material;
      if (!clones.has(base)) {
        const m = base.clone();
        const prev = base.onBeforeCompile;
        m.onBeforeCompile = (shader, r) => {
          if (prev) prev.call(base, shader, r);
          shader.uniforms.uXray = U;
          shader.fragmentShader = shader.fragmentShader
            .replace('void main() {', 'uniform float uXray;\nvoid main() {')
            .replace('#include <tonemapping_fragment>', [
              '{',
              '  vec3 xV = isOrthographic ? vec3(0.0, 0.0, 1.0) : normalize(vViewPosition);',
              '  float xf = pow(1.0 - clamp(abs(dot(normal, xV)), 0.0, 1.0), 2.2);',
              '  vec3 glass = vec3(0.020, 0.040, 0.070) + vec3(0.22, 0.42, 0.62) * xf;',
              '  gl_FragColor.rgb = mix(gl_FragColor.rgb, glass, 0.88 * uXray);',
              '}',
              '#include <tonemapping_fragment>'].join('\n'));
        };
        const key = base.customProgramCacheKey ? base.customProgramCacheKey.bind(base) : () => '';
        m.customProgramCacheKey = () => key() + '|xray';
        clones.set(base, m);
        this.xrayMats.push(m);
      }
      mesh.material = clones.get(base);
    }
    return this.xrayMats;
  }

  // follow the head (headMatrix = the c_head node's matrixWorld); amount 0..1 fades the glow, xray 0..1 the glass head
  update(headMatrix, amount, xray = amount) {
    const a = Math.max(0, Math.min(1, amount));
    this.group.visible = a > 0.002;
    this.brainMat.uniforms.uAmount.value = a;
    this.vncMat.uniforms.uAmount.value = a * this.vncShare;
    this.xrayU.value = Math.max(0, Math.min(1, xray));
    this.holder.matrix.copy(headMatrix);
    this.holder.matrixWorldNeedsUpdate = true;
  }

  render(renderer, camera) {
    if (!this.group.visible) return;
    const ac = renderer.autoClear;
    renderer.autoClear = false;
    const layers = camera.layers.mask;
    camera.layers.set(0);
    renderer.render(this.scene, camera);
    camera.layers.mask = layers;
    renderer.autoClear = ac;
  }
}

export async function loadBrain(url, opts = {}) {
  const gltf = await new GLTFLoader().loadAsync(url);
  return new BrainGlow(gltf, opts);
}
