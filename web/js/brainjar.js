// The brain jar: the MaleCNS map (166,700 soma positions, neuropil shells, the read-out neurons' surfaces) with our
// code's wires plugged into it. Driven by the arena's sim clock: every flash is a spike in the run's own recording.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { loadBRP, parseBRP } from './brp.js';
import { activity, lowerBound, inWindows } from './clock.js';
import { fetchJSON } from './data.js';

// A pack the page head already started downloading (index.html), taken once; otherwise a normal load.
async function pack(url) {
  const early = globalThis.__early && globalThis.__early[url];
  if (early) delete globalThis.__early[url];
  const buf = early ? await early : null;
  return buf ? parseBRP(buf, url) : loadBRP(url);
}

const COL = {
  map: '#93a2b5', go: '#7fd59b', stop: '#c49af2', jump: '#ef7462', tongue: '#f6c34e', danger: '#7bc7ec',
  motion: '#8ccbf2', mouth_sugar: '#f6c34e', leg_sugar: '#f6c34e', leg_mn: '#a6b0bc', other: '#6e7987',
  hazard: '#ffb020', fly: '#5fe3c6', glass: '#9fd7ff',
};
const FAMILY_ALPHA = { map: 0.06, go: 1, stop: 1, jump: 1, tongue: 1, danger: 0.5, motion: 0.05, mouth_sugar: 0.45,
  leg_sugar: 0.3, leg_mn: 0.14, other: 0.4 };
const FAMILY_SIZE = { map: 1, go: 3.2, stop: 3.2, jump: 3.6, tongue: 3.2, danger: 1.8, motion: 1, mouth_sugar: 1.8,
  leg_sugar: 1.5, leg_mn: 1.2, other: 1.6 };
const MESH_COLOUR = { DNg100_L: COL.go, DNg100_R: COL.go, Foxglove_R: COL.stop, Bluebell_R: COL.stop, MN9_L: COL.tongue,
  GF_L: COL.jump, GF_R: COL.jump };
// single-cell channels -> group (and member index)
const CELL = { GF_L: ['GF_L', 0], GF_R: ['GF_R', 0], DNg100_L: ['DNg100_L', 0], DNg100_R: ['DNg100_R', 0],
  MN9_L: ['MN9_L', 0], MN9_R: ['MN9_R', 0], P9_L: ['P9_L', 0], P9_R: ['P9_R', 0], Foxglove_L: ['Foxglove_L', 0],
  Foxglove_R: ['Foxglove_R', 0], Bluebell_L: ['Bluebell_L', 0], Bluebell_R: ['Bluebell_R', 0],
  BRK_L1: ['BRK_L', 0], BRK_L2: ['BRK_L', 1], BRK_L3: ['BRK_L', 2], BRK_R1: ['BRK_R', 0], BRK_R2: ['BRK_R', 1],
  BRK_R3: ['BRK_R', 2], MDN_L1: ['MDN_L', 0], MDN_L2: ['MDN_L', 1], MDN_R1: ['MDN_R', 0], MDN_R2: ['MDN_R', 1] };
const POP = { LPLC2_L: 'LPLC2_L', LPLC2_R: 'LPLC2_R', LC4_L: 'LC4_L', LC4_R: 'LC4_R' };
const TAU_CELL = 0.06, TAU_POP = 0.09;
const PULSE_SPEED = 900;   // um per wall-clock second (illustrative; a real spike crosses the axon in about 1 ms)

function hash(i) { let x = (i + 0x9e3779b9) | 0; x = Math.imul(x ^ (x >>> 16), 0x85ebca6b); x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35); return ((x ^ (x >>> 16)) >>> 0) / 4294967296; }

export class BrainJar {
  constructor(canvas, tagsEl, { reducedMotion = false } = {}) {
    this.canvas = canvas;
    this.tagsEl = tagsEl;
    // visual annotations, hidden by opacity only: a screen reader listed every "firing" tag even with nothing firing
    // (the read-outs' label and the announcements carry the same facts)
    if (tagsEl) tagsEl.setAttribute('aria-hidden', 'true');
    this.reduced = reducedMotion;
    this.neuro = null;
    this.wires = { walk: 'plugged', senses: 'plugged' };
    this.lastT = null;
    this.ready = false;
    this.cables = {};
    this.tags = {};
  }

  async init(onProgress) {
    const [som, shells, ro, groups] = await Promise.all([
      pack('data/brain/somata.brp'), pack('data/brain/shells.brp'), pack('data/brain/readouts.brp'),
      fetchJSON('data/brain/groups.json')]);
    if (onProgress) onProgress(1);
    this.groups = groups.groups;
    const r = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    r.setClearColor(0x05080b, 1);
    this.renderer = r;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.1, 200);

    // EM um -> scene: x -> X, posterior (z) -> down, ventral (y) -> toward the camera; 1 unit = 100 um
    let mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    for (const p of shells.meta.parts) {
      const a = shells.a[p.name + '_pos'];
      for (let i = 0; i < a.length; i += 3) for (let k = 0; k < 3; k++) { mn[k] = Math.min(mn[k], a[i + k]); mx[k] = Math.max(mx[k], a[i + k]); }
    }
    this.c = mn.map((v, k) => (v + mx[k]) / 2);
    this.em = (x, y, z, out = new THREE.Vector3()) => out.set((x - this.c[0]) / 100, -(z - this.c[2]) / 100, (y - this.c[1]) / 100);

    this._buildShells(shells);
    this._buildSomata(som);
    this._buildReadouts(ro);
    this._buildCables();

    const controls = new OrbitControls(this.camera, this.canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.enablePan = false;
    controls.minDistance = 6;
    controls.maxDistance = 40;
    controls.autoRotate = !this.reduced;
    controls.autoRotateSpeed = 0.55;
    controls.target.set(0, 0.6, 0);
    this.camera.position.set(-9.0, 2.8, -14.9);
    controls.addEventListener('start', () => { controls.autoRotate = false; clearTimeout(this._ar); });
    controls.addEventListener('end', () => { clearTimeout(this._ar); if (!this.reduced) this._ar = setTimeout(() => { controls.autoRotate = true; }, 6000); });
    this.controls = controls;

    this._resize();
    new ResizeObserver(() => this._resize()).observe(this.canvas);
    this.clock = new THREE.Clock();
    this.ready = true;
    this._loop();
  }

  _resize() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.fov = w / h < 0.85 ? 38 : 30;
    this.camera.updateProjectionMatrix();
    this.somaMat.uniforms.uScale.value = h * (this.renderer.getPixelRatio()) * 0.5;
    if (this.glowMat) this.glowMat.uniforms.uScale.value = h * this.renderer.getPixelRatio() * 0.5;
  }

  _buildShells(shells) {
    const mat = (colour, op, pow) => new THREE.ShaderMaterial({
      uniforms: { uCol: { value: new THREE.Color(colour) }, uOp: { value: op }, uPow: { value: pow } },
      vertexShader: `varying vec3 vN; varying vec3 vV;
        void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.0); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
      fragmentShader: `uniform vec3 uCol; uniform float uOp; uniform float uPow; varying vec3 vN; varying vec3 vV;
        void main(){ float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), uPow);
          gl_FragColor = vec4(uCol * (0.05 + 1.25 * f) * uOp, 1.0); }`,
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    });
    const look = { CB: [COL.glass, 0.5, 2.4], OL_L: [COL.glass, 0.42, 2.6], OL_R: [COL.glass, 0.42, 2.6], VNC: ['#86b9d6', 0.34, 2.6], CV: ['#86b9d6', 0.3, 2.6] };
    this.shellGroup = new THREE.Group();
    for (const p of shells.meta.parts) {
      const pos = shells.a[p.name + '_pos'], nrm = shells.a[p.name + '_nrm'], idx = shells.a[p.name + '_idx'];
      const P = new Float32Array(pos.length), N = new Float32Array(nrm.length);
      const v = new THREE.Vector3();
      for (let i = 0; i < pos.length; i += 3) {
        this.em(pos[i], pos[i + 1], pos[i + 2], v); P[i] = v.x; P[i + 1] = v.y; P[i + 2] = v.z;
        N[i] = nrm[i] / 127; N[i + 1] = -nrm[i + 2] / 127; N[i + 2] = nrm[i + 1] / 127;
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(P, 3));
      g.setAttribute('normal', new THREE.BufferAttribute(N, 3));
      g.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1));
      const [c, op, pw] = look[p.name] || [COL.glass, 0.4, 2.5];
      const m = new THREE.Mesh(g, mat(c, op, pw));
      m.renderOrder = 1;
      this.shellGroup.add(m);
    }
    this.scene.add(this.shellGroup);
  }

  _buildSomata(som) {
    const pos = som.a.pos, fam = som.a.family, n = fam.length, step = som.meta.pos_step_um;
    this.families = som.meta.families;
    const P = new Float32Array(n * 3), F = new Float32Array(n);
    const v = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      this.em(pos[3 * i] * step, pos[3 * i + 1] * step, pos[3 * i + 2] * step, v);
      P[3 * i] = v.x; P[3 * i + 1] = v.y; P[3 * i + 2] = v.z; F[i] = fam[i];
    }
    this.somaPos = P;
    this.actFly = new Float32Array(n);
    this.actOurs = new Float32Array(n);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(P, 3));
    g.setAttribute('fam', new THREE.BufferAttribute(F, 1));
    this.aFly = new THREE.BufferAttribute(this.actFly, 1).setUsage(THREE.DynamicDrawUsage);
    this.aOurs = new THREE.BufferAttribute(this.actOurs, 1).setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('actFly', this.aFly);
    g.setAttribute('actOurs', this.aOurs);
    const fams = this.families;
    const cols = fams.map((f) => new THREE.Color(COL[f] || COL.other));
    const alphas = fams.map((f) => FAMILY_ALPHA[f] ?? 0.3);
    const sizes = fams.map((f) => FAMILY_SIZE[f] ?? 1);
    this.somaMat = new THREE.ShaderMaterial({
      uniforms: { uCol: { value: cols }, uA: { value: alphas }, uSize: { value: sizes }, uScale: { value: 400 },
        uHaz: { value: new THREE.Color(COL.hazard) }, uBase: { value: 0.022 }, uReveal: { value: 1 }, uFill: { value: 0 } },
      vertexShader: `attribute float fam; attribute float actFly; attribute float actOurs;
        uniform vec3 uCol[${fams.length}]; uniform float uA[${fams.length}]; uniform float uSize[${fams.length}];
        uniform float uScale; uniform float uBase; uniform vec3 uHaz; uniform float uReveal; uniform float uFill;
        varying vec3 vC;
        void main(){
          int f = int(fam + 0.5);
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          float a = clamp(actFly, 0.0, 3.0), o = clamp(actOurs, 0.0, 2.0);
          // uFill: a steady glow while the brain is being assembled (no flashes: a flash always means a spike)
          vec3 c = uCol[f] * (uA[f] + uFill * 0.32 + a * 1.4) + uHaz * o * 0.9;
          // assembling: each neuron appears once the reveal passes its own random threshold (a reveal, not activity)
          uint x = uint(gl_VertexID);
          x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u;
          float h = float(x & 0xffffffu) / 16777216.0;
          float shown = smoothstep(h, h + 0.02, uReveal);
          vC = c * shown;
          float s = uSize[f] * (1.0 + a * 1.6 + o * 0.8);
          gl_PointSize = shown > 0.0 ? max(1.0, uBase * s * uScale / -mv.z) : 0.0;
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `varying vec3 vC;
        void main(){ vec2 d = gl_PointCoord - 0.5; float r = dot(d, d); if (r > 0.25) discard;
          float k = smoothstep(0.25, 0.0, r); gl_FragColor = vec4(vC * k, 1.0); }`,
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    });
    this.points = new THREE.Points(g, this.somaMat);
    this.points.renderOrder = 2;
    this.scene.add(this.points);
  }

  _buildReadouts(ro) {
    const { pos, nrm, idx, neuron, dist } = ro.a;
    const n = neuron.length;
    const P = new Float32Array(n * 3), N = new Float32Array(n * 3), NI = new Float32Array(n), D = new Float32Array(dist);
    const v = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      this.em(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], v);
      P[3 * i] = v.x; P[3 * i + 1] = v.y; P[3 * i + 2] = v.z;
      N[3 * i] = nrm[3 * i] / 127; N[3 * i + 1] = -nrm[3 * i + 2] / 127; N[3 * i + 2] = nrm[3 * i + 1] / 127;
      NI[i] = neuron[i];
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(P, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(N, 3));
    g.setAttribute('nid', new THREE.BufferAttribute(NI, 1));
    g.setAttribute('dist', new THREE.BufferAttribute(D, 1));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1));
    this.roNeurons = ro.meta.neurons;
    const K = this.roNeurons.length;
    this.roAct = new Float32Array(K);
    this.roPulse = new Float32Array(K * 3).fill(99);   // ages (wall s) of the last three spike pulses per neuron
    this.roPulseWall = this.roNeurons.map(() => []);
    this.roMat = new THREE.ShaderMaterial({
      uniforms: {
        uCol: { value: this.roNeurons.map((x) => new THREE.Color(MESH_COLOUR[x.label] || COL.other)) },
        uAct: { value: this.roAct }, uPulse: { value: this.roPulse }, uSpeed: { value: PULSE_SPEED },
      },
      vertexShader: `attribute float nid; attribute float dist; varying float vN; varying float vD; varying vec3 vNor; varying vec3 vV;
        void main(){ vN = nid; vD = dist; vec4 mv = modelViewMatrix * vec4(position, 1.0); vNor = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
      fragmentShader: `uniform vec3 uCol[${K}]; uniform float uAct[${K}]; uniform float uPulse[${K * 3}]; uniform float uSpeed;
        varying float vN; varying float vD; varying vec3 vNor; varying vec3 vV;
        void main(){
          int k = int(vN + 0.5);
          vec3 c = uCol[k];
          float rim = pow(1.0 - abs(dot(normalize(vNor), normalize(vV))), 1.8);
          float a = clamp(uAct[k], 0.0, 3.0);
          float lit = 0.20 + 0.55 * rim + a * 1.25;
          float p = 0.0;
          for (int j = 0; j < 3; j++) {
            float age = uPulse[k * 3 + j];
            float front = age * uSpeed;
            float w = 26.0 + age * 40.0;
            float x = (vD - front) / w;
            p += exp(-x * x) * max(0.0, 1.0 - age / 1.6);
          }
          vec3 col = c * lit + mix(c, vec3(1.0), 0.55) * p * 1.6;
          gl_FragColor = vec4(col, 1.0);
        }`,
    });
    this.readouts = new THREE.Mesh(g, this.roMat);
    this.readouts.renderOrder = 0;
    this.scene.add(this.readouts);
    // a glow at each read-out neuron's soma that flares with its activity (drawn over the glass, no depth test)
    this.roSoma = this.roNeurons.map((x) => this.em(x.soma[0], x.soma[1], x.soma[2]));
    const GP = new Float32Array(K * 3), GI = new Float32Array(K);
    this.roSoma.forEach((v, i) => { GP[3 * i] = v.x; GP[3 * i + 1] = v.y; GP[3 * i + 2] = v.z; GI[i] = i; });
    const gg = new THREE.BufferGeometry();
    gg.setAttribute('position', new THREE.BufferAttribute(GP, 3));
    gg.setAttribute('gid', new THREE.BufferAttribute(GI, 1));
    this.glowMat = new THREE.ShaderMaterial({
      uniforms: { uCol: this.roMat.uniforms.uCol, uAct: this.roMat.uniforms.uAct, uScale: { value: 400 } },
      vertexShader: `attribute float gid; uniform float uAct[${K}]; uniform vec3 uCol[${K}]; uniform float uScale;
        varying vec3 vC; varying float vA;
        void main(){ int k = int(gid + 0.5); float a = clamp(uAct[k], 0.0, 3.0);
          vec4 mv = modelViewMatrix * vec4(position, 1.0); vC = uCol[k]; vA = min(1.0, a * 0.7);
          gl_PointSize = (10.0 + a * 46.0) * uScale * 0.03 / -mv.z; gl_Position = projectionMatrix * mv; }`,
      fragmentShader: `varying vec3 vC; varying float vA;
        void main(){ float d = length(gl_PointCoord - 0.5) * 2.0; float g = exp(-d * d * 3.5) + 0.6 * exp(-d * d * 28.0);
          gl_FragColor = vec4(mix(vC, vec3(1.0), 0.35 * exp(-d * d * 28.0)) * g * vA * 1.4, 1.0); }`,
      transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending,
    });
    this.glow = new THREE.Points(gg, this.glowMat);
    this.glow.renderOrder = 5;
    this.scene.add(this.glow);
    // labels that appear on a read-out group while it fires
    const fire = [['GF', 'escape neuron fired', ['GF_L', 'GF_R'], COL.jump], ['MN9', 'tongue neuron firing', ['MN9_L'], COL.tongue],
      ['DNg100', 'walking neurons firing', ['DNg100_L', 'DNg100_R'], COL.go], ['STOP', 'stop candidates firing', ['Foxglove_R', 'Bluebell_R'], COL.stop]];
    this.fireTags = fire.map(([key, text, labels, colour]) => {
      const el = document.createElement('div');
      el.className = 'jar-tag fire';
      el.style.color = colour; el.style.opacity = 0;
      el.textContent = text;
      this.tagsEl.appendChild(el);
      return { key, el, ks: labels.map((l) => this.roNeurons.findIndex((x) => x.label === l)).filter((k) => k >= 0) };
    });
  }

  _centroid(names) {
    const v = new THREE.Vector3(), acc = new THREE.Vector3();
    let n = 0;
    for (const nm of names) {
      const g = this.groups[nm];
      if (!g) continue;
      this.em(g.centroid[0], g.centroid[1], g.centroid[2], v); acc.add(v); n++;
    }
    return n ? acc.multiplyScalar(1 / n) : acc;
  }

  _buildCables() {
    const defs = {
      danger: { to: this._centroid(['LPLC2_R', 'LC4_R']), from: new THREE.Vector3(-7.4, 3.6, 1.2), label: 'DANGER · our shortcut' },
      eyes: { to: this._centroid(['T4T5_column1385_R']), from: new THREE.Vector3(-7.6, 1.7, -1.4), label: 'EYES · our eye model' },
      sugar: { to: this._centroid(['mouth_sugar_L', 'mouth_sugar_R']), from: new THREE.Vector3(-7.2, -0.6, 2.0), label: 'SUGAR · our coin rule' },
      walk: { to: this._centroid(['legMN_L2', 'legMN_R2', 'legMN_L1', 'legMN_R1']), from: new THREE.Vector3(-6.8, -4.4, 1.6), label: 'WALK · our walking program' },
    };
    this.cableGroup = new THREE.Group();
    for (const [key, d] of Object.entries(defs)) {
      const mid1 = d.from.clone().lerp(d.to, 0.33).add(new THREE.Vector3(0, -0.9, 0.6));
      const mid2 = d.from.clone().lerp(d.to, 0.72).add(new THREE.Vector3(0, -0.4, 0.3));
      const curve = new THREE.CatmullRomCurve3([d.from, mid1, mid2, d.to]);
      const geo = new THREE.TubeGeometry(curve, 160, 0.055, 10, false);
      const mat = new THREE.ShaderMaterial({
        uniforms: { uTime: { value: 0 }, uDrive: { value: 0 }, uCut: { value: 0 }, uPresent: { value: 1 },
          uHaz: { value: new THREE.Color(COL.hazard) }, uDark: { value: new THREE.Color('#2a1d05') } },
        vertexShader: `varying vec2 vUv; varying vec3 vNor; varying vec3 vV;
          void main(){ vUv = uv; vec4 mv = modelViewMatrix * vec4(position, 1.0); vNor = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
        fragmentShader: `uniform float uTime; uniform float uDrive; uniform float uCut; uniform float uPresent; uniform vec3 uHaz; uniform vec3 uDark;
          varying vec2 vUv; varying vec3 vNor; varying vec3 vV;
          void main(){
            float u = vUv.x;
            float cutAt = 0.55;
            float gap = uCut * 0.5;
            if (u < cutAt && u > cutAt - gap) discard;          // the source side pulls back out of the jar
            float stub = (uCut > 0.0 && u >= cutAt) ? 1.0 : 0.0;
            float stripes = step(0.5, fract(u * 46.0 - vUv.y * 0.0));
            vec3 base = mix(uDark, uHaz, stripes);
            float shade = 0.45 + 0.55 * max(0.0, dot(normalize(vNor), normalize(vec3(0.3, 0.6, 0.8))));
            float rim = pow(1.0 - abs(dot(normalize(vNor), normalize(vV))), 2.0);
            vec3 col = base * shade + uHaz * rim * 0.25;
            float pulse = 0.0;
            if (uDrive > 0.0) { float ph = fract(u * 6.0 - uTime * 1.6); pulse = smoothstep(0.0, 0.08, ph) * smoothstep(0.32, 0.08, ph) * uDrive; }
            col += vec3(1.0, 0.85, 0.5) * pulse * 1.3;
            if (stub > 0.5) { col = mix(col, vec3(0.16, 0.18, 0.2), 0.75 * uCut); if (fract(u * 23.0) > 0.55) discard; }
            if (uCut > 0.0 && u < cutAt - gap) col *= (1.0 - 0.6 * uCut);
            gl_FragColor = vec4(col * uPresent, 1.0);
            if (uPresent < 0.02) discard;
          }`,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = 3;
      this.cableGroup.add(mesh);
      const plug = new THREE.Mesh(new THREE.SphereGeometry(0.11, 18, 12), new THREE.MeshBasicMaterial({ color: COL.hazard }));
      plug.position.copy(d.to);
      this.cableGroup.add(plug);
      this.cables[key] = { mesh, mat, plug, curve, cut: 0, cutTarget: 0, present: 1, presentTarget: 1, label: d.label, tagAt: curve.getPoint(0.18) };
      const tag = document.createElement('div');
      tag.className = 'jar-tag ours';
      tag.textContent = d.label;
      this.tagsEl.appendChild(tag);
      this.tags[key] = tag;
    }
    const fly = document.createElement('div');
    fly.className = 'jar-tag fly';
    fly.textContent = 'its walking neurons decide';
    fly.style.opacity = 0;
    this.tagsEl.appendChild(fly);
    this.tags.flyWalk = fly;
    this.flyWalkAt = this._centroid(['DNg100_L', 'DNg100_R']);
    this.scene.add(this.cableGroup);
  }

  /** Our code's wires for the current switchboard state and run (eyes and sugar depend on the run). */
  setWires({ walk, senses }, neuro) {
    this.wires = { walk, senses };
    const c = this.cables;
    c.walk.cutTarget = walk === 'cut' ? 1 : 0;
    c.danger.cutTarget = senses === 'cut' ? 1 : 0;
    const hasEyes = neuro ? !!(neuro.inputs && neuro.inputs.sky && neuro.inputs.sky.length) : senses === 'cut' || walk === 'cut';
    c.eyes.presentTarget = hasEyes ? 1 : 0;
    c.sugar.cutTarget = 0;
    this.tags.sugar.textContent = senses === 'cut' ? 'SUGAR · mouthparts and feet only' : 'SUGAR · any touch counts';
    this.tags.danger.textContent = senses === 'cut' ? 'DANGER shortcut · cut' : 'DANGER · our shortcut';
    this.tags.walk.textContent = walk === 'cut' ? 'WALK program · cut' : 'WALK · our walking program';
  }

  setRun(neuro) {
    this.neuro = neuro;
    this.lastT = null;
    for (const w of this.roPulseWall) w.length = 0;
    // per-run lookups: single-cell channels -> soma index; population channels -> member list
    this.cellMap = [];
    this.popMap = [];
    const ch = neuro ? neuro.channels : {};
    for (const [name, arr] of Object.entries(ch)) {
      if (CELL[name]) {
        const [g, k] = CELL[name];
        const G = this.groups[g];
        if (G && G.idx[k] !== undefined) this.cellMap.push({ arr, idx: G.idx[k] });
      } else if (POP[name]) {
        const G = this.groups[POP[name]];
        if (G) this.popMap.push({ arr, idx: G.idx, salt: name.length * 7919 });
      }
    }
    this.roChannels = this.roNeurons.map((x) => ch[x.label] || []);
    this.inputs = neuro ? neuro.inputs || {} : {};
    this.inputCells = {
      sugar_mouth: [...(this.groups.mouth_sugar_L?.idx || []), ...(this.groups.mouth_sugar_R?.idx || [])],
      sugar_leg: [...(this.groups.leg_sugar_L?.idx || []), ...(this.groups.leg_sugar_R?.idx || [])],
      danger: [...(this.groups.LPLC2_R?.idx || []), ...(this.groups.LC4_R?.idx || []), ...(this.groups.LPLC2_L?.idx || []), ...(this.groups.LC4_L?.idx || [])],
      eyes: this.groups.T4T5_column1385_R?.idx || [],
    };
    this._clearAct();
  }

  _clearAct() {
    this.actFly.fill(0); this.actOurs.fill(0);
    this._dirty = new Set();
    this.aFly.needsUpdate = true; this.aOurs.needsUpdate = true;
  }

  /** Live mode (the Operating Table): activity comes from the live engine, not from a recording. Cells our electrodes
   * drive glow in our hazard colour; every other cell in its family colour. meta: live.json. */
  setLive(meta) {
    this.live = true;
    this.neuro = null;
    this.roIdx = this.roNeurons.map((x) => (this.groups[x.label] ? this.groups[x.label].idx[0] : -1));
    this.liveRo = new Float32Array(this.roNeurons.length);
    this.electrodeOf = new Int8Array(this.actFly.length).fill(-1);
    Object.keys(meta.electrodes).forEach((k, j) => { for (const i of meta.electrodes[k].idx) this.electrodeOf[i] = j; });
    if (meta.stripes) for (const i of meta.stripes.idx) this.electrodeOf[i] = 15;   // T4/T5: our eye model's input
    const c = this.cables;
    c.eyes.presentTarget = 0; c.walk.presentTarget = 0;
    c.danger.cutTarget = 0; c.sugar.cutTarget = 0;
    c.danger.presentTarget = 0; c.sugar.presentTarget = 0;
    this.liveDrive = { danger: 0, sugar: 0, eyes: 0, walk: 0 };
    this._clearAct();
  }

  /** Cells of the "any cell type" electrode: shown as ours (hazard colour) when they fire. */
  setLiveCustom(idx) {
    const el = this.electrodeOf;
    for (const i of this._customIdx || []) el[i] = this._customWas.get(i);
    this._customIdx = idx || [];
    this._customWas = new Map(this._customIdx.map((i) => [i, el[i]]));
    for (const i of this._customIdx) el[i] = 14;
  }

  /** Which electrodes are on ({ key: hz }): our cables plug in while they drive the brain. */
  setLiveElectrodes(on) {
    const any = (keys) => keys.some((k) => (on[k] || 0) > 0);
    const danger = any(['danger_L', 'danger_R']), taste = any(['sugar_mouth', 'sugar_leg', 'bitter']);
    this.cables.danger.presentTarget = danger ? 1 : 0;
    this.cables.sugar.presentTarget = taste ? 1 : 0;
    this.tags.danger.textContent = 'DANGER cells · our electrode';
    this.tags.sugar.textContent = any(['bitter']) && !any(['sugar_mouth', 'sugar_leg']) ? 'BITTER cells · our electrode'
      : any(['bitter']) ? 'SUGAR + BITTER · our electrodes' : 'SUGAR cells · our electrode';
    const eyes = (on.stripes || 0) > 0;
    this.cables.eyes.presentTarget = eyes ? 1 : 0;
    this.tags.eyes.textContent = 'EYES · our eye model, played back';
    this.liveDrive = { danger: danger ? 1 : 0, sugar: taste ? 1 : 0, eyes: eyes ? 1 : 0, walk: 0 };
  }

  /** One window of live spike counts per neuron (graph order). */
  pushLive(counts) {
    const fly = this.actFly, ours = this.actOurs, el = this.electrodeOf;
    for (let i = 0; i < counts.length; i++) {
      const c = counts[i];
      if (c === 0) continue;
      if (el[i] >= 0) ours[i] = Math.min(2, ours[i] + c * 0.8);
      else fly[i] = Math.min(3, fly[i] + c * 0.9);
    }
    const wall = this.clock ? this.clock.elapsedTime : 0;
    for (let k = 0; k < this.roNeurons.length; k++) {
      const gi = this.roIdx[k];
      if (gi < 0 || !counts[gi]) continue;
      this.liveRo[k] = Math.min(3, this.liveRo[k] + counts[gi] * 0.55);
      const w = this.roPulseWall[k]; w.push(wall); if (w.length > 3) w.shift();
    }
  }

  clearLive() { this._clearAct(); if (this.liveRo) this.liveRo.fill(0); for (const w of this.roPulseWall) w.length = 0; }

  /** Skip rendering while the jar's view is hidden. */
  setPaused(p) { this.paused = !!p; }

  /** Assembling: show this fraction (0..1) of the neurons, each at its own random threshold, with a steady fill glow. */
  setReveal(x) {
    if (!this.somaMat) return;
    this.somaMat.uniforms.uReveal.value = Math.max(0, Math.min(1, x));
    if (!this._fillOut) this.somaMat.uniforms.uFill.value = 1;
  }

  /** Assembled: the fill glow fades out, so that from here on only spikes light a neuron. */
  endAssembly() { this._fillOut = true; if (this.somaMat) this.somaMat.uniforms.uReveal.value = 1; }

  /** Called every animation frame with the arena clock (sim seconds) or null when nothing plays. */
  update(t) {
    this._t = t;
  }

  _frame(wall, dt) {
    const t = this._t;
    // cables: ease cut / presence
    const ease = 1 - Math.exp(-dt * 4);
    for (const c of Object.values(this.cables)) {
      c.cut += (c.cutTarget - c.cut) * ease;
      c.present += (c.presentTarget - c.present) * ease;
      c.mat.uniforms.uCut.value = c.cut < 0.002 ? 0 : c.cut;
      c.mat.uniforms.uPresent.value = c.present;
      c.mat.uniforms.uTime.value = wall;
      c.plug.visible = c.present > 0.05;
      c.plug.material.color.set(c.cut > 0.5 ? '#3a4552' : COL.hazard);
      c.mesh.visible = c.present > 0.02;
    }
    // activity from the run's own spikes
    for (const i of this._dirty || []) { this.actFly[i] = 0; this.actOurs[i] = 0; }
    this._dirty = new Set();
    const drive = { danger: 0, sugar: 0, eyes: 0, walk: 0 };
    if (this._fillOut && this.somaMat.uniforms.uFill.value > 0) {
      this.somaMat.uniforms.uFill.value = Math.max(0, this.somaMat.uniforms.uFill.value - dt / 1.6);
    }
    if (this.live) {
      // live: decay the activity pushed by pushLive()
      const k = Math.exp(-dt / 0.14), fly = this.actFly, ours = this.actOurs;
      for (let i = 0; i < fly.length; i++) {
        if (fly[i] !== 0) fly[i] = fly[i] > 0.004 ? fly[i] * k : 0;
        if (ours[i] !== 0) ours[i] = ours[i] > 0.004 ? ours[i] * k : 0;
      }
      const kr = Math.exp(-dt / 0.1);
      for (let j = 0; j < this.roNeurons.length; j++) { this.liveRo[j] *= kr; this.roAct[j] = this.liveRo[j]; }
      Object.assign(drive, this.liveDrive);
    } else if (this.neuro && t !== null && t !== undefined) {
      const back = this.lastT !== null && t < this.lastT - 1e-6;
      if (back) for (const w of this.roPulseWall) w.length = 0;
      for (const { arr, idx } of this.cellMap) {
        const a = activity(arr, t, TAU_CELL);
        if (a > 0.003) { this.actFly[idx] = Math.min(3, a); this._dirty.add(idx); }
      }
      for (const { arr, idx, salt } of this.popMap) {
        const i1 = lowerBound(arr, t + 1e-12), i0 = lowerBound(arr, t - 5 * TAU_POP);
        for (let i = i0; i < i1; i++) {
          const cell = idx[Math.floor(hash(i * 31 + salt) * idx.length)];
          const a = Math.exp(-(t - arr[i]) / TAU_POP);
          this.actFly[cell] = Math.min(3, this.actFly[cell] + a);
          this._dirty.add(cell);
        }
      }
      // our inputs: cells our code drives flicker in hazard colour while the input is on
      const flick = (cells, frac, amt) => {
        const k = Math.max(1, Math.floor(cells.length * frac));
        for (let j = 0; j < k; j++) {
          const cell = cells[Math.floor(Math.random() * cells.length)];
          this.actOurs[cell] = amt; this._dirty.add(cell);
        }
      };
      const I = this.inputs;
      const dangerOn = (I.danger_L && inWindows(I.danger_L, t)) || (I.danger_R && inWindows(I.danger_R, t));
      if (dangerOn) { drive.danger = 1; flick(this.inputCells.danger, 0.08, 0.9); }
      const sugarOn = (I.sugar_mouth && inWindows(I.sugar_mouth, t)) || (I.sugar_leg && inWindows(I.sugar_leg, t));
      if (sugarOn) { drive.sugar = 1; if (I.sugar_mouth && inWindows(I.sugar_mouth, t)) flick(this.inputCells.sugar_mouth, 0.5, 1.2); if (I.sugar_leg && inWindows(I.sugar_leg, t)) flick(this.inputCells.sugar_leg, 0.4, 1); }
      if (I.sky && I.sky.length) { drive.eyes = inWindows(I.sky, t) ? 1 : 0.35; flick(this.inputCells.eyes, drive.eyes > 0.5 ? 0.6 : 0.2, 1); }
      drive.walk = this.wires.walk === 'plugged' ? 1 : 0;   // with WALK cut the program runs on its neurons' say-so
      // read-out meshes
      for (let k = 0; k < this.roNeurons.length; k++) {
        const arr = this.roChannels[k];
        this.roAct[k] = Math.min(3, activity(arr, t, TAU_CELL));
        if (this.lastT !== null && !back && t > this.lastT) {
          const i0 = lowerBound(arr, this.lastT + 1e-12), i1 = lowerBound(arr, t + 1e-12);
          if (i1 > i0) { const w = this.roPulseWall[k]; w.push(wall); if (w.length > 3) w.shift(); }
        }
      }
      this.lastT = t;
    } else {
      this.roAct.fill(0);
    }
    for (let k = 0; k < this.roNeurons.length; k++) {
      const w = this.roPulseWall[k];
      for (let j = 0; j < 3; j++) this.roPulse[k * 3 + j] = j < w.length ? wall - w[w.length - 1 - j] : 99;
    }
    this.aFly.needsUpdate = true; this.aOurs.needsUpdate = true;
    for (const [k, c] of Object.entries(this.cables)) c.mat.uniforms.uDrive.value = c.cut > 0.5 ? 0 : (drive[k] || 0);
    this._placeTags();
  }

  _placeTags() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    const top = this.canvas.parentElement.offsetTop;   // the stage sits below the header and the (wrapping) legend
    const v = new THREE.Vector3();
    const put = (el, p, opacity) => {
      v.copy(p).project(this.camera);
      let x = (v.x * 0.5 + 0.5) * w, y = (-v.y * 0.5 + 0.5) * h + top;
      const half = (el.offsetWidth || 120) / 2 + 8;
      x = Math.max(half, Math.min(w - half, x));      // keep the tag inside the panel
      // tags hang above their anchor (translate -100%), so keep the whole tag inside the stage, clear of the legend
      // and of the credit line along the stage's bottom edge
      y = Math.max(top + (el.offsetHeight || 18) + 6, Math.min(top + h - 24, y));
      el.style.left = `${x}px`; el.style.top = `${y}px`;
      el.style.opacity = v.z < 1 && opacity > 0.02 ? opacity : 0;
    };
    // every visible tag, so a firing label steps around the fixed ones (cables, "its walking neurons decide")
    const placed = [];
    const keep = (el) => { if (parseFloat(el.style.opacity) > 0.02) placed.push({ x: parseFloat(el.style.left), y: parseFloat(el.style.top), w: el.offsetWidth || 120, h: el.offsetHeight || 18 }); };
    for (const [k, c] of Object.entries(this.cables)) {
      const el = this.tags[k];
      el.classList.toggle('cut', c.cut > 0.5);
      put(el, c.tagAt, c.present);
      keep(el);
    }
    put(this.tags.flyWalk, this.flyWalkAt, this.cables.walk.cutTarget ? this.cables.walk.cut : 0);   // plugged: gone at once
    keep(this.tags.flyWalk);
    const minY = top + 24, maxY = top + h - 24;
    for (const f of this.fireTags || []) {
      let best = -1, act = 0;
      for (const k of f.ks) if (this.roAct[k] > act) { act = this.roAct[k]; best = k; }
      if (best < 0 || act < 0.08) { f.el.style.opacity = 0; continue; }
      put(f.el, this.roSoma[best].clone().add(new THREE.Vector3(0, 0.55, 0)), Math.min(1, act * 0.9));
      // neighbouring tags (the tongue neuron and the stop candidates sit close together, and the walking neurons under
      // their own fixed tag): step above the tag in the way, or below it where there is no room above; never overlap
      const x = parseFloat(f.el.style.left), w = f.el.offsetWidth || 120, h = f.el.offsetHeight || 18;
      const free = (yy) => !placed.some((p) => Math.abs(p.x - x) < (p.w + w) / 2 + 4 && Math.abs(p.y - yy) < (p.h + h) / 2 + 2);
      let y = parseFloat(f.el.style.top);
      if (!free(y)) {
        let up = y, down = y;
        for (let g = 0; g < placed.length + 1 && !free(up); g++) { const hit = placed.find((p) => Math.abs(p.x - x) < (p.w + w) / 2 + 4 && Math.abs(p.y - up) < (p.h + h) / 2 + 2); up = hit.y - hit.h - 4; }
        for (let g = 0; g < placed.length + 1 && !free(down); g++) { const hit = placed.find((p) => Math.abs(p.x - x) < (p.w + w) / 2 + 4 && Math.abs(p.y - down) < (p.h + h) / 2 + 2); down = hit.y + h + 4; }
        y = free(up) && up >= minY + h ? up : Math.min(down, maxY);
      }
      f.el.style.top = `${y}px`;
      placed.push({ x, y, w, h });
    }
  }

  /** Draw at most one frame every `ms` (0: every display frame). The live table caps a GPU that falls behind. */
  setFrameCap(ms) { this.frameCap = ms || 0; }

  _loop() {
    let last = 0;
    const tick = (now = performance.now()) => {
      this._raf = requestAnimationFrame(tick);
      if (this.paused) { this.clock.getDelta(); return; }
      if (this.frameCap && now - last < this.frameCap - 1) return;   // skipped: the next frame's dt covers this one
      last = now;
      const dt = Math.min(0.1, this.clock.getDelta());
      const wall = this.clock.elapsedTime;
      this.controls.update();
      this._frame(wall, dt);
      this.renderer.render(this.scene, this.camera);
    };
    tick();
  }
}
