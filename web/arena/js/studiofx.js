// GR (2026-11-04): post passes for the dark studio (GR-3), adapted from focus.js for a perspective camera.
//  1. The scene (layer 0) renders into an HDR target with depth (materials tone-map as on the canvas).
//  2. Prep: each pixel's circle of confusion from a thin lens: coc = K x |depth - focus| / depth (px), K = aperture x
//     H / (2 tan(fov / 2)) / focus; keep spheres (the subject) stay sharp; the background (depth 1) gets the far blur.
//  3. Final: the same halo-free gather blur as focus.js, sRGB output, a soft vignette centred on the subject, and a
//     faint film grain-free dither (deterministic: ordered, from the pixel position) against banding in the dark
//     gradients.
//  4. Overlays: the wings (layer 2) crisp after the blur, depth-tested against the body (layer 1); glints and rings
//     (layer 4) the same.
import * as THREE from 'three';

const VERT = /* glsl */`
varying vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

const PREP = /* glsl */`
uniform sampler2D tColor;
uniform sampler2D tDepth;
uniform mat4 uProjInv;
uniform mat4 uCamWorld;
uniform vec2 uTexel;
uniform float uFocus;
uniform float uK;
uniform float uMax;
uniform float uFar;
uniform vec4 uKeep[4];
varying vec2 vUv;
float cocAt(vec2 uv) {
  float z = texture2D(tDepth, uv).x;
  if (z > 0.999999) return uFar;
  vec4 vp = uProjInv * vec4(uv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0);
  vec3 v = vp.xyz / vp.w;
  float depth = -v.z;
  vec3 wp = (uCamWorld * vec4(v, 1.0)).xyz;
  float keep = 0.0;
  for (int i = 0; i < 4; i++) {
    if (uKeep[i].w > 0.0) keep = max(keep, 1.0 - smoothstep(0.75 * uKeep[i].w, uKeep[i].w, distance(wp, uKeep[i].xyz)));
  }
  float c = uK * abs(depth - uFocus) / max(depth, 1e-4);
  return min(c, uMax) * (1.0 - keep);
}
void main() {
  vec3 col = texture2D(tColor, vUv).rgb;
  float c0 = cocAt(vUv);
  float coc = min(c0, min(min(cocAt(vUv + vec2(uTexel.x, 0.0)), cocAt(vUv - vec2(uTexel.x, 0.0))),
                         min(cocAt(vUv + vec2(0.0, uTexel.y)), cocAt(vUv - vec2(0.0, uTexel.y)))));
  gl_FragColor = vec4(col, coc);
}`;

const FINAL = /* glsl */`
uniform sampler2D tA;
uniform vec2 uRes;
uniform vec2 uCtr;
uniform float uVig;
uniform float uScale;
varying vec2 vUv;
void main() {
  vec4 c0 = texture2D(tA, vUv);
  vec3 col = c0.rgb;
  float r0 = c0.a;
  if (r0 > 14.0 * uScale) {
    float nT = min(160.0, floor(48.0 * (r0 / (14.0 * uScale)) * (r0 / (14.0 * uScale))));
    vec3 acc = col; float ws = 1.0;
    for (int i = 0; i < 160; i++) {
      float fi = float(i) + 0.5;
      if (fi > nT) break;
      float rr = sqrt(fi / nT) * r0;
      float th = fi * 2.3999632;
      vec4 s = texture2D(tA, vUv + vec2(cos(th), sin(th)) * rr / uRes);
      float w = smoothstep(rr - 1.0, rr + 0.25, s.a);
      acc += s.rgb * w; ws += w;
    }
    col = acc / ws;
  } else if (r0 > 0.6) {
    vec3 acc = col; float ws = 1.0;
    for (int i = 0; i < 48; i++) {
      float fi = float(i) + 0.5;
      float rr = sqrt(fi / 48.0) * r0;
      float th = fi * 2.3999632;
      vec4 s = texture2D(tA, vUv + vec2(cos(th), sin(th)) * rr / uRes);
      float w = smoothstep(rr - 1.0, rr + 0.25, s.a);
      acc += s.rgb * w; ws += w;
    }
    col = acc / ws;
  }
  gl_FragColor = vec4(col, 1.0);
  #include <colorspace_fragment>
  float v = uVig * smoothstep(0.2, 1.1, length((gl_FragCoord.xy - uCtr) / uRes.y));
  gl_FragColor.rgb *= 1.0 - v;
  // ordered dither (4x4 Bayer, +-0.5 of an 8-bit step) against banding in the dark gradients; deterministic
  vec2 p = mod(floor(gl_FragCoord.xy), 4.0);
  float b = mod(p.x * 8.0 + p.y * 4.0 + mod(p.x, 2.0) * 2.0 + mod(p.y, 2.0), 16.0);
  float bay = (mod(p.x + 2.0 * p.y, 4.0) * 4.0 + mod(floor(p.x / 2.0) + 2.0 * floor(p.y / 2.0), 4.0)) / 16.0;
  gl_FragColor.rgb += (bay - 0.47) / 255.0;
}`;

export class StudioFX {
  constructor(renderer, W, H, opts = {}) {
    this.r = renderer; this.W = W; this.H = H; this.o = opts;
    const samples = 4;
    this.sceneRT = new THREE.WebGLRenderTarget(W, H, { type: THREE.HalfFloatType, samples,
      depthTexture: new THREE.DepthTexture(W, H, THREE.UnsignedIntType) });
    this.sceneRT.texture.colorSpace = THREE.LinearSRGBColorSpace;
    this.sceneRT.isXRRenderTarget = true;            // keep the materials' tone mapping (see focus.js)
    this.rtA = new THREE.WebGLRenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: false });
    const keep = [0, 1, 2, 3].map(() => new THREE.Vector4());
    this.prep = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: PREP, toneMapped: false, depthTest: false, depthWrite: false,
      uniforms: { tColor: { value: this.sceneRT.texture }, tDepth: { value: this.sceneRT.depthTexture },
        uProjInv: { value: new THREE.Matrix4() }, uCamWorld: { value: new THREE.Matrix4() }, uTexel: { value: new THREE.Vector2(1 / W, 1 / H) },
        uFocus: { value: 10 }, uK: { value: 0 }, uMax: { value: 24 }, uFar: { value: 24 }, uKeep: { value: keep } } });
    this.final = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FINAL, toneMapped: false, depthTest: false, depthWrite: false,
      uniforms: { tA: { value: this.rtA.texture }, uRes: { value: new THREE.Vector2(W, H) }, uCtr: { value: new THREE.Vector2(W / 2, H / 2) },
        uVig: { value: opts.vig ?? 0.3 }, uScale: { value: H / 1080 } } });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.prep);
    this.quad.frustumCulled = false;
    this.fs = new THREE.Scene(); this.fs.add(this.quad);
    this.fsCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  }

  // st: {focus (view depth, mm), aperture (mm), maxBlur (px at 1080p), farBlur (px), keep: [{x,y,z,r}], ctr: {x, y} px (y down),
  //      vig, bodyMaterials, occluderMaterials, overlays (bool)}
  render(scene, camera, st) {
    const r = this.r, s = this.H / 1080;
    const ac = r.autoClear, sAuto = r.shadowMap.autoUpdate;
    camera.layers.set(0);
    r.setRenderTarget(this.sceneRT);
    r.render(scene, camera);
    r.shadowMap.autoUpdate = false;
    const u = this.prep.uniforms;
    u.uProjInv.value.copy(camera.projectionMatrixInverse);
    u.uCamWorld.value.copy(camera.matrixWorld);
    u.uFocus.value = st.focus;
    const K = (st.aperture * this.H) / (2 * Math.tan((camera.fov * Math.PI) / 360)) / Math.max(1e-6, st.focus);
    u.uK.value = K;
    u.uMax.value = (st.maxBlur ?? 24) * s;
    u.uFar.value = (st.farBlur ?? st.maxBlur ?? 24) * s;
    u.uKeep.value.forEach((v, i) => { const k = (st.keep || [])[i]; if (k) v.set(k.x, k.y, k.z, k.r); else v.set(0, 0, 0, 0); });
    this.quad.material = this.prep;
    r.setRenderTarget(this.rtA);
    r.render(this.fs, this.fsCam);
    this.final.uniforms.uCtr.value.set(st.ctr ? st.ctr.x : this.W / 2, st.ctr ? this.H - st.ctr.y : this.H / 2);
    this.final.uniforms.uVig.value = st.vig ?? this.o.vig ?? 0.3;
    this.quad.material = this.final;
    r.setRenderTarget(null);
    r.render(this.fs, this.fsCam);
    // overlays: wings (layer 2) and glints (layer 4), depth-tested against the body (layer 1, depth only)
    const mats = st.bodyMaterials || [];
    for (const m of mats) m.colorWrite = false;
    const bg = scene.background;
    scene.background = null;
    r.autoClear = false;
    camera.layers.set(1);
    camera.layers.enable(2);
    camera.layers.enable(4);
    r.clearDepth();
    r.render(scene, camera);
    r.autoClear = ac;
    scene.background = bg;
    for (const m of mats) m.colorWrite = true;
    camera.layers.set(0);
    r.shadowMap.autoUpdate = sAuto;
  }
}
