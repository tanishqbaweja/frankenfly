// Post chain. The scene renders linear HDR light at ss x the output size (ss = 2: supersampling) into a half-float
// target (MSAA 4x when the GPU allows it, plus a depth texture). Then, at the output size:
//  1. resolve  ss x ss box filter; the circle of confusion of opaque surfaces from the depth (additive layers carry
//              their own depth of field: ribbon width / point size grow with their CoC)
//  2. dof      halo-free gather blur (Vogel disc, a sample counts only where its own CoC reaches the pixel)
//  3. bloom    6-level dual filter (13-tap down, tent up), added at a small strength (restrained)
//  4. final    exposure, grade (lift / gain / saturation), tone map (ACES fit or AgX), vignette, sRGB, the near-black
//              cool gradient (screen-blended), deterministic film grain from the frame number; alpha takes keep alpha
import * as THREE from 'three';

const VS = /* glsl */`
out vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

const RESOLVE = /* glsl */`
precision highp float;
uniform sampler2D tScene; uniform sampler2D tDepth; uniform float uNear; uniform float uFar;
uniform float uCocK; uniform float uFocus; uniform float uCocMax; uniform float uMeshDof;
in vec2 vUv;
layout(location = 0) out highp vec4 outColor;
float viewZ(float d) { float z = d * 2.0 - 1.0; return 2.0 * uNear * uFar / ((uFar + uNear) - z * (uFar - uNear)); }
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy) * SS;
  vec4 c = vec4(0.0); float dmin = 1.0;
  for (int j = 0; j < SS; j++) for (int i = 0; i < SS; i++) {
    c += texelFetch(tScene, p + ivec2(i, j), 0);
    dmin = min(dmin, texelFetch(tDepth, p + ivec2(i, j), 0).r);
  }
  c /= float(SS * SS);
  float coc = 0.0;
  if (uMeshDof > 0.5 && dmin < 0.999999) { float vz = viewZ(dmin); coc = min(uCocMax, uCocK * abs(vz - uFocus) / max(vz, 1e-3)); }
  outColor = vec4(c.rgb, coc);
}`;

const DOF = /* glsl */`
precision highp float;
uniform sampler2D tA; uniform vec2 uRes;
in vec2 vUv;
layout(location = 0) out highp vec4 outColor;
void main() {
  vec4 c0 = texture(tA, vUv);
  vec3 col = c0.rgb; float r0 = c0.a;
  if (r0 > 0.6) {
    vec3 acc = col; float ws = 1.0;
    for (int i = 0; i < 64; i++) {
      float fi = float(i) + 0.5;
      float rr = sqrt(fi / 64.0) * r0;
      float th = fi * 2.3999632;
      vec4 s = texture(tA, vUv + vec2(cos(th), sin(th)) * rr / uRes);
      float w = smoothstep(rr - 1.0, rr + 0.25, s.a);
      acc += s.rgb * w; ws += w;
    }
    col = acc / ws;
  }
  outColor = vec4(col, 1.0);
}`;

const DOWN = /* glsl */`
precision highp float;
uniform sampler2D tSrc; uniform vec2 uTexel;
in vec2 vUv;
layout(location = 0) out highp vec4 outColor;
vec3 s(vec2 o) { return texture(tSrc, vUv + o * uTexel).rgb; }
void main() {
  vec3 a = s(vec2(-2, 2)), b = s(vec2(0, 2)), c = s(vec2(2, 2));
  vec3 d = s(vec2(-2, 0)), e = s(vec2(0, 0)), f = s(vec2(2, 0));
  vec3 g = s(vec2(-2, -2)), h = s(vec2(0, -2)), i = s(vec2(2, -2));
  vec3 j = s(vec2(-1, 1)), k = s(vec2(1, 1)), l = s(vec2(-1, -1)), m = s(vec2(1, -1));
  vec3 o = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
  outColor = vec4(o, 1.0);
}`;

const UP = /* glsl */`
precision highp float;
uniform sampler2D tLow; uniform sampler2D tHigh; uniform vec2 uTexel; uniform float uMix;
in vec2 vUv;
layout(location = 0) out highp vec4 outColor;
void main() {
  vec3 t = vec3(0.0);
  t += texture(tLow, vUv + vec2(-1, -1) * uTexel).rgb; t += texture(tLow, vUv + vec2(0, -1) * uTexel).rgb * 2.0;
  t += texture(tLow, vUv + vec2(1, -1) * uTexel).rgb; t += texture(tLow, vUv + vec2(-1, 0) * uTexel).rgb * 2.0;
  t += texture(tLow, vUv).rgb * 4.0; t += texture(tLow, vUv + vec2(1, 0) * uTexel).rgb * 2.0;
  t += texture(tLow, vUv + vec2(-1, 1) * uTexel).rgb; t += texture(tLow, vUv + vec2(0, 1) * uTexel).rgb * 2.0;
  t += texture(tLow, vUv + vec2(1, 1) * uTexel).rgb;
  t /= 16.0;
  outColor = vec4(texture(tHigh, vUv).rgb + t * uMix, 1.0);
}`;

const FINAL = /* glsl */`
precision highp float;
uniform sampler2D tHdr; uniform sampler2D tBloom; uniform vec2 uRes; uniform float uBloom; uniform float uExposure;
uniform vec3 uBgC; uniform vec3 uBgE; uniform vec2 uBgCtr; uniform float uBgR; uniform float uVig; uniform float uGrain;
uniform float uFrame; uniform vec3 uLift; uniform vec3 uGain; uniform float uSat; uniform float uAlpha; uniform float uTone;
uniform float uBgOn;
uniform sampler2D tOver; uniform float uOverOn;
uniform float uHue; uniform float uHueLo; uniform float uHueHi; uniform float uWhite; uniform float uAlphaLo; uniform float uAlphaHi;
in vec2 vUv;
layout(location = 0) out highp vec4 outColor;
vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
float acesS(float x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
// hue-preserving tone curve (fix round 1, M1): the ACES curve is applied to the brightest channel and the colour keeps
// its channel ratios, so a lit neuron lands at its design hue and saturation instead of washing out to white (per-channel
// ACES squeezes the channels together near the top: design lavender at nominal intensity fell from saturation 0.36 to
// about 0.20). Only light far above display white drifts toward white (uWhite), which keeps the hottest spike cores alive.
vec3 toneHue(vec3 x) {
  float mx = max(max(x.r, x.g), x.b);
  if (mx <= 1e-6) return vec3(0.0);
  float t = acesS(mx);
  vec3 hp = x * (t / mx);
  return mix(hp, vec3(t), uWhite * smoothstep(3.0, 16.0, mx));
}
const mat3 S2R = mat3(vec3(0.6274, 0.0691, 0.0164), vec3(0.3293, 0.9195, 0.0880), vec3(0.0433, 0.0113, 0.8956));
const mat3 R2S = mat3(vec3(1.6605, -0.1246, -0.0182), vec3(-0.5876, 1.1329, -0.1006), vec3(-0.0728, -0.0083, 1.1187));
vec3 agxC(vec3 x) { vec3 x2 = x * x; vec3 x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232; }
vec3 agx(vec3 c) {
  const mat3 IN = mat3(vec3(0.856627153315983, 0.137318972929847, 0.11189821299995),
    vec3(0.0951212405381588, 0.761241990602591, 0.0767994186031903), vec3(0.0482516061458583, 0.101439036467562, 0.811302368396859));
  const mat3 OUT = mat3(vec3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
    vec3(-0.11060664309660323, 1.157823702216272, -0.11060664309660294), vec3(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
  c = IN * (S2R * c);
  c = clamp((log2(max(c, 1e-10)) + 12.47393) / 16.5, 0.0, 1.0);
  c = OUT * agxC(c);
  c = pow(max(vec3(0.0), c), vec3(2.2));
  return clamp(R2S * c, 0.0, 1.0);
}
vec3 oetf(vec3 c) { return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
float h12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
void main() {
  vec3 h = texture(tHdr, vUv).rgb + texture(tBloom, vUv).rgb * uBloom;
  h *= uExposure;
  h = max(h * uGain + uLift * (1.0 - clamp(h, 0.0, 1.0)), 0.0);
  float L = dot(h, vec3(0.2126, 0.7152, 0.0722));
  h = max(mix(vec3(L), h, uSat), 0.0);
  vec3 m = uTone > 0.5 ? agx(h) : aces(h);
  if (uHue > 0.0) {
    // dim light keeps the per-channel curve (the established look of the map); bright light moves to the hue-preserving
    // curve, so colour keeps its meaning where it matters: on the lit cores
    float mxh = max(max(h.r, h.g), h.b);
    m = mix(m, toneHue(h), uHue * smoothstep(uHueLo, uHueHi, mxh));
  }
  vec2 q = (gl_FragCoord.xy - uBgCtr) / uRes.y;
  float r = length(q);
  m *= 1.0 - uVig * smoothstep(0.35, 1.25, r);
  vec3 s = oetf(m);
  float a = 1.0;
  if (uAlpha > 0.5) {
    // alpha from the light itself with a knee: the faint far tail of the bloom becomes fully transparent
    float mx = max(max(s.r, s.g), s.b);
    // black point (fix round 1, S15): faint light below uAlphaLo becomes fully transparent instead of a dark
    // translucent stain over bright plates
    a = smoothstep(uAlphaLo, uAlphaHi, mx);
  } else if (uBgOn > 0.5) {
    vec3 bg = mix(uBgC, uBgE, smoothstep(0.0, uBgR, r));
    s = 1.0 - (1.0 - s) * (1.0 - bg);
  }
  float n = h12(gl_FragCoord.xy + vec2(uFrame * 17.0, uFrame * 31.0)) + h12(gl_FragCoord.xy * 1.371 + vec2(uFrame * 53.0, 7.0)) - 1.0;
  float Ls = dot(s, vec3(0.2126, 0.7152, 0.0722));
  s += n * uGrain / 255.0 * (0.55 + 1.6 * Ls * (1.0 - Ls));
  if (uAlpha > 0.5) s = min(s, vec3(a));
  if (uOverOn > 0.5) {
    // screen-space marks (extras.js Overlay), straight alpha, drawn after the grain so they stay crisp
    vec4 o = texture(tOver, vUv);
    s = mix(s, o.rgb, o.a);
    a = max(a, o.a);
  }
  outColor = vec4(clamp(s, 0.0, 1.0), a);
}`;

function fsMat(fs, uniforms, defines) {
  return new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: VS, fragmentShader: fs, uniforms, defines: defines || {},
    depthTest: false, depthWrite: false, toneMapped: false });
}

export class Post {
  constructor(renderer, W, H, ss, opts = {}) {
    this.r = renderer; this.W = W; this.H = H; this.ss = ss;
    const gl = renderer.getContext();
    const maxS = gl.getParameter(gl.MAX_SAMPLES) || 0;
    this.samples = opts.msaa === false ? 0 : Math.min(4, maxS);
    const mk = (w, h, o = {}) => new THREE.WebGLRenderTarget(w, h, Object.assign({ type: THREE.HalfFloatType, depthBuffer: false,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false }, o));
    this.sceneRT = mk(W * ss, H * ss, { depthBuffer: true, samples: this.samples, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
      depthTexture: new THREE.DepthTexture(W * ss, H * ss, THREE.FloatType) });
    this.sceneRT.texture.colorSpace = THREE.LinearSRGBColorSpace;
    this.resRT = mk(W, H, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    this.dofRT = mk(W, H);
    this.levels = [];
    let w = W, h = H;
    for (let i = 0; i < 6; i++) {
      w = Math.max(1, Math.floor(w / 2)); h = Math.max(1, Math.floor(h / 2));
      this.levels.push({ down: mk(w, h), up: mk(w, h), w, h });
    }
    this.mRes = fsMat(RESOLVE, { tScene: { value: null }, tDepth: { value: null }, uNear: { value: 1 }, uFar: { value: 1000 },
      uCocK: { value: 0 }, uFocus: { value: 1 }, uCocMax: { value: 0 }, uMeshDof: { value: 0 } }, { SS: ss });
    this.mDof = fsMat(DOF, { tA: { value: null }, uRes: { value: new THREE.Vector2(W, H) } });
    this.mDown = fsMat(DOWN, { tSrc: { value: null }, uTexel: { value: new THREE.Vector2() } });
    this.mUp = fsMat(UP, { tLow: { value: null }, tHigh: { value: null }, uTexel: { value: new THREE.Vector2() }, uMix: { value: 1 } });
    this.mFinal = fsMat(FINAL, {
      tHdr: { value: null }, tBloom: { value: null }, uRes: { value: new THREE.Vector2(W, H) }, uBloom: { value: 0.05 },
      uExposure: { value: 1 }, uBgC: { value: new THREE.Vector3() }, uBgE: { value: new THREE.Vector3() },
      uBgCtr: { value: new THREE.Vector2(W / 2, H / 2) }, uBgR: { value: 1.0 }, uVig: { value: 0.25 }, uGrain: { value: 1.0 },
      uFrame: { value: 0 }, uLift: { value: new THREE.Vector3() }, uGain: { value: new THREE.Vector3(1, 1, 1) }, uSat: { value: 1 },
      uAlpha: { value: 0 }, uTone: { value: 0 }, uBgOn: { value: 1 }, tOver: { value: null }, uOverOn: { value: 0 },
      uHue: { value: 0 }, uHueLo: { value: 0.2 }, uHueHi: { value: 0.8 }, uWhite: { value: 0.25 },
      uAlphaLo: { value: 0.04 }, uAlphaHi: { value: 0.6 } });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.mRes);
    this.quad.frustumCulled = false;
    this.fs = new THREE.Scene(); this.fs.add(this.quad);
    this.cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  }
  pass(m, target) { this.quad.material = m; this.r.setRenderTarget(target); this.r.render(this.fs, this.cam); }
  // calibration: render the scene, resolve, downsample twice (W/4 x H/4) and return that level's luminance per pixel
  measure(scene, camera) {
    const r = this.r;
    r.setRenderTarget(this.sceneRT);
    r.setClearColor(0x000000, 0);
    r.clear(true, true, true);
    r.render(scene, camera);
    const u = this.mRes.uniforms;
    u.tScene.value = this.sceneRT.texture; u.tDepth.value = this.sceneRT.depthTexture; u.uMeshDof.value = 0;
    this.pass(this.mRes, this.resRT);
    let src = this.resRT.texture, sw = this.W, sh = this.H;
    for (let i = 0; i < 2; i++) {
      const L = this.levels[i];
      this.mDown.uniforms.tSrc.value = src; this.mDown.uniforms.uTexel.value.set(1 / sw, 1 / sh);
      this.pass(this.mDown, L.down); src = L.down.texture; sw = L.w; sh = L.h;
    }
    const L = this.levels[1];
    const buf = new Uint16Array(L.w * L.h * 4);
    r.readRenderTargetPixels(L.down, 0, 0, L.w, L.h, buf);
    const lum = new Float32Array(L.w * L.h);
    for (let i = 0; i < lum.length; i++) {
      const R = THREE.DataUtils.fromHalfFloat(buf[i * 4]), G = THREE.DataUtils.fromHalfFloat(buf[i * 4 + 1]), B = THREE.DataUtils.fromHalfFloat(buf[i * 4 + 2]);
      lum[i] = 0.2126 * R + 0.7152 * G + 0.0722 * B;
    }
    r.setRenderTarget(null);
    return lum;
  }
  // p: {near, far, cocK, focus, cocMax, meshDof, bloom, exposure, bg: {c, e, ctr: [x, y] px (y down), r}, vig, grain, frame,
  //     lift, gain, sat, alpha, tone, bgOn}
  render(scene, camera, p, skipScene = false) {
    const r = this.r;
    if (!skipScene) {
      r.setRenderTarget(this.sceneRT);
      r.setClearColor(0x000000, 0);
      r.clear(true, true, true);
      r.render(scene, camera);
    }
    const u = this.mRes.uniforms;
    u.tScene.value = this.sceneRT.texture; u.tDepth.value = this.sceneRT.depthTexture;
    u.uNear.value = p.near; u.uFar.value = p.far; u.uCocK.value = p.cocK; u.uFocus.value = p.focus; u.uCocMax.value = p.cocMax;
    u.uMeshDof.value = p.meshDof ? 1 : 0;
    this.pass(this.mRes, this.resRT);
    let hdr = this.resRT.texture;
    if (p.meshDof && p.cocK > 0) { this.mDof.uniforms.tA.value = this.resRT.texture; this.pass(this.mDof, this.dofRT); hdr = this.dofRT.texture; }
    // bloom
    let src = hdr, sw = this.W, sh = this.H;
    for (const L of this.levels) {
      this.mDown.uniforms.tSrc.value = src; this.mDown.uniforms.uTexel.value.set(1 / sw, 1 / sh);
      this.pass(this.mDown, L.down); src = L.down.texture; sw = L.w; sh = L.h;
    }
    let low = this.levels[this.levels.length - 1].down.texture;
    for (let i = this.levels.length - 2; i >= 0; i--) {
      const L = this.levels[i], Lo = this.levels[i + 1];
      this.mUp.uniforms.tLow.value = low; this.mUp.uniforms.tHigh.value = L.down.texture;
      this.mUp.uniforms.uTexel.value.set(1 / Lo.w, 1 / Lo.h); this.mUp.uniforms.uMix.value = 1.0;
      this.pass(this.mUp, L.up); low = L.up.texture;
    }
    const f = this.mFinal.uniforms;
    f.tHdr.value = hdr; f.tBloom.value = low;
    f.uBloom.value = p.bloom / 6.0; f.uExposure.value = p.exposure;
    f.uBgC.value.set(...p.bg.c); f.uBgE.value.set(...p.bg.e); f.uBgCtr.value.set(p.bg.ctr[0], this.H - p.bg.ctr[1]); f.uBgR.value = p.bg.r;
    f.uVig.value = p.vig; f.uGrain.value = p.grain; f.uFrame.value = p.frame; f.uLift.value.set(...p.lift); f.uGain.value.set(...p.gain);
    f.uSat.value = p.sat; f.uAlpha.value = p.alpha ? 1 : 0; f.uTone.value = p.tone === 'agx' ? 1 : 0; f.uBgOn.value = p.bgOn === false ? 0 : 1;
    f.tOver.value = p.overlay || null; f.uOverOn.value = p.overlay ? 1 : 0;
    f.uHue.value = p.hue ?? 0; f.uHueLo.value = p.hueLo ?? 0.2; f.uHueHi.value = p.hueHi ?? 0.8; f.uWhite.value = p.white ?? 0.25;
    f.uAlphaLo.value = p.alphaLo ?? 0.04; f.uAlphaHi.value = p.alphaHi ?? 0.6;
    r.setClearColor(0x000000, p.alpha ? 0 : 1);
    this.pass(this.mFinal, null);
  }
}
