// Focus look (v2): makes the fly the subject without changing its colours or size.
//  1. The scene (layer 0: level, enemies, coins, fly body) renders into an HDR target. The target is flagged so the
//     materials still tone-map exactly as they do on the canvas; it holds linear display values plus depth.
//  2. Prep pass: each pixel's distance from the walking plane (from depth) gives its blur radius (depth of field:
//     far layers soft, the walking plane sharp, a little blur in front) and its atmospheric haze (far layers lighter
//     and less saturated). Points near the fly or an enemy stay sharp and unhazed wherever they walk.
//  3. Final pass to the canvas: a gather blur that only mixes samples whose own blur reaches the pixel (no halos
//     around sharp edges), an optional glow/outline from a fly mask, sRGB output, then a soft vignette centred on
//     the fly.
//  4. Overlay pass: the fly's wings (transparent) and the coin sparks are drawn crisp on top, depth-tested against
//     the fly's body, so the background seen through the wings is blurred like the rest.
//     Fix pass (F2): the wings (layer 2) are depth-tested against the fly's body AND the enemies and coins (layer 3,
//     depth only), so an enemy or a coin in front of the fly hides its wing (frames 2032-2038 of the run-1 clip drew
//     the wing over the mushroom). Sparks, rings and pops (layer 4) keep the old rule (the fly's body only), in their
//     own pass, so a sparkle born on a coin's face is not hidden by that face.
// Everything depends only on the frame being drawn (deterministic in render mode).
import * as THREE from 'three';

const VERT = /* glsl */`
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`;

const PREP = /* glsl */`
uniform sampler2D tColor;
uniform sampler2D tDepth;
uniform mat4 uProjInv;
uniform mat4 uCamWorld;
uniform vec2 uTexel;
uniform float uFocusZ;
uniform float uPersp;      // GR pass: 1 = a perspective path camera: d from the view depth (uFocusZ = focus distance)
uniform float uDof;
uniform float uNear;
uniform float uScale;
uniform float uFg;
uniform float uHaze;
uniform vec3 uHazeCol;
uniform vec4 uKeep[4];
varying vec2 vUv;

// blur radius (px) and signed distance behind the walking plane (mm) of the surface seen at uv
vec2 cocAt(vec2 uv) {
  float z = texture2D(tDepth, uv).x;
  if (z > 0.999999) return vec2(uDof, 1.0e4);                       // sky: far away
  vec4 vp = uProjInv * vec4(uv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0);
  vec3 wp = (uCamWorld * vec4(vp.xyz / vp.w, 1.0)).xyz;
  float d = uPersp > 0.5 ? (-vp.z / vp.w - uFocusZ) : (uFocusZ - wp.z);   // + = behind the plane (away from the camera)
  float keep = 0.0;
  for (int i = 0; i < 4; i++) {
    if (uKeep[i].w > 0.0) keep = max(keep, 1.0 - smoothstep(0.75 * uKeep[i].w, uKeep[i].w, distance(wp, uKeep[i].xyz)));
  }
  float ad = max(0.0, abs(d) - uNear);
  float coc = uDof * (1.0 - exp(-ad / uScale)) * (d < 0.0 ? uFg : 1.0) * (1.0 - keep);
  return vec2(coc, mix(d, 0.0, keep));
}

void main() {
  vec3 col = texture2D(tColor, vUv).rgb;
  vec2 c = cocAt(vUv);
  // the sharpest of the pixel and its 4 neighbours: keeps the anti-aliased rim of sharp objects intact
  float coc = min(c.x, min(min(cocAt(vUv + vec2(uTexel.x, 0.0)).x, cocAt(vUv - vec2(uTexel.x, 0.0)).x),
                           min(cocAt(vUv + vec2(0.0, uTexel.y)).x, cocAt(vUv - vec2(0.0, uTexel.y)).x)));
  // atmospheric perspective on the far layers (not the sky, not the walking plane)
  float h = c.y > 5.0e3 ? 0.0 : uHaze * smoothstep(4.0, 75.0, c.y);
  float l = dot(col, vec3(0.2126, 0.7152, 0.0722));
  col = mix(col, vec3(l), 0.45 * h);
  col = mix(col, uHazeCol, 0.22 * h);
  gl_FragColor = vec4(col, coc);
}`;

const FINAL = /* glsl */`
uniform sampler2D tA;
uniform sampler2D tMask;
uniform vec2 uRes;
uniform float uGlow;
uniform float uGlowR;
uniform vec3 uGlowCol;
uniform float uOutline;
uniform float uOutlineW;
uniform vec3 uOutlineCol;
uniform vec2 uFly;
uniform float uVig;
uniform float uVig0;
uniform float uVig1;
varying vec2 vUv;

void main() {
  vec4 c0 = texture2D(tA, vUv);
  vec3 col = c0.rgb;
  float r0 = c0.a;
  if (r0 > 14.0) {
    // large radii (the coin close-up's macro blur): more taps, same rule, so the disc stays smooth
    float nT = min(128.0, floor(48.0 * (r0 / 14.0) * (r0 / 14.0)));
    vec3 acc = col;
    float ws = 1.0;
    for (int i = 0; i < 128; i++) {
      float fi = float(i) + 0.5;
      if (fi > nT) break;
      float rr = sqrt(fi / nT) * r0;
      float th = fi * 2.3999632;
      vec4 s = texture2D(tA, vUv + vec2(cos(th), sin(th)) * rr / uRes);
      float w = smoothstep(rr - 1.0, rr + 0.25, s.a);
      acc += s.rgb * w;
      ws += w;
    }
    col = acc / ws;
  } else if (r0 > 0.6) {
    vec3 acc = col;
    float ws = 1.0;
    for (int i = 0; i < 48; i++) {
      float fi = float(i) + 0.5;
      float rr = sqrt(fi / 48.0) * r0;
      float th = fi * 2.3999632;
      vec4 s = texture2D(tA, vUv + vec2(cos(th), sin(th)) * rr / uRes);
      float w = smoothstep(rr - 1.0, rr + 0.25, s.a);
      acc += s.rgb * w;
      ws += w;
    }
    col = acc / ws;
  }
#ifdef USE_MASK
  float m0 = texture2D(tMask, vUv).r;
  if (uOutline > 0.0) {
    float mx = 0.0;
    for (int i = 0; i < 8; i++) {
      float a = float(i) * 0.7853982;
      mx = max(mx, texture2D(tMask, vUv + vec2(cos(a), sin(a)) * uOutlineW / uRes).r);
    }
    col = mix(col, uOutlineCol, clamp(mx - m0, 0.0, 1.0) * uOutline);
  }
  if (uGlow > 0.0) {
    float g = 0.0;
    for (int i = 0; i < 24; i++) {
      float fi = float(i) + 0.5;
      float rr = sqrt(fi / 24.0) * uGlowR;
      float th = fi * 2.3999632;
      g += textureLod(tMask, vUv + vec2(cos(th), sin(th)) * rr / uRes, 2.0).r;
    }
    col += uGlowCol * (uGlow * g / 24.0) * (1.0 - m0);
  }
#endif
  gl_FragColor = vec4(col, 1.0);
  #include <colorspace_fragment>
  float v = uVig * smoothstep(uVig0, uVig1, length((gl_FragCoord.xy - uFly) / uRes.y));
  gl_FragColor.rgb *= 1.0 - v;
  // GR pass: +-0.5 of an 8-bit step of static interleaved-gradient dither, so the soft vignette and the blurred
  // hills do not band into rings (deterministic: a function of the pixel position only)
  float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  gl_FragColor.rgb += (ign - 0.5) / 255.0;
}`;

export class FocusFX {
  // opts: {dof, dofNear, dofScale, dofFg, haze, hazeColor, vig, glow, outline, msaa}
  constructor(renderer, W, H, opts) {
    this.r = renderer;
    this.W = W;
    this.H = H;
    this.o = opts;
    const s = H / 1080;
    const samples = opts.msaa ? 4 : 0;
    this.sceneRT = new THREE.WebGLRenderTarget(W, H, { type: THREE.HalfFloatType, samples,
      depthTexture: new THREE.DepthTexture(W, H, THREE.UnsignedIntType) });
    this.sceneRT.texture.colorSpace = THREE.LinearSRGBColorSpace;
    // three.js tone-maps only when drawing to the canvas or to an XR target; this flag keeps the materials' tone
    // mapping (so colours match the v1 look) while the values stay linear in the target.
    this.sceneRT.isXRRenderTarget = true;
    this.rtA = new THREE.WebGLRenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: false });
    this.useMask = (opts.glow > 0) || (opts.outline > 0);
    if (this.useMask) {
      this.maskRT = new THREE.WebGLRenderTarget(W, H, { samples, generateMipmaps: true,
        minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter });
      this.maskMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    }
    const keep = [0, 1, 2, 3].map(() => new THREE.Vector4());
    this.prep = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: PREP, toneMapped: false, depthTest: false, depthWrite: false,
      uniforms: {
        tColor: { value: this.sceneRT.texture }, tDepth: { value: this.sceneRT.depthTexture },
        uProjInv: { value: new THREE.Matrix4() }, uCamWorld: { value: new THREE.Matrix4() },
        uTexel: { value: new THREE.Vector2(1 / W, 1 / H) }, uFocusZ: { value: 0 }, uPersp: { value: 0 },
        uDof: { value: opts.dof * s }, uNear: { value: opts.dofNear }, uScale: { value: opts.dofScale },
        uFg: { value: opts.dofFg }, uHaze: { value: opts.haze },
        uHazeCol: { value: new THREE.Color(opts.hazeColor) }, uKeep: { value: keep },
      },
    });
    this.final = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FINAL, toneMapped: false, depthTest: false, depthWrite: false,
      defines: this.useMask ? { USE_MASK: '' } : {},
      uniforms: {
        tA: { value: this.rtA.texture }, tMask: { value: this.useMask ? this.maskRT.texture : null },
        uRes: { value: new THREE.Vector2(W, H) },
        uGlow: { value: opts.glow }, uGlowR: { value: 26 * s }, uGlowCol: { value: new THREE.Color('#ffe2b4') },
        uOutline: { value: opts.outline }, uOutlineW: { value: 1.3 * s }, uOutlineCol: { value: new THREE.Color('#2a1a0a') },
        uFly: { value: new THREE.Vector2(W / 2, H / 2) },
        uVig: { value: opts.vig }, uVig0: { value: 0.25 }, uVig1: { value: 1.05 },
      },
    });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.prep);
    this.quad.frustumCulled = false;
    this.fsScene = new THREE.Scene();
    this.fsScene.add(this.quad);
    this.fsCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.stats = null;
  }

  // per-frame depth of field (the coin close-up raises the blur and narrows the sharp zone, like a macro lens);
  // called with the constructor's values outside a close-up
  setDof(dof, near, scale) {
    const u = this.prep.uniforms;
    u.uDof.value = dof * (this.H / 1080);
    u.uNear.value = near;
    u.uScale.value = scale;
  }

  // st: {flyPx: {x, y} (canvas px, y down), keep: [{x, y, z, r}] (three.js world, mm), focusZ (three.js z),
  //      bodyMaterials: [...]}
  render(scene, camera, st) {
    const r = this.r;
    const autoClear = r.autoClear, shadowAuto = r.shadowMap.autoUpdate;
    // 1. scene (layer 0) -> HDR target
    camera.layers.set(0);
    r.setRenderTarget(this.sceneRT);
    r.render(scene, camera);
    this.stats = { calls: r.info.render.calls, triangles: r.info.render.triangles };
    r.shadowMap.autoUpdate = false;
    // optional fly mask (layer 1, flat white)
    const bg = scene.background;
    if (this.useMask) {
      const cc = r.getClearColor(new THREE.Color()), ca = r.getClearAlpha();
      scene.background = null;
      scene.overrideMaterial = this.maskMat;
      camera.layers.set(1);
      r.setClearColor(0x000000, 1);
      r.setRenderTarget(this.maskRT);
      r.render(scene, camera);
      scene.overrideMaterial = null;
      scene.background = bg;
      r.setClearColor(cc, ca);
    }
    // 2. prep: blur radius + haze
    const u = this.prep.uniforms;
    u.uProjInv.value.copy(camera.projectionMatrixInverse);
    u.uCamWorld.value.copy(camera.matrixWorld);
    u.uFocusZ.value = st.focusZ;
    u.uPersp.value = st.persp ? 1 : 0;
    u.uKeep.value.forEach((v, i) => {
      const k = st.keep[i];
      if (k) v.set(k.x, k.y, k.z, k.r); else v.set(0, 0, 0, 0);
    });
    this.quad.material = this.prep;
    r.setRenderTarget(this.rtA);
    r.render(this.fsScene, this.fsCam);
    // 3. blur, glow/outline, vignette -> canvas
    this.final.uniforms.uFly.value.set(st.flyPx.x, this.H - st.flyPx.y);
    this.quad.material = this.final;
    r.setRenderTarget(null);
    r.render(this.fsScene, this.fsCam);
    // 4a. wings (layer 2) on top, depth-tested against the fly's body (layer 1) and the enemies and coins (layer 3),
    //     all depth only
    const mats = st.bodyMaterials || [];
    const occ = st.occluderMaterials || [];
    for (const m of mats) m.colorWrite = false;
    for (const m of occ) m.colorWrite = false;
    scene.background = null;
    r.autoClear = false;
    camera.layers.set(1);
    camera.layers.enable(2);
    camera.layers.enable(3);
    r.clearDepth();
    r.render(scene, camera);
    for (const m of occ) m.colorWrite = true;
    // 4b. sparks, rings and pops (layer 4), depth-tested against the fly's body only (as before the fix pass)
    if (st.overlays !== false) {
      camera.layers.set(1);
      camera.layers.enable(4);
      r.clearDepth();
      r.render(scene, camera);
    }
    r.autoClear = autoClear;
    scene.background = bg;
    for (const m of mats) m.colorWrite = true;
    camera.layers.set(0);
    r.shadowMap.autoUpdate = shadowAuto;
  }
}
