// Small deterministic helpers: easing, keyed envelopes, colours, the take's time map and the camera rig.
import * as THREE from 'three';

export const EASE = {
  linear: (x) => x,
  inSine: (x) => 1 - Math.cos((x * Math.PI) / 2),
  outSine: (x) => Math.sin((x * Math.PI) / 2),
  inOutSine: (x) => -(Math.cos(Math.PI * x) - 1) / 2,
  inCubic: (x) => x * x * x,
  outCubic: (x) => 1 - Math.pow(1 - x, 3),
  inOutCubic: (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2),
  outQuart: (x) => 1 - Math.pow(1 - x, 4),
  inOutQuart: (x) => (x < 0.5 ? 8 * x * x * x * x : 1 - Math.pow(-2 * x + 2, 4) / 2),
  outExpo: (x) => (x >= 1 ? 1 : 1 - Math.pow(2, -10 * x)),
  inOutExpo: (x) => (x <= 0 ? 0 : x >= 1 ? 1 : x < 0.5 ? Math.pow(2, 20 * x - 10) / 2 : (2 - Math.pow(2, -20 * x + 10)) / 2),
  smooth: (x) => x * x * (3 - 2 * x),
  smoother: (x) => x * x * x * (x * (x * 6 - 15) + 10),
};
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;
export const smoothstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

// keyed envelope: number | [[t, v], [t, v, 'ease'], ...] -> value at t (eased between keys, held outside)
export function env(spec, t, dflt = 0) {
  if (spec === undefined || spec === null) return dflt;
  if (typeof spec === 'number') return spec;
  if (!Array.isArray(spec) || !spec.length) return dflt;
  if (t <= spec[0][0]) return spec[0][1];
  for (let i = 0; i < spec.length - 1; i++) {
    const a = spec[i], b = spec[i + 1];
    if (t <= b[0]) {
      if (b[0] <= a[0]) return b[1];
      const e = EASE[b[2] || 'inOutSine'] || EASE.inOutSine;
      return lerp(a[1], b[1], e((t - a[0]) / (b[0] - a[0])));
    }
  }
  return spec[spec.length - 1][1];
}

// sRGB hex -> linear THREE.Color (rendering is linear; the final pass encodes sRGB)
export function lin(hex, mul = 1) {
  const c = new THREE.Color();
  c.setStyle(hex, THREE.SRGBColorSpace);    // stored linear (ColorManagement on)
  return c.multiplyScalar(mul);
}

// integer hash -> [0, 1) (deterministic, no state)
export function hash01(i, seed = 0) {
  let x = (i ^ (seed * 0x9e3779b1)) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d) >>> 0;
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return x / 4294967296;
}

// The take's time map: screen seconds -> simulated milliseconds, piecewise linear through keys [[t, sim_ms], ...].
// Two keys with the same t make a jump (the activity cuts to a later moment; the camera and structure keep moving).
export class TimeMap {
  constructor(keys) {
    this.k = (keys && keys.length) ? keys.map((x) => [x[0], x[1]]) : [[0, 0], [1, 0]];
    this.seg = [];
    for (let i = 0; i < this.k.length - 1; i++) {
      const [t0, s0] = this.k[i], [t1, s1] = this.k[i + 1];
      if (t1 > t0) this.seg.push({ t0, t1, s0, s1 });
    }
  }
  sim(t) {
    const k = this.k;
    if (t <= k[0][0]) return k[0][1] + (this.seg.length ? (t - k[0][0]) * this.rate(0) : 0);
    for (const g of this.seg) if (t >= g.t0 && t <= g.t1) return g.s0 + (g.s1 - g.s0) * (t - g.t0) / (g.t1 - g.t0);
    const L = this.seg[this.seg.length - 1];
    return L ? L.s1 + (t - L.t1) * this.rate(this.seg.length - 1) : k[k.length - 1][1];
  }
  rate(i) { const g = this.seg[i]; return g ? (g.s1 - g.s0) / (g.t1 - g.t0) : 0; }
  // every (sim interval, its screen mapping) that overlaps screen window [ta, tb]
  pieces(ta, tb) {
    const out = [];
    for (const g of this.seg) {
      const a = Math.max(ta, g.t0), b = Math.min(tb, g.t1);
      if (b <= a) continue;
      const sa = g.s0 + (g.s1 - g.s0) * (a - g.t0) / (g.t1 - g.t0);
      const sb = g.s0 + (g.s1 - g.s0) * (b - g.t0) / (g.t1 - g.t0);
      out.push({ sa, sb, ta: a, tb: b, toScreen: (s) => g.t0 + (s - g.s0) * (g.t1 - g.t0) / (g.s1 - g.s0) });
    }
    return out;
  }
}

// Camera rig: keys {t, target: [x, y, z] EM um | name, az, el (deg), dist (um), fov (deg), roll (deg), shift: [sx, sy]
// (fraction of the frame the subject sits off centre), ease}. World = EM rotated 180 deg about x around the centre C:
// +X the fly's left, +Y dorsal, +Z anterior. az 0 = in front of the face, az 90 = the fly's left side, el up.
export class CameraRig {
  constructor(spec, named, toWorld) {
    this.keys = (spec && spec.keys) || [];
    this.named = named;
    this.toWorld = toWorld;
  }
  target(k) {
    const v = typeof k.target === 'string' ? this.named[k.target] : k.target;
    if (!v) throw new Error('camera target unknown: ' + k.target);
    return v;
  }
  at(t) {
    const K = this.keys;
    let a = K[0], b = K[0], f = 0;
    if (t >= K[K.length - 1].t) { a = b = K[K.length - 1]; } else if (t > K[0].t) {
      for (let i = 0; i < K.length - 1; i++) {
        if (t >= K[i].t && t <= K[i + 1].t) {
          a = K[i]; b = K[i + 1];
          const e = EASE[b.ease || 'inOutSine'] || EASE.inOutSine;
          f = e((t - a.t) / Math.max(1e-9, b.t - a.t));
          break;
        }
      }
    }
    const ta = this.target(a), tb = this.target(b);
    const T = [lerp(ta[0], tb[0], f), lerp(ta[1], tb[1], f), lerp(ta[2], tb[2], f)];
    const g = (n, d) => lerp(a[n] ?? d, b[n] ?? (a[n] ?? d), f);
    const dist = Math.exp(lerp(Math.log(a.dist), Math.log(b.dist ?? a.dist), f));     // log space: even push speed
    const sa = a.shift || [0, 0], sb = b.shift || sa;
    return { target: T, az: g('az', 0), el: g('el', 0), dist, fov: g('fov', 30), roll: g('roll', 0),
      shift: [lerp(sa[0], sb[0], f), lerp(sa[1], sb[1], f)], focusOffset: g('focusOffset', 0) };
  }
  apply(cam, t, W, H) {
    const s = this.at(t);
    const tw = this.toWorld(s.target);
    const az = THREE.MathUtils.degToRad(s.az), el = THREE.MathUtils.degToRad(s.el);
    const dir = new THREE.Vector3(Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az));
    cam.position.copy(tw).addScaledVector(dir, s.dist);
    cam.up.set(0, 1, 0);
    cam.lookAt(tw);
    if (s.roll) cam.rotateZ(THREE.MathUtils.degToRad(s.roll));
    cam.fov = s.fov;
    cam.near = Math.max(0.05, s.dist * 0.01);
    cam.far = s.dist + 6000;
    if (s.shift[0] || s.shift[1]) cam.setViewOffset(W, H, -s.shift[0] * W, s.shift[1] * H, W, H);
    else cam.clearViewOffset();
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld(true);
    return { state: s, targetWorld: tw };
  }
}
