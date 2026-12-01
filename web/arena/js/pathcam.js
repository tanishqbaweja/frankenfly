// GR (2026-11-04): a scripted perspective camera path for level takes (spec.camera.mode = 'path'), for tours such as
// GR-4 (a crane down from the sky into the level, then close stops). Keys over the take's video time u:
//   {u, pos: [x, y, z] | null, look: [x, y, z] | 'fly' | 'head', az, el, dist (used when pos is null: an orbit
//    around the look point, degrees and mm; az 0 = the side camera's side, +90 = ahead of the fly along the level),
//    fov (vertical, deg), roll (deg), ease}
// Positions are three.js world mm (x along the level, y up, z toward the side camera). Between keys the camera moves on
// a centripetal Catmull-Rom spline through the key positions (no corners at the keys), with the key's easing on the
// segment's time; the look point, lens and roll ease the same way. Pure functions of u and the recording (deterministic).
import * as THREE from 'three';
import { keyPair, ease } from './grspec.js';
import { clamp } from './util.js';

const DEG = Math.PI / 180;

function catmull(p0, p1, p2, p3, t) {
  // centripetal Catmull-Rom (alpha 0.5) between p1 and p2
  const d = (a, b) => Math.max(1e-6, Math.pow(a.distanceTo(b), 0.5));
  const t0 = 0, t1 = t0 + d(p0, p1), t2 = t1 + d(p1, p2), t3 = t2 + d(p2, p3);
  const tt = t1 + (t2 - t1) * t;
  const A1 = p0.clone().multiplyScalar((t1 - tt) / (t1 - t0)).add(p1.clone().multiplyScalar((tt - t0) / (t1 - t0)));
  const A2 = p1.clone().multiplyScalar((t2 - tt) / (t2 - t1)).add(p2.clone().multiplyScalar((tt - t1) / (t2 - t1)));
  const A3 = p2.clone().multiplyScalar((t3 - tt) / (t3 - t2)).add(p3.clone().multiplyScalar((tt - t2) / (t3 - t2)));
  const B1 = A1.clone().multiplyScalar((t2 - tt) / (t2 - t0)).add(A2.clone().multiplyScalar((tt - t0) / (t2 - t0)));
  const B2 = A2.clone().multiplyScalar((t3 - tt) / (t3 - t1)).add(A3.clone().multiplyScalar((tt - t1) / (t3 - t1)));
  return B1.multiplyScalar((t2 - tt) / (t2 - t1)).add(B2.multiplyScalar((tt - t1) / (t2 - t1)));
}

export class PathCamera {
  // spec: the take's camera block; lookOf(name, t) -> THREE.Vector3 for 'fly' / 'head'
  constructor(spec, aspect, lookOf) {
    this.keys = spec.keys.map((k) => ({ ...k }));
    this.lookOf = lookOf;
    this.interp = spec.interp || 'spline';
    this.lookBy = spec.lookBy || null;
    this.camera = new THREE.PerspectiveCamera(this.keys[0].fov ?? 30, aspect, spec.near ?? 0.2, spec.far ?? 4000);
  }

  lookAt(k, t) {
    if (Array.isArray(k.look)) return new THREE.Vector3(...k.look);
    return this.lookOf(k.look || 'fly', t);
  }

  posOf(k, t) {
    if (Array.isArray(k.pos)) return new THREE.Vector3(...k.pos);
    const L = this.lookAt(k, t), az = (k.az ?? 0) * DEG, el = (k.el ?? 10) * DEG, d = k.dist ?? 30;
    return L.add(new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(d));
  }

  // GR pass 2 (2026-11-04): spec.camera.interp = 'orbit' moves the camera on the look point's sphere instead of a
  // spline through positions: between keys the look point, az, el (deg), fov and roll ease linearly and the distance
  // eases in log space, so a crane from 150 mm to 8 mm reads as one even move (on a straight spline most of the change
  // lands in the last frames). Each key's az / el / dist are around its own look point. Keys may also carry dof
  // [max blur px, sharp half-width mm, scale mm], focusOffset (mm) and shadowF (shadow frustum zoom), eased the same way.
  orbitFrame(u, t) {
    const K = this.keys;
    let i = 0;
    while (i < K.length - 2 && u > K[i + 1].u) i++;
    const a = K[i], b = K[Math.min(i + 1, K.length - 1)];
    const w = u <= K[0].u ? 0 : u >= K[K.length - 1].u ? 1 : ease(b.ease || 'inOutCubic', (u - a.u) / Math.max(1e-9, b.u - a.u));
    const A = u >= K[K.length - 1].u ? K[K.length - 1] : a, Bk = u >= K[K.length - 1].u ? K[K.length - 1] : b;
    const W = u >= K[K.length - 1].u ? 0 : w;
    const lin = (f, d) => { const x = A[f] ?? d, y = Bk[f] ?? x; return x + (y - x) * W; };
    const lg = (f, d) => { const x = A[f] ?? d, y = Bk[f] ?? x; return Math.exp(Math.log(x) + (Math.log(y) - Math.log(x)) * W); };
    const az = lin('az', 0) * DEG, el = lin('el', 10) * DEG, dist = lg('dist', 30);
    // lookBy 'dist' (per key): the look point moves in step with the distance (linear in dist), so a subject the move
    // ends on keeps or shrinks its angular offset from the centre all the way in (a plain lerp swings it to the edge
    // mid-move, when the camera is already close but the look point is not there yet)
    let wl = W;
    if ((Bk.lookBy || this.lookBy) === 'dist') {
      const da = A.dist ?? 30, db = Bk.dist ?? da;
      if (Math.abs(da - db) > 1e-6) wl = clamp((da - dist) / (da - db), 0, 1);
    }
    const look = this.lookAt(A, t).lerp(this.lookAt(Bk, t), wl);
    const pos = look.clone().add(new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(dist));
    const fov = lin('fov', 30), roll = lin('roll', 0);
    const da = A.dof, db = Bk.dof || da;
    const dof = da ? [0, 1, 2].map((j) => (j === 0 ? da[j] + (db[j] - da[j]) * W : Math.exp(Math.log(da[j]) + (Math.log(db[j]) - Math.log(da[j])) * W))) : null;
    const focusOffset = lin('focusOffset', 0), shadowF = lg('shadowF', 1);
    const c = this.camera;
    c.fov = fov;
    c.updateProjectionMatrix();
    c.position.copy(pos);
    c.up.set(0, 1, 0);
    c.lookAt(look);
    if (roll) c.rotateZ(roll * DEG);
    c.updateMatrixWorld();
    return { pos, look, fov, dist, dof, focusOffset, shadowF };
  }

  // the camera at video time u (sim time t for fly / head targets); returns {pos, look, fov, dist}
  frame(u, t) {
    if (this.interp === 'orbit') return this.orbitFrame(u, t);
    const K = this.keys;
    let i = 0;
    while (i < K.length - 2 && u > K[i + 1].u) i++;
    const a = K[Math.min(i, K.length - 1)], b = K[Math.min(i + 1, K.length - 1)];
    let w = 0;
    if (u <= K[0].u) { w = 0; } else if (u >= K[K.length - 1].u) { w = 1; } else { w = ease(b.ease || 'inOutCubic', (u - a.u) / Math.max(1e-9, b.u - a.u)); }
    const p0 = this.posOf(K[Math.max(0, i - 1)], t), p1 = this.posOf(a, t), p2 = this.posOf(b, t), p3 = this.posOf(K[Math.min(K.length - 1, i + 2)], t);
    const pos = (u >= K[K.length - 1].u) ? this.posOf(K[K.length - 1], t) : (u <= K[0].u ? p1 : catmull(p0, p1, p2, p3, w));
    const la = this.lookAt(a, t), lb = this.lookAt(b, t);
    const look = (u >= K[K.length - 1].u) ? this.lookAt(K[K.length - 1], t) : la.lerp(lb, u <= K[0].u ? 0 : w);
    const fa = a.fov ?? 30, fb = b.fov ?? fa, fov = u >= K[K.length - 1].u ? (K[K.length - 1].fov ?? 30) : fa + (fb - fa) * (u <= K[0].u ? 0 : w);
    const ra = a.roll ?? 0, rb = b.roll ?? ra, roll = ra + (rb - ra) * w;
    const c = this.camera;
    c.fov = fov;
    c.updateProjectionMatrix();
    c.position.copy(pos);
    c.up.set(0, 1, 0);
    c.lookAt(look);
    if (roll) c.rotateZ(roll * DEG);
    c.updateMatrixWorld();
    return { pos, look, fov, dist: pos.distanceTo(look) };
  }
}

// keyPair is re-exported for specs that mix modes
export { keyPair };
