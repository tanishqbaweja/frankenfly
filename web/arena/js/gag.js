// GR pass 2 (2026-11-04): GR-6, the forehead-pizza gag, an ILLUSTRATION (labelled so on screen; never a recorded event).
// A small pizza slice (our own model, built here from primitives: no downloaded asset) is thrown at the fly's head,
// bonks its forehead and antennae, bounces off and lands on the grass. The fly's body keeps its recorded pose (nothing
// pushes it); a thin white ring marks the bonk. Everything is a pure function of the take's video time u.
//
// spec.gag = {kind: 'pizza', hit: u of the bonk, flight: s in the air before it, from: [dx, dy, dz] mm from the contact
//             point (three axes: x along the level, y up, z toward the camera side), arc: mm of extra height mid-flight,
//             contact: [dx, dy, dz] mm from the head centre, size: slice length mm, spin: turns per s before the bonk,
//             bounce: {v: [vx, vy, vz] mm/s, g: mm/s^2, rest: restitution, spin: turns per s, settle: s}}
import * as THREE from 'three';

function sectorShape(R, ang, r0 = 0) {
  const s = new THREE.Shape();
  const a0 = -ang / 2, a1 = ang / 2, n = 18;
  s.moveTo(r0 * Math.cos(a0), r0 * Math.sin(a0));
  for (let i = 0; i <= n; i++) {
    const a = a0 + (a1 - a0) * (i / n);
    s.lineTo(R * Math.cos(a), R * Math.sin(a));
  }
  s.lineTo(r0 * Math.cos(a1), r0 * Math.sin(a1));
  s.closePath();
  return s;
}

// a slice of pizza, its tip at the origin pointing along -x (so the tip leads when it flies along -x), 1 unit long
export function buildSlice() {
  const g = new THREE.Group();
  const ang = (42 * Math.PI) / 180;
  const mat = (c, r = 0.62) => new THREE.MeshStandardMaterial({ color: c, roughness: r, metalness: 0 });
  // bread (bottom layer), cheese (top), crust (a fat round edge along the arc), pepperoni discs
  const bread = new THREE.Mesh(new THREE.ExtrudeGeometry(sectorShape(1.0, ang), { depth: 0.045, bevelEnabled: true,
    bevelThickness: 0.012, bevelSize: 0.012, bevelSegments: 2, curveSegments: 24 }), mat('#e2b26a', 0.7));
  const cheese = new THREE.Mesh(new THREE.ExtrudeGeometry(sectorShape(0.93, ang * 0.94, 0.02), { depth: 0.022, bevelEnabled: true,
    bevelThickness: 0.01, bevelSize: 0.008, bevelSegments: 2, curveSegments: 24 }), mat('#f5c542', 0.45));
  cheese.position.z = 0.05;
  const crustCurve = new THREE.EllipseCurve(0, 0, 0.985, 0.985, -ang / 2 - 0.02, ang / 2 + 0.02, false, 0);
  const pts = crustCurve.getPoints(28).map((p) => new THREE.Vector3(p.x, p.y, 0.04));
  const crust = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 40, 0.065, 12, false), mat('#c88a3c', 0.7));
  g.add(bread, cheese, crust);
  const pep = mat('#b5372a', 0.5);
  for (const [r, a, s] of [[0.42, 0.05, 0.085], [0.70, -0.20, 0.095], [0.72, 0.21, 0.09], [0.22, -0.02, 0.06]]) {
    const d = new THREE.Mesh(new THREE.CylinderGeometry(s, s, 0.02, 20), pep);
    d.rotation.x = Math.PI / 2;
    d.position.set(r * Math.cos(a), r * Math.sin(a), 0.085);
    g.add(d);
  }
  // the model in its own frame: tip at the origin, slice along +x, top face toward +z; turn it so the tip leads along
  // -x and the top faces +y
  const holder = new THREE.Group();
  g.rotation.set(-Math.PI / 2, 0, Math.PI);
  holder.add(g);
  holder.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  return holder;
}

function ringMaterial() {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const x = c.getContext('2d');
  x.strokeStyle = 'rgba(255,255,255,1)';
  x.lineWidth = 7;
  x.beginPath();
  x.arc(64, 64, 52, 0, Math.PI * 2);
  x.stroke();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return new THREE.SpriteMaterial({ map: t, transparent: true, depthWrite: false, depthTest: false, toneMapped: false });
}

export class PizzaGag {
  constructor(spec, world, layer) {
    this.s = Object.assign({ hit: 2.9, flight: 0.9, from: [7.5, 3.2, 4.0], arc: 1.6, contact: [0.34, 0.16, 0.05], size: 1.05,
      spin: 0.9, bounce: { v: [-3.2, 4.6, 3.4], g: 34, rest: 0.32, spin: 1.6, settle: 1.6 } }, spec || {});
    this.obj = buildSlice();
    this.obj.scale.setScalar(this.s.size);
    world.add(this.obj);
    this.ring = new THREE.Sprite(ringMaterial());
    if (layer) this.ring.layers.set(layer);
    this.ring.renderOrder = 10;
    world.add(this.ring);
    this.Pc = new THREE.Vector3();
    this.tmp = new THREE.Vector3();
    this.q = new THREE.Quaternion();
    this.e = new THREE.Euler();
  }

  // head: the head centre (three.js world, mm) at the hit; u: video time
  update(u, head, groundY = 0) {
    const S = this.s, o = this.obj;
    this.Pc.set(head.x + S.contact[0], head.y + S.contact[1], head.z + S.contact[2]);
    const t0 = S.hit - S.flight;
    const half = 0.035 * S.size;
    o.visible = u >= t0 - 0.05;
    this.ring.visible = false;
    const P0 = new THREE.Vector3(this.Pc.x + S.from[0], this.Pc.y + S.from[1], this.Pc.z + S.from[2]);
    // the in-flight orientation at time u (tip first: the slice's tip is the holder's origin and its body lies along the
    // holder's -x, so +x along the flight direction puts the tip in front and the body trailing; a slow roll)
    const flightQ = (uu, out) => {
      const dir = new THREE.Vector3().subVectors(this.Pc, P0).normalize();
      out.setFromUnitVectors(new THREE.Vector3(1, 0, 0), dir);
      const tau = Math.min(1, Math.max(0, (uu - t0) / S.flight));
      // fix round 1: spec.faceCam = [x, y, z] (three axes, toward the camera at the bonk): the roll is phased so the
      // slice's topping side (cheese, pepperoni) faces the camera at the bonk, so it reads as pizza right on "forehead"
      let roll0 = 0, spinFrom = t0;
      if (S.faceCam) {
        const yTop = new THREE.Vector3(0, 1, 0).applyQuaternion(out);
        const c = new THREE.Vector3(...S.faceCam).normalize();
        const cp = c.clone().addScaledVector(dir, -c.dot(dir)).normalize();
        const yp = yTop.clone().addScaledVector(dir, -yTop.dot(dir)).normalize();
        roll0 = Math.atan2(new THREE.Vector3().crossVectors(yp, cp).dot(dir), yp.dot(cp)) + (S.faceRoll || 0);
        spinFrom = S.hit;
      }
      out.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), roll0 + 2 * Math.PI * S.spin * (uu - spinFrom)));
      out.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -0.35 + 0.25 * tau));
      return out;
    };
    if (u < S.hit) {
      // in the air: a parabolic arc from the throw point onto the forehead
      const tau = Math.max(0, (u - t0) / S.flight);
      o.position.copy(P0).lerp(this.Pc, tau);
      o.position.y += S.arc * 4 * tau * (1 - tau);
      flightQ(u, o.quaternion);
      return;
    }
    // after the bonk: a ballistic rebound with a bounce on the grass, then it lies there (settled)
    const B = S.bounce;
    let t = u - S.hit;
    const v0 = new THREE.Vector3(...B.v);
    let p = this.Pc.clone();
    let v = v0.clone();
    let spinT = 0;
    // flight 1
    const yFloor = groundY + half;
    const tHit = (v.y + Math.sqrt(Math.max(0, v.y * v.y + 2 * B.g * (p.y - yFloor)))) / B.g;
    if (t < tHit) {
      p.addScaledVector(v, t); p.y -= 0.5 * B.g * t * t; spinT = t;
    } else {
      p.addScaledVector(v, tHit); p.y = yFloor; spinT = tHit;
      const vy1 = (v.y - B.g * tHit) * -B.rest;
      v.set(v.x * 0.45, vy1, v.z * 0.45);
      const t2 = 2 * vy1 / B.g;
      const tt = t - tHit;
      if (tt < t2) { p.addScaledVector(v, tt); p.y = yFloor + vy1 * tt - 0.5 * B.g * tt * tt; spinT += tt; }
      else {
        p.addScaledVector(v, t2); p.y = yFloor; spinT += t2;
        // slide to a stop
        const ts = Math.min(tt - t2, 0.35);
        p.x += v.x * (ts - ts * ts / 0.7); p.z += v.z * (ts - ts * ts / 0.7);
        spinT += 0.35 * (1 - Math.exp(-(tt - t2) / 0.12));
      }
    }
    o.position.copy(p);
    // tumble on from the orientation it hit with (no snap at the bonk), settling flat (top up) once on the ground
    const flat = Math.min(1, Math.max(0, (t - tHit) / 0.3));
    const fl = flat * flat * (3 - 2 * flat);
    const roll = 2 * Math.PI * B.spin * spinT;
    const qA = flightQ(S.hit, new THREE.Quaternion());
    qA.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), roll));
    const qFlat = new THREE.Quaternion().setFromEuler(this.e.set(0, 1.7, 0));
    o.quaternion.copy(qA).slerp(qFlat, fl);
    // the bonk ring: 0.28 s at the contact
    if (t < 0.28) {
      this.ring.visible = true;
      const k = t / 0.28;
      this.ring.position.copy(this.Pc);
      this.ring.scale.setScalar(0.25 + 0.75 * (1 - Math.pow(1 - k, 3)));
      this.ring.material.opacity = 0.9 * (1 - k);
    }
  }
}
