// Fix1 pass (2026-11-02, game/RUN2_FIX_NOTES.txt; look check M1): the floating "?" / brick row and the fly's leaps.
// Since the run-2 pass placed the row lower (blockrow=frame, rowclear=labels: 6.9-9.9 mm high, 10 mm behind the walking
// line), the apex of some leaps (run 1 e1, 88001 e1) is drawn right over a block, which reads as bumping it (the block
// does not react). rowjumpgap=1 leaves out every block whose screen box meets a recorded leap: the fly's body box
// (neutral pose, legs included, wings not; grown by rowjumppad mm on every side) at the recorded root pose, sampled every
// 2 ms of sim time from the jump's escape spike to its landing. The camera is orthographic, so a block and the fly meet
// on screen exactly when their boxes meet in screen x and screen up (depth does not matter); the test needs no camera
// and holds for every frame. It is decided once per run from the recording, like the row's own fit: static scenery,
// not a camera move or an effect keyed to time. Pure functions (render mode stays deterministic); node runs them too.
import * as THREE from 'three';
import { SIM_TO_THREE, s2t } from './util.js';

const HALF = 1.5 * 0.975;          // half the width of a block as level.js draws it (2-unit cube x 1.5 x 0.975, mm)

// the blocks (indices into level.blocks) whose screen box meets a leap. o: {level, B, rec, jumps: [{ts, land}],
// boxMin, boxMax (THREE.Vector3, the fly's body box in its group frame), pad (mm), pitch (rad), offset (THREE.Vector3:
// the row's placement, three.js axes), step (sim s)}. Returns [{i, type, x, z, jump, t}] (the first meeting).
export function leapGapBlocks(o) {
  const { level, B, rec, jumps } = o;
  const pad = Number.isFinite(o.pad) ? o.pad : 0.6, step = o.step || 0.002;
  const cP = Math.cos(o.pitch || 0), sP = Math.abs(Math.sin(o.pitch || 0));
  const off = o.offset || new THREE.Vector3();
  const blocks = (level.blocks || []).map((b, i) => {
    const c = s2t(b.x * B, b.y * B, (b.z + 0.5) * B, new THREE.Vector3()).add(off);
    const up = c.y * cP - c.z * Math.sin(o.pitch || 0), hu = HALF * (cP + sP);
    return { i, type: b.type, x0: c.x - HALF, x1: c.x + HALF, u0: up - hu, u1: up + hu };
  });
  const lo = o.boxMin.clone().subScalar(pad), hi = o.boxMax.clone().addScalar(pad);
  const corners = [];
  for (const x of [lo.x, hi.x]) for (const y of [lo.y, hi.y]) for (const z of [lo.z, hi.z]) corners.push(new THREE.Vector3(x, y, z));
  const q = new THREE.Quaternion(), p = new THREE.Vector3(), w = new THREE.Vector3();
  const hit = new Map();
  jumps.forEach((J, ji) => {
    for (let t = J.ts; t <= J.land + 1e-9; t += step) {
      const s = rec.sample(t);
      s2t(s.pos[0], s.pos[1], s.pos[2], p);
      q.copy(SIM_TO_THREE).multiply(s.quat);
      let x0 = Infinity, x1 = -Infinity, u0 = Infinity, u1 = -Infinity;
      for (const c of corners) {
        w.copy(c).applyQuaternion(q).add(p);
        const up = w.y * cP - w.z * Math.sin(o.pitch || 0);
        x0 = Math.min(x0, w.x); x1 = Math.max(x1, w.x); u0 = Math.min(u0, up); u1 = Math.max(u1, up);
      }
      for (const b of blocks) {
        if (hit.has(b.i)) continue;
        if (b.x1 >= x0 && b.x0 <= x1 && b.u1 >= u0 && b.u0 <= u1) hit.set(b.i, { i: b.i, type: b.type, jump: ji + 1, t: +t.toFixed(4),
          x: +(0.5 * (b.x0 + b.x1)).toFixed(2), up: +(0.5 * (b.u0 + b.u1)).toFixed(2) });
      }
    }
  });
  return [...hit.values()].sort((a, b) => a.i - b.i);
}

// hide those blocks: their instances (one per mesh of the block's model, level.js "instanced") get a zero-scale matrix,
// so they draw nothing and cast no shadow. blockGroups = [bricks, "?" blocks] as level.js builds them, in level order.
export function hideBlockInstances(blockGroups, level, idxs) {
  const hide = new Set(idxs);
  const count = { brick: 0, question: 0 };
  const gi = { brick: 0, question: 1 };
  const zero = new THREE.Matrix4().makeScale(0, 0, 0);
  let n = 0;
  (level.blocks || []).forEach((b, i) => {
    if (!(b.type in count)) return;
    const k = count[b.type]++;
    if (!hide.has(i)) return;
    const g = blockGroups[gi[b.type]];
    if (!g) return;
    for (const im of g.children) if (im.isInstancedMesh && k < im.count) { im.setMatrixAt(k, zero); im.instanceMatrix.needsUpdate = true; }
    n++;
  });
  return n;
}
