// Packs the remeshed fly body (arena/models/neuromechfly/fly_meshes_v2.bin, 17.4 MB) with meshoptimizer's codecs, so the
// Lab's first replay downloads about 4 MB instead of 11.8 MB:
//   positions  16-bit per axis inside each mesh's own box (error under 0.001% of the box)
//   normals    16-bit octahedral (error under 0.01 degrees)
//   indices    the index codec: every triangle stays in place with the same winding; some start at another corner
// Writes fly_meshes_v2_mopt.bin plus fly_meshes_v2_mopt.json (offsets, boxes, the round-trip check); the original
// manifest is not touched. The arena decodes it back into the original layout (float32 xyz, float32 normals, uint16 indices at the manifest's
// offsets), so the rig code is unchanged; the raw file stays as the fallback for browsers without WebAssembly.
// Needs the encoder, which is not a runtime dependency:  npm i --no-save meshoptimizer@0.22.0   (or set MESHOPT_PATH)
// Run: node tools/pack_fly_mesh.mjs
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIR = path.join(ROOT, 'web', 'arena', 'models', 'neuromechfly');
const VERSION = '0.22.0';
const mod = (f) => (process.env.MESHOPT_PATH ? pathToFileURL(path.join(process.env.MESHOPT_PATH, f)).href : `meshoptimizer/${f}`);
let MeshoptEncoder, MeshoptDecoder;
try {
  ({ MeshoptEncoder } = await import(mod('meshopt_encoder.module.js')));
  ({ MeshoptDecoder } = await import(mod('meshopt_decoder.module.js')));
} catch (e) {
  console.error(`The encoder is not installed: npm i --no-save meshoptimizer@${VERSION} (or set MESHOPT_PATH)`);
  process.exit(2);
}
await MeshoptEncoder.ready;
await MeshoptDecoder.ready;

const manPath = path.join(DIR, 'fly_manifest_v2.json');
const man = JSON.parse(fs.readFileSync(manPath, 'utf8'));
const raw = fs.readFileSync(path.join(DIR, man.bin.file));
if (raw.length !== man.bin.bytes) throw new Error('fly_meshes_v2.bin does not match its manifest');
const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);

const parts = [];
let at = 0;
const put = (u8) => { parts.push(Buffer.from(u8)); const o = at; at += u8.length; return [o, u8.length]; };
const packedMeshes = {};
let maxRel = 0, maxDeg = 0, rotated = 0;
for (const [name, m] of Object.entries(man.meshes)) {
  const n = m.n_vert;
  const P = new Float32Array(ab, m.pos_offset, n * 3);
  const N = new Float32Array(ab, m.nrm_offset, n * 3);
  const I = new Uint16Array(ab, m.idx_offset, m.n_index);
  // positions: 16 bits per axis in this mesh's box (x, y, z, pad: the vertex codec wants a stride of 8)
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], P[i * 3 + k]); hi[k] = Math.max(hi[k], P[i * 3 + k]); }
  const sc = lo.map((l, k) => (hi[k] - l) / 65535 || 1);
  const q = new Uint16Array(n * 4);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) q[i * 4 + k] = Math.round((P[i * 3 + k] - lo[k]) / sc[k]);
  const pos = put(MeshoptEncoder.encodeVertexBuffer(new Uint8Array(q.buffer), n, 8));
  // normals: 16-bit octahedral
  const n4 = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) n4[i * 4 + k] = N[i * 3 + k];
  const nrm = put(MeshoptEncoder.encodeVertexBuffer(MeshoptEncoder.encodeFilterOct(n4, n, 8, 16), n, 8));
  // indices
  const idx = put(MeshoptEncoder.encodeIndexBuffer(new Uint8Array(I.buffer, I.byteOffset, I.byteLength), m.n_index, 2));
  packedMeshes[name] = { pos, lo, sc, nrm, idx };

  // round trip, the way the arena decodes it
  const all = Buffer.concat(parts);
  const sub = ([o, l]) => new Uint8Array(all.buffer, all.byteOffset + o, l);
  const dq = new Uint8Array(n * 8); MeshoptDecoder.decodeVertexBuffer(dq, n, 8, sub(pos));
  const d16 = new Uint16Array(dq.buffer);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
    maxRel = Math.max(maxRel, Math.abs(lo[k] + d16[i * 4 + k] * sc[k] - P[i * 3 + k]) / (hi[k] - lo[k] || 1));
  }
  const dn = new Uint8Array(n * 8); MeshoptDecoder.decodeVertexBuffer(dn, n, 8, sub(nrm), 'OCTAHEDRAL');
  const o16 = new Int16Array(dn.buffer);
  for (let i = 0; i < n; i++) {
    const x = o16[i * 4], y = o16[i * 4 + 1], z = o16[i * 4 + 2], l = Math.hypot(x, y, z) || 1;
    const ln = Math.hypot(N[i * 3], N[i * 3 + 1], N[i * 3 + 2]) || 1;
    const c = (x * N[i * 3] + y * N[i * 3 + 1] + z * N[i * 3 + 2]) / (l * ln);
    maxDeg = Math.max(maxDeg, Math.acos(Math.min(1, c)) * 180 / Math.PI);
  }
  const di = new Uint8Array(m.n_index * 2); MeshoptDecoder.decodeIndexBuffer(di, m.n_index, 2, sub(idx));
  const D = new Uint16Array(di.buffer);
  for (let t = 0; t < m.n_index; t += 3) {
    const a0 = I[t], a1 = I[t + 1], a2 = I[t + 2], b0 = D[t], b1 = D[t + 1], b2 = D[t + 2];
    if (a0 === b0 && a1 === b1 && a2 === b2) continue;
    if ((a0 === b1 && a1 === b2 && a2 === b0) || (a0 === b2 && a1 === b0 && a2 === b1)) { rotated++; continue; }
    throw new Error(`${name}: triangle ${t / 3} changed`);
  }
}
if (maxRel > 1e-5 || maxDeg > 0.05) throw new Error(`round trip too lossy: position ${maxRel}, normal ${maxDeg} deg`);

const out = Buffer.concat(parts);
const file = 'fly_meshes_v2_mopt.bin';
fs.writeFileSync(path.join(DIR, file), out);
// the packing is described in its own file, so the original manifest stays byte for byte as it was
const packed = {
  file, bytes: out.length, md5: crypto.createHash('md5').update(out).digest('hex'),
  source: { manifest: 'fly_manifest_v2.json', file: man.bin.file, bytes: man.bin.bytes, md5: man.bin.md5 },
  codec: `meshoptimizer ${VERSION}: 16-bit positions in each mesh's box, 16-bit octahedral normals, the index codec`,
  check: `round trip: positions within ${(maxRel * 100).toExponential(1)}% of each box, normals within ${maxDeg.toFixed(3)} deg, `
    + `every triangle in place with its winding (${rotated} start at another corner)`,
  meshes: packedMeshes,
};
fs.writeFileSync(path.join(DIR, 'fly_meshes_v2_mopt.json'), JSON.stringify(packed) + '\n');
console.log(`${file}: ${(out.length / 1e6).toFixed(2)} MB (from ${(raw.length / 1e6).toFixed(2)} MB); ${packed.check}`);
