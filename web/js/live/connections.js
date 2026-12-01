// The connection pack and our surgery on it, as pure functions (shared by decode.worker.js and engine.js, and tested in
// tests/connections.test.mjs). One connection = one uint32: target neuron in the low 18 bits (MaleCNS has 166,700
// neurons < 2^18), signed synapse count + 8192 in the high 14 bits (|count| <= 2,591 in MaleCNS v1.0).
export const TARGET_MASK = 0x3ffff;
const HIGH = ~TARGET_MASK;

export const pack = (target, count) => (target | ((count + 8192) << 18)) >>> 0;
export const targetOf = (p) => p & TARGET_MASK;
export const countOf = (p) => (p >>> 18) - 8192;

/** LEB128 varints from buf into out[0..n); throws unless the stream is used up exactly. */
export function varints(buf, n, out) {
  let i = 0;
  for (let k = 0; k < n; k++) {
    let b = buf[i++], x = b & 0x7f;
    if (b & 0x80) {
      b = buf[i++]; x |= (b & 0x7f) << 7;
      if (b & 0x80) {
        b = buf[i++]; x |= (b & 0x7f) << 14;
        if (b & 0x80) {
          b = buf[i++]; x |= (b & 0x7f) << 21;
          if (b & 0x80) { b = buf[i++]; x = (x >>> 0) + (b & 0x0f) * 268435456; }
        }
      }
    }
    out[k] = x;
  }
  if (i !== buf.length) throw new Error(`varint stream: ${i} of ${buf.length} bytes used`);
  return out;
}

/** The exported streams (tools/export_live.py) -> { rowptr: Uint32Array(n+1), edges: Uint32Array(nnz) }. perm
 * (Uint32Array(n), optional): the targets were written as numbers in a locality order; perm[k] is number k's graph
 * index. The returned edges always hold graph indices. */
export function decodePack(bDeg, bCol, bWgt, n, nnz, perm = null) {
  const deg = varints(bDeg, n, new Uint32Array(n));
  const rowptr = new Uint32Array(n + 1);
  for (let i = 0; i < n; i++) rowptr[i + 1] = rowptr[i] + deg[i];
  if (rowptr[n] !== nnz) throw new Error(`degrees sum to ${rowptr[n]}, expected ${nnz}`);
  const edges = varints(bCol, nnz, new Uint32Array(nnz));
  for (let i = 0; i < n; i++) for (let e = rowptr[i] + 1; e < rowptr[i + 1]; e++) edges[e] += edges[e - 1];
  if (perm) {
    if (perm.length !== n) throw new Error(`perm has ${perm.length} entries, expected ${n}`);
    for (let e = 0; e < nnz; e++) {
      const k = edges[e];
      if (k >= n) throw new Error('a target number is out of range');
      edges[e] = perm[k];
    }
  }
  let p = 0;                                     // weights straight into each pack (no second large array)
  for (let e = 0; e < nnz; e++) {
    let b = bWgt[p++], z = b & 0x7f;
    if (b & 0x80) { b = bWgt[p++]; z |= (b & 0x7f) << 7; if (b & 0x80) { b = bWgt[p++]; z |= (b & 0x7f) << 14; } }
    const c = (z >>> 1) ^ -(z & 1);              // zigzag -> signed count
    if (c < -8192 || c > 8191 || edges[e] > TARGET_MASK) throw new Error('a connection does not fit the 18 + 14 bit pack');
    edges[e] = pack(edges[e], c);
  }
  if (p !== bWgt.length) throw new Error(`weight stream: ${p} of ${bWgt.length} bytes used`);
  return { rowptr, edges };
}

export function mulberry32(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The scrambled control: every connection's target swapped at random (Fisher-Yates over the targets only), so each
 * neuron keeps its outgoing connections' counts and number, and its number of incoming ones. Returns a new array. */
export function scrambled(edges, seed) {
  const ed = new Uint32Array(edges);
  const rnd = mulberry32(seed);
  for (let e = ed.length - 1; e > 0; e--) {
    const j = Math.floor(rnd() * (e + 1));
    const a = ed[e] & TARGET_MASK, b = ed[j] & TARGET_MASK;
    ed[e] = ((ed[e] & HIGH) | b) >>> 0;
    ed[j] = ((ed[j] & HIGH) | a) >>> 0;
  }
  return ed;
}

/** In place: zero the count of every connection from a neuron in `from` to a neuron in `to`; returns how many. */
export function snip(edges, rowptr, from, to) {
  const T = new Set(to);
  let cut = 0;
  for (const i of from) {
    for (let e = rowptr[i]; e < rowptr[i + 1]; e++) {
      if (T.has(edges[e] & TARGET_MASK) && (edges[e] >>> 18) !== 8192) { edges[e] = pack(edges[e] & TARGET_MASK, 0); cut++; }
    }
  }
  return cut;
}
