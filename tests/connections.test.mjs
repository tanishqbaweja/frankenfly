// Property tests for web/js/live/connections.js: the live brain's connection pack and our surgery on it (P7 to P9).
import test from 'node:test';
import assert from 'node:assert/strict';
import fc from 'fast-check';
import { pack, targetOf, countOf, decodePack, scrambled, snip } from '../web/js/live/connections.js';

// a random small brain: n neurons, out-rows with distinct ascending targets and signed synapse counts
const brain = fc.integer({ min: 1, max: 40 }).chain((n) => fc.record({
  n: fc.constant(n),
  rows: fc.array(fc.uniqueArray(fc.tuple(fc.integer({ min: 0, max: n - 1 }), fc.integer({ min: -2591, max: 2591 }).filter((c) => c !== 0)),
    { selector: (t) => t[0], maxLength: n }), { minLength: n, maxLength: n }),
}));

const varint = (vals) => {          // tools/export_live.py's encoder, in JS
  const out = [];
  for (let v of vals) { do { let b = v & 0x7f; v = Math.floor(v / 128); if (v) b |= 0x80; out.push(b); } while (v); }
  return Uint8Array.from(out);
};
const encode = ({ n, rows }) => {
  const sorted = rows.map((r) => [...r].sort((a, b) => a[0] - b[0]));
  const deg = sorted.map((r) => r.length), col = [], wgt = [];
  for (const r of sorted) r.forEach(([t, c], k) => { col.push(k ? t - r[k - 1][0] : t); wgt.push(c < 0 ? -2 * c - 1 : 2 * c); });
  return { bDeg: varint(deg), bCol: varint(col), bWgt: varint(wgt), nnz: col.length, sorted };
};

test('P7: the pack round-trips every target and signed count', () => {
  fc.assert(fc.property(fc.integer({ min: 0, max: 0x3ffff }), fc.integer({ min: -8192, max: 8191 }), (t, c) => {
    const p = pack(t, c);
    assert.equal(targetOf(p), t);
    assert.equal(countOf(p), c);
    assert.ok(p >= 0 && p <= 0xffffffff);
  }));
});

test('P7: decodePack rebuilds the exporter streams exactly', () => {
  fc.assert(fc.property(brain, (b) => {
    const { bDeg, bCol, bWgt, nnz, sorted } = encode(b);
    const { rowptr, edges } = decodePack(bDeg, bCol, bWgt, b.n, nnz);
    assert.equal(rowptr[b.n], nnz);
    sorted.forEach((r, i) => {
      assert.equal(rowptr[i + 1] - rowptr[i], r.length);
      r.forEach(([t, c], k) => { assert.equal(targetOf(edges[rowptr[i] + k]), t); assert.equal(countOf(edges[rowptr[i] + k]), c); });
    });
  }));
});

test('P7: decodePack maps targets written in a locality order back to graph indices', () => {
  fc.assert(fc.property(brain.chain((b) => fc.record({ b: fc.constant(b), seed: fc.integer() })), ({ b, seed }) => {
    // a random permutation: number k is graph neuron perm[k]; the exporter writes rank[target], ascending per row
    const perm = Array.from({ length: b.n }, (_, i) => i);
    let s = seed >>> 0;
    for (let i = b.n - 1; i > 0; i--) { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; const j = s % (i + 1); [perm[i], perm[j]] = [perm[j], perm[i]]; }
    const rank = new Array(b.n);
    perm.forEach((g, k) => { rank[g] = k; });
    const rows = b.rows.map((r) => r.map(([t, c]) => [rank[t], c]));
    const { bDeg, bCol, bWgt, nnz, sorted } = encode({ n: b.n, rows });
    const { rowptr, edges } = decodePack(bDeg, bCol, bWgt, b.n, nnz, Uint32Array.from(perm));
    sorted.forEach((r, i) => r.forEach(([k, c], j) => {
      assert.equal(targetOf(edges[rowptr[i] + j]), perm[k]);
      assert.equal(countOf(edges[rowptr[i] + j]), c);
    }));
  }));
});

test('P8: the scramble keeps every out-row (length and counts) and every in-degree; only targets move', () => {
  fc.assert(fc.property(brain, fc.integer(), (b, seed) => {
    const { bDeg, bCol, bWgt, nnz } = encode(b);
    const { edges } = decodePack(bDeg, bCol, bWgt, b.n, nnz);
    const s = scrambled(edges, seed);
    assert.equal(s.length, edges.length);
    for (let e = 0; e < edges.length; e++) assert.equal(countOf(s[e]), countOf(edges[e]));
    const inDeg = (ed) => { const d = new Array(b.n).fill(0); for (const p of ed) d[targetOf(p)]++; return d; };
    assert.deepEqual(inDeg(s), inDeg(edges));
    assert.deepEqual(scrambled(edges, seed), s);                 // deterministic per seed
    assert.notEqual(s, edges);                                   // a new array; the real wiring is kept
  }));
});

test('P9: snip zeroes exactly the connections from one set to another, and nothing else', () => {
  fc.assert(fc.property(brain, fc.uniqueArray(fc.nat(39)), fc.uniqueArray(fc.nat(39)), (b, A, B) => {
    const from = A.filter((i) => i < b.n), to = B.filter((i) => i < b.n);
    const { bDeg, bCol, bWgt, nnz } = encode(b);
    const { rowptr, edges } = decodePack(bDeg, bCol, bWgt, b.n, nnz);
    const before = new Uint32Array(edges);
    const cut = snip(edges, rowptr, from, to);
    let expect = 0;
    for (let i = 0; i < b.n; i++) for (let e = rowptr[i]; e < rowptr[i + 1]; e++) {
      const hit = from.includes(i) && to.includes(targetOf(before[e]));
      if (hit) expect++;
      assert.equal(targetOf(edges[e]), targetOf(before[e]));
      assert.equal(countOf(edges[e]), hit ? 0 : countOf(before[e]));
    }
    assert.equal(cut, expect);
    assert.equal(snip(edges, rowptr, from, to), 0);              // already cut: nothing more to cut
  }));
});
