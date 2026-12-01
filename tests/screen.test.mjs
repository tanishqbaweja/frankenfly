// Property test for web/js/live/screen.js (P10): the silencing screen's candidate list.
import test from 'node:test';
import assert from 'node:assert/strict';
import fc from 'fast-check';
import { candidates } from '../web/js/live/screen.js';
import { pack } from '../web/js/live/connections.js';

const world = fc.integer({ min: 2, max: 30 }).chain((n) => fc.record({
  n: fc.constant(n),
  rows: fc.array(fc.array(fc.tuple(fc.integer({ min: 0, max: n - 1 }), fc.integer({ min: -50, max: 50 })), { maxLength: 8 }),
    { minLength: n, maxLength: n }),
  code: fc.array(fc.integer({ min: 0, max: 6 }), { minLength: n, maxLength: n }),     // 0 = no type
  targets: fc.uniqueArray(fc.integer({ min: 0, max: n - 1 }), { minLength: 1, maxLength: 3 }),
  top: fc.integer({ min: 1, max: 8 }),
}));

test('P10: candidates ranks types by their excitatory synapses onto the targets and lists all their cells', () => {
  fc.assert(fc.property(world, ({ n, rows, code, targets, top }) => {
    const rowptr = new Uint32Array(n + 1);
    rows.forEach((r, i) => { rowptr[i + 1] = rowptr[i] + r.length; });
    const edges = new Uint32Array(rowptr[n]);
    rows.forEach((r, i) => r.forEach(([t, c], k) => { edges[rowptr[i] + k] = pack(t, c); }));
    const names = ['A', 'B', 'C', 'D', 'E', 'F'];
    const res = candidates({ rowptrCPU: rowptr, edgesCPU: edges, n }, Uint16Array.from(code), names, targets, top);
    // brute force
    const syn = new Map();
    rows.forEach((r, i) => { if (!code[i]) return; for (const [t, c] of r) if (targets.includes(t)) syn.set(code[i], (syn.get(code[i]) || 0) + c); });
    const want = [...syn.values()].filter((v) => v > 0).sort((a, b) => b - a).slice(0, top);
    assert.deepEqual(res.map((r) => r.syn), want);
    for (const r of res) {
      assert.equal(r.syn, syn.get(r.ty));
      assert.equal(r.name, names[r.ty - 1]);
      assert.deepEqual(r.cells, code.map((c, i) => (c === r.ty ? i : -1)).filter((i) => i >= 0));
    }
  }));
});
