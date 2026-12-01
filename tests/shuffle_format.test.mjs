// Property tests for web/js/shuffle.js (P5) and web/js/format.js (P6).
import test from 'node:test';
import assert from 'node:assert/strict';
import fc from 'fast-check';
import { shuffleTargets, degrees } from '../web/js/shuffle.js';
import { formatKN, shareKN } from '../web/js/format.js';

const graph = fc.array(fc.tuple(fc.integer({ min: 0, max: 60 }), fc.integer({ min: 0, max: 60 }), fc.integer({ min: -300, max: 600 })), { maxLength: 300 });

test('P5: the degree-preserving shuffle keeps every in- and out-degree', () => {
  fc.assert(fc.property(graph, fc.integer(), (links, seed) => {
    const s = shuffleTargets(links, seed);
    assert.equal(s.length, links.length);
    const a = degrees(links), b = degrees(s);
    assert.deepEqual([...a.out.entries()].sort(), [...b.out.entries()].sort());
    assert.deepEqual([...a.inn.entries()].sort(), [...b.inn.entries()].sort());
    // sources and weights stay with their link; only targets move
    s.forEach((l, i) => { assert.equal(l[0], links[i][0]); assert.equal(l[2], links[i][2]); });
  }));
});

test('P5: the shuffle is deterministic per seed', () => {
  fc.assert(fc.property(graph, fc.integer(), (links, seed) => {
    assert.deepEqual(shuffleTargets(links, seed), shuffleTargets(links, seed));
  }));
});

test('P6: formatKN prints k/n with k <= n and never a percentage', () => {
  fc.assert(fc.property(fc.integer({ min: 0, max: 10000 }), fc.integer({ min: 0, max: 10000 }), (a, b) => {
    const k = Math.min(a, b), n = Math.max(a, b);
    const s = formatKN({ k, n });
    assert.equal(s, `${k}/${n}`);
    assert.ok(!s.includes('%'));
    const sh = shareKN({ k, n });
    assert.ok(sh >= 0 && sh <= 1);
  }));
  assert.equal(formatKN({ k: 5, n: 3 }), null);
  assert.equal(formatKN(null), null);
});
