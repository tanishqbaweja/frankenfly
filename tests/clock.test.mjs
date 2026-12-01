// Property tests for web/js/clock.js (design.md properties P1, P2, P3).
import test from 'node:test';
import assert from 'node:assert/strict';
import fc from 'fast-check';
import { simToX, xToSim, spikesIn, countIn, activity, inWindows, lowerBound } from '../web/js/clock.js';

const sortedSpikes = fc.array(fc.double({ min: 0, max: 60, noNaN: true }), { maxLength: 400 }).map((a) => a.sort((x, y) => x - y));

test('P1: timeline mapping round-trips and is monotonic', () => {
  fc.assert(fc.property(
    fc.double({ min: 0, max: 30, noNaN: true }), fc.double({ min: 0.01, max: 60, noNaN: true }),
    fc.double({ min: 0, max: 500, noNaN: true }), fc.double({ min: 1, max: 4000, noNaN: true }),
    fc.double({ min: 0, max: 1, noNaN: true }), fc.double({ min: 0, max: 1, noNaN: true }),
    (t0, span, x0, w, fa, fb) => {
      const t1 = t0 + span;
      const ta = t0 + fa * span, tb = t0 + fb * span;
      const back = xToSim(simToX(ta, t0, t1, x0, w), t0, t1, x0, w);
      assert.ok(Math.abs(back - ta) <= 1e-9 * Math.max(1, t1));
      if (ta < tb) assert.ok(simToX(ta, t0, t1, x0, w) <= simToX(tb, t0, t1, x0, w));
    }));
});

test('P2: spikesIn returns exactly the spikes in [a, b)', () => {
  fc.assert(fc.property(sortedSpikes, fc.double({ min: -1, max: 61, noNaN: true }), fc.double({ min: -1, max: 61, noNaN: true }),
    (arr, p, q) => {
      const a = Math.min(p, q), b = Math.max(p, q);
      const want = arr.filter((x) => x >= a && x < b);
      assert.deepEqual(spikesIn(arr, a, b), want);
      assert.equal(countIn(arr, a, b), want.length);
    }));
});

test('lowerBound is the first index with arr[i] >= t', () => {
  fc.assert(fc.property(sortedSpikes, fc.double({ min: -1, max: 61, noNaN: true }), (arr, t) => {
    const i = lowerBound(arr, t);
    assert.ok(i === arr.length || arr[i] >= t);
    assert.ok(i === 0 || arr[i - 1] < t);
  }));
});

test('P3: the activity kernel is bounded and decays in a gap', () => {
  fc.assert(fc.property(sortedSpikes, fc.double({ min: 0, max: 60, noNaN: true }), fc.double({ min: 0.005, max: 0.5, noNaN: true }),
    fc.double({ min: 0, max: 0.3, noNaN: true }),
    (arr, t, tau, gap) => {
      const a = activity(arr, t, tau);
      assert.ok(a >= 0);
      assert.ok(a <= countIn(arr, t - 6 * tau, t + 1e-12) + 1e-9);
      // later inside a gap with no new spikes, activity never grows
      const next = arr.find((x) => x > t + 1e-12);
      const later = t + gap;
      if (next === undefined || next > later) assert.ok(activity(arr, later, tau) <= a + 1e-9);
    }));
});

test('inWindows agrees with a linear scan', () => {
  const wins = fc.array(fc.tuple(fc.double({ min: 0, max: 50, noNaN: true }), fc.double({ min: 0.001, max: 2, noNaN: true })), { maxLength: 30 })
    .map((xs) => {
      const s = xs.map(([a, d]) => [a, a + d]).sort((p, q) => p[0] - q[0]);
      const out = [];
      for (const w of s) { if (out.length && w[0] < out[out.length - 1][1]) continue; out.push(w); }
      return out;
    });
  fc.assert(fc.property(wins, fc.double({ min: -1, max: 55, noNaN: true }), (ws, t) => {
    assert.equal(inWindows(ws, t), ws.some(([a, b]) => t >= a && t < b));
  }));
});
