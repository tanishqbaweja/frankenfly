// The degree-preserving shuffle behind the "scrambled brain", for the scramble explainer (pure; no DOM).
// Each link (source -> target) keeps its source; the targets are permuted among all links. Every neuron therefore
// keeps its number of outgoing links (out-degree) and its number of incoming links (in-degree). This is the same
// construction the initial simulation phase's scrambled twin used (targets permuted). Property-tested in tests/shuffle.test.mjs.

/** Small deterministic PRNG (mulberry32). */
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** links: [[src, dst, w], ...] -> new array with the dst column permuted (Fisher-Yates, seeded). */
export function shuffleTargets(links, seed) {
  const r = rng(seed);
  const dst = links.map((l) => l[1]);
  for (let i = dst.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    const t = dst[i]; dst[i] = dst[j]; dst[j] = t;
  }
  return links.map((l, i) => [l[0], dst[i], l[2]]);
}

/** Out- and in-degree per node id of a link list. */
export function degrees(links) {
  const out = new Map(), inn = new Map();
  for (const [s, d] of links) {
    out.set(s, (out.get(s) || 0) + 1);
    inn.set(d, (inn.get(d) || 0) + 1);
  }
  return { out, inn };
}
