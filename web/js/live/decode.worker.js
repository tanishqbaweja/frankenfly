// Frankenfly live brain: download and decode the MaleCNS connection pack (tools/export_live.py) off the main thread.
// A module worker. In: { base, meta }. Out: progress messages, then { rowptr: Uint32Array(n+1), edges: Uint32Array(nnz) }
// (transferred). The pack format is in connections.js.
import { decodePack } from './connections.js';

const CACHE = 'frankenfly-live-v1';

async function fetchBytes(url, sha, expect, onBytes) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch (e) { /* no Cache Storage (private window): plain fetch */ }
  const key = `${url}?sha=${sha}`;
  if (cache) {
    try {
      const hit = await cache.match(key);
      if (hit) {
        const b = new Uint8Array(await hit.arrayBuffer());
        if (b.length === expect) { onBytes(b.length); return b; }
      }
    } catch (e) { /* fall through to the network */ }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url.split('/').pop()}: HTTP ${res.status}`);
  const out = new Uint8Array(expect);
  let off = 0;
  const rd = res.body.getReader();
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    if (off + value.length > expect) throw new Error(`${url.split('/').pop()}: larger than expected`);
    out.set(value, off);
    off += value.length;
    onBytes(value.length);
  }
  if (off !== expect) throw new Error(`${url.split('/').pop()}: ${off} of ${expect} bytes`);
  if (cache) { try { await cache.put(key, new Response(out)); } catch (e) { /* quota: fine */ } }
  return out;
}

self.onmessage = async (ev) => {
  const { base, meta } = ev.data;
  try {
    const { n, nnz, files } = meta;
    const names = ['deg.bin', 'col.bin', 'wgt.bin'].concat(files['stripes.bin'] ? ['stripes.bin'] : []);
    const total = names.reduce((a, f) => a + files[f].bytes, 0);
    let got = 0, last = 0;
    const tick = (k) => {
      got += k;
      const now = performance.now();
      if (now - last > 80) { last = now; self.postMessage({ type: 'progress', phase: 'download', done: got, total }); }
    };
    const [bDeg, bCol, bWgt, bStr] = await Promise.all(names.map((f) => fetchBytes(`${base}${f}`, files[f].sha256, files[f].bytes, tick)));
    self.postMessage({ type: 'progress', phase: 'decode', done: total, total });
    const { rowptr, edges } = decodePack(bDeg, bCol, bWgt, n, nnz);
    const stripes = bStr ? new Uint32Array(bStr.buffer, bStr.byteOffset, bStr.byteLength >> 2) : null;
    self.postMessage({ type: 'done', rowptr, edges, stripes }, [rowptr.buffer, edges.buffer].concat(stripes ? [stripes.buffer] : []));
  } catch (e) {
    self.postMessage({ type: 'error', message: String((e && e.message) || e) });
  }
};
