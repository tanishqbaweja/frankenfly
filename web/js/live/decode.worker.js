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
  const out = await download(url, expect, onBytes);
  if (cache) { try { await cache.put(key, new Response(out)); } catch (e) { /* quota: fine */ } }
  return out;
}

// A download that stalls (no bytes for STALL_MS) is aborted and tried again, up to three times; the progress it had
// reported is taken back. Without this, a stalled connection left the bar frozen for good.
const STALL_MS = 15000;
async function download(url, expect, onBytes) {
  const name = url.split('/').pop();
  for (let attempt = 1; ; attempt++) {
    const ctl = new AbortController();
    let lastAt = Date.now(), counted = 0;
    const watch = setInterval(() => { if (Date.now() - lastAt > STALL_MS) ctl.abort(); }, 1000);
    try {
      const res = await fetch(url, { signal: ctl.signal, cache: attempt > 1 ? 'reload' : 'default' });
      if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
      const out = new Uint8Array(expect);
      let off = 0;
      const rd = res.body.getReader();
      for (;;) {
        const { done, value } = await rd.read();
        if (done) break;
        lastAt = Date.now();
        if (off + value.length > expect) throw new Error(`${name}: larger than expected`);
        out.set(value, off);
        off += value.length;
        counted += value.length;
        onBytes(value.length);
      }
      if (off !== expect) throw new Error(`${name}: ${off} of ${expect} bytes`);
      return out;
    } catch (e) {
      onBytes(-counted);
      const stalled = ctl.signal.aborted, network = e instanceof TypeError;
      if (attempt >= 3 || !(stalled || network)) throw stalled ? new Error(`${name}: the download stalled three times`) : e;
    } finally {
      clearInterval(watch);
    }
  }
}

self.onmessage = async (ev) => {
  const { base, meta } = ev.data;
  try {
    const { n, nnz, files } = meta;
    const names = ['deg.bin', 'col.bin', 'wgt.bin'].concat(files['perm.bin'] ? ['perm.bin'] : [], files['stripes.bin'] ? ['stripes.bin'] : []);
    const total = names.reduce((a, f) => a + files[f].bytes, 0);
    let got = 0, last = 0;
    const tick = (k) => {
      got += k;
      const now = performance.now();
      if (now - last > 80) { last = now; self.postMessage({ type: 'progress', phase: 'download', done: got, total }); }
    };
    const bufs = await Promise.all(names.map((f) => fetchBytes(`${base}${f}`, files[f].sha256, files[f].bytes, tick)));
    const by = Object.fromEntries(names.map((f, k) => [f, bufs[k]]));
    self.postMessage({ type: 'progress', phase: 'decode', done: total, total });
    const bPerm = by['perm.bin'], bStr = by['stripes.bin'];
    const perm = bPerm ? new Uint32Array(bPerm.buffer, bPerm.byteOffset, bPerm.byteLength >> 2) : null;
    const { rowptr, edges } = decodePack(by['deg.bin'], by['col.bin'], by['wgt.bin'], n, nnz, perm);
    const stripes = bStr ? new Uint32Array(bStr.buffer, bStr.byteOffset, bStr.byteLength >> 2) : null;
    self.postMessage({ type: 'done', rowptr, edges, stripes }, [rowptr.buffer, edges.buffer].concat(stripes ? [stripes.buffer] : []));
  } catch (e) {
    self.postMessage({ type: 'error', message: String((e && e.message) || e) });
  }
};
