// BRP1 pack reader. Initial simulation phase (engine/brain/web/js/brp.js), copied unchanged below this line; the writer is
// engine/brain/prep/brp.py.
// BRP1 pack reader (the writer is tool/prep/brp.py): b'BRP1' | uint32 header length | header JSON | 8-aligned arrays.
const CTOR = { f4: Float32Array, u4: Uint32Array, i4: Int32Array, u2: Uint16Array, i2: Int16Array, u1: Uint8Array, i1: Int8Array };

export async function loadBRP(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error('pack ' + url + ': HTTP ' + r.status);
  const buf = await r.arrayBuffer();
  return parseBRP(buf, url);
}

export function parseBRP(buf, name = '') {
  const u8 = new Uint8Array(buf);
  if (String.fromCharCode(u8[0], u8[1], u8[2], u8[3]) !== 'BRP1') throw new Error('not a BRP1 pack: ' + name);
  const H = new DataView(buf).getUint32(4, true);
  const hdr = JSON.parse(new TextDecoder().decode(u8.subarray(8, 8 + H)));
  const base = 8 + H;
  const out = {};
  for (const [k, d] of Object.entries(hdr.arrays)) {
    if (d.dtype === 'f2') throw new Error('f2 arrays are not used by the renderer: ' + k);
    const C = CTOR[d.dtype];
    const n = d.shape.reduce((a, b) => a * b, 1);
    const off = base + d.offset;
    out[k] = (off % C.BYTES_PER_ELEMENT === 0) ? new C(buf, off, n) : new C(buf.slice(off, off + d.nbytes));
    out[k].shape = d.shape;
  }
  return { a: out, meta: hdr.meta || {} };
}
