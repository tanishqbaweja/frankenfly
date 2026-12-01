"""BRP1: the brain renderer's small binary pack format (numpy writer and reader; the JS reader is web/js/brp.js).

Layout: b'BRP1' | uint32 header length H | header JSON (utf-8, space-padded to a multiple of 8) | data.
Header: {"arrays": {name: {"dtype": "f4|f2|u4|i4|u2|i2|u1|i1", "shape": [...], "offset": o, "nbytes": n}}, "meta": {...}}
Offsets are relative to the start of the data block and aligned to 8 bytes. Little-endian.
"""
import json
import struct

import numpy as np

DT = {'f4': np.float32, 'f2': np.float16, 'u4': np.uint32, 'i4': np.int32, 'u2': np.uint16, 'i2': np.int16,
      'u1': np.uint8, 'i1': np.int8}


def write(path, arrays, meta=None):
    hdr = {'arrays': {}, 'meta': meta or {}}
    blobs = []
    off = 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        code = next(k for k, v in DT.items() if np.dtype(v) == a.dtype)
        b = a.astype(a.dtype.newbyteorder('<'), copy=False).tobytes()
        hdr['arrays'][name] = {'dtype': code, 'shape': list(a.shape), 'offset': off, 'nbytes': len(b)}
        pad = (-len(b)) % 8
        blobs.append(b + b'\0' * pad)
        off += len(b) + pad
    hj = json.dumps(hdr, separators=(',', ':')).encode('utf-8')
    hj += b' ' * ((-len(hj) - 8) % 8)
    with open(path, 'wb') as f:
        f.write(b'BRP1')
        f.write(struct.pack('<I', len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def read(path):
    raw = open(path, 'rb').read()
    assert raw[:4] == b'BRP1', 'not a BRP1 file'
    H = struct.unpack('<I', raw[4:8])[0]
    hdr = json.loads(raw[8:8 + H].decode('utf-8'))
    base = 8 + H
    out = {}
    for name, d in hdr['arrays'].items():
        a = np.frombuffer(raw, dtype=np.dtype(DT[d['dtype']]).newbyteorder('<'), count=int(np.prod(d['shape'])) if d['shape'] else 1,
                          offset=base + d['offset'])
        out[name] = a.reshape(d['shape'])
    return out, hdr['meta']
