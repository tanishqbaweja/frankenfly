"""Cut a meshes pack down to the neurons a bundle needs (array slicing only; runs locally in a second).

    py -I tool/prep/subset_meshes.py <in meshes_key.brp> <out.brp> <label>[,<label>...]

Keeps the listed labels (or bodyIds) in pack order, re-offsetting vertex, index and skeleton arrays.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brp  # noqa: E402


def subset(src, dst, labels):
    A, meta = brp.read(src)
    want = set(labels)
    keep = [i for i, n in enumerate(meta['neurons']) if n['label'] in want or str(n['bodyId']) in want]
    missing = want - set(meta['neurons'][i]['label'] for i in keep) - set(str(meta['neurons'][i]['bodyId']) for i in keep)
    if missing:
        raise SystemExit('not in pack: %s' % sorted(missing))
    out = {k: [] for k in ['pos', 'nrm', 'vskel', 'idx', 'skel_pos', 'skel_par', 'skel_rad', 'skel_dist']}
    vo, io_, so = [0], [0], [0]
    info = []
    for i in keep:
        v0, v1 = int(A['vert_off'][i]), int(A['vert_off'][i + 1])
        i0, i1 = int(A['idx_off'][i]), int(A['idx_off'][i + 1])
        s0, s1 = int(A['skel_off'][i]), int(A['skel_off'][i + 1])
        out['pos'].append(A['pos'][v0:v1])
        out['nrm'].append(A['nrm'][v0:v1])
        out['vskel'].append((A['vskel'][v0:v1].astype(np.int64) - s0 + so[-1]).astype(np.uint32))
        out['idx'].append((A['idx'].reshape(-1)[i0:i1].astype(np.int64) - v0 + vo[-1]).astype(np.uint32))
        out['skel_pos'].append(A['skel_pos'][s0:s1])
        par = A['skel_par'][s0:s1].astype(np.int64)
        out['skel_par'].append(np.where(par >= 0, par - s0 + so[-1], -1).astype(np.int32))
        out['skel_rad'].append(A['skel_rad'][s0:s1])
        out['skel_dist'].append(A['skel_dist'][s0:s1])
        vo.append(vo[-1] + (v1 - v0))
        io_.append(io_[-1] + (i1 - i0))
        so.append(so[-1] + (s1 - s0))
        info.append(meta['neurons'][i])
    arr = {k: np.concatenate(v) for k, v in out.items()}
    arr['vert_off'] = np.array(vo, np.uint32)
    arr['idx_off'] = np.array(io_, np.uint32)
    arr['skel_off'] = np.array(so, np.uint32)
    m = dict(meta)
    m['neurons'] = info
    m['subset_of'] = os.path.basename(src)
    brp.write(dst, arr, m)
    return len(keep)


if __name__ == '__main__':
    n = subset(sys.argv[1], sys.argv[2], [x for x in sys.argv[3].split(',') if x])
    print('kept', n, '->', sys.argv[2], os.path.getsize(sys.argv[2]))
