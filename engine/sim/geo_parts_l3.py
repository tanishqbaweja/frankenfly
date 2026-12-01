"""Level run L3 (local, before the plan): light local geometry check (numpy + json only; no physics, no simulation): forward kinematics of RECORDED run-2
poses with the replay page's NeuroMechFly manifest (flygym meshes), to see where the mouthparts, antennae and tarsi are
while the fly walks. Usage: py -I fk_geo.py <recording.json> <manifest.json> <meshes.bin> <out.json>"""
import json
import math
import sys

import numpy as np

rec_p, man_p, bin_p, out_p = sys.argv[1:5]
R = json.load(open(rec_p))
M = json.load(open(man_p))
raw = open(bin_p, 'rb').read()


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qmat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axang(ax, a):
    ax = np.asarray(ax, float)
    return np.array([math.cos(a / 2)] + list(math.sin(a / 2) * ax))


def mesh(name):
    m = M['meshes'][name]
    nv = m['n_vert']
    P = np.frombuffer(raw, dtype=np.float32, count=nv * 3, offset=m['pos_offset']).reshape(nv, 3).astype(float)
    return P


segs = M['segments']
by = {s['name']: s for s in segs}
axes = {k: np.array(v, float) for k, v in M['dof_axes'].items()}
flipped = set(M['right_side_flipped_axes'])
jn = R['fly']['joint_names']
order = R['fly']['axis_order']
dofs = {}
for i, n in enumerate(jn):
    p, c, ax = n.split('-')
    dofs.setdefault(c, {})[ax] = i
verts = {}
for s in segs:
    P = mesh(s['mesh'])
    if s['mirror']:
        P = P * np.array([1, -1, 1.0])
    verts[s['name']] = P

PARTS = dict(haustellum=['c_haustellum'], rostrum=['c_rostrum'], head=['c_head'], eyes=['l_eye', 'r_eye'],
             antenna=['l_pedicel', 'l_funiculus', 'l_arista', 'r_pedicel', 'r_funiculus', 'r_arista'],
             lf_tarsus=[f'lf_tarsus{i}' for i in range(1, 6)], rf_tarsus=[f'rf_tarsus{i}' for i in range(1, 6)],
             lm_tarsus=[f'lm_tarsus{i}' for i in range(1, 6)], rm_tarsus=[f'rm_tarsus{i}' for i in range(1, 6)],
             lh_tarsus=[f'lh_tarsus{i}' for i in range(1, 6)], rh_tarsus=[f'rh_tarsus{i}' for i in range(1, 6)],
             lf_tibia=['lf_tibia'], rf_tibia=['rf_tibia'], thorax=['c_thorax'])


def fk(frame):
    root = frame['root']
    q = frame['q']
    W = {}
    for s in segs:
        nm = s['name']
        if s['parent'] is None:
            W[nm] = (np.array(root[:3]), np.array(root[3:7]))
            continue
        pp, pq = W[s['parent']]
        lq = np.array(s['quat_wxyz'], float)
        side_r = nm.startswith('r')
        for ax in order:
            if nm in dofs and ax in dofs[nm]:
                a = q[dofs[nm][ax]]
                v = axes[ax].copy()
                if side_r and ax in flipped:
                    v = -v
                lq = qmul(lq, axang(v, a))
        wp = pp + np.dot(qmat(pq), np.array(s['pos'], float))
        wq = qmul(pq, lq)
        W[nm] = (wp, wq)
    return W


fr = R['frames']
walk = [f for f in fr if f['walk'][0] == 1]
stand = [f for f in fr if f['walk'][0] == 0]
out = {}
for lab, FS in (('walking', walk[::4]), ('standing', stand[::8])):
    res = {k: dict(zmin=[], zmax=[], xfront=[], xback=[], ymin=[], ymax=[]) for k in PARTS}
    for f in FS:
        W = fk(f)
        # head geom centre proxy: the head mesh vertex mean
        hp, hq = W['c_head']
        Hc = np.dot(qmat(hq), verts['c_head'].mean(0)) + hp
        tp, tq = W['c_thorax']
        Rth = qmat(tq)
        fwd = Rth[:, 0].copy()
        fwd[2] = 0
        fwd /= np.linalg.norm(fwd)
        left = np.array([-fwd[1], fwd[0], 0.0])
        for k, names in PARTS.items():
            pts = []
            for nm in names:
                p, qq = W[nm]
                pts.append(np.dot(qmat(qq), verts[nm].T).T + p)
            pts = np.concatenate(pts)
            rel = pts - Hc
            res[k]['zmin'].append(pts[:, 2].min())
            res[k]['zmax'].append(pts[:, 2].max())
            res[k]['xfront'].append(np.dot(rel, fwd).max())
            res[k]['xback'].append(np.dot(rel, fwd).min())
            res[k]['ymin'].append(np.dot(rel, left).min())
            res[k]['ymax'].append(np.dot(rel, left).max())
        res.setdefault('head_centre_z', []).append(Hc[2])
    summ = {}
    for k, d in res.items():
        if k == 'head_centre_z':
            a = np.array(d)
            summ[k] = [round(float(np.percentile(a, p)), 3) for p in (0, 5, 50, 95, 100)]
            continue
        summ[k] = {m: [round(float(np.percentile(np.array(v), p)), 3) for p in (0, 5, 50, 95, 100)] for m, v in d.items()}
    out[lab] = dict(n=len(FS), parts=summ)
json.dump(out, open(out_p, 'w'), indent=1)
for lab in out:
    print(lab, out[lab]['n'], 'head centre z (0,5,50,95,100 pct):', out[lab]['parts']['head_centre_z'])
    for k in PARTS:
        d = out[lab]['parts'][k]
        print(f'  {k:11s} zmin {d["zmin"]} zmax {d["zmax"]} front(rel head) {d["xfront"]} back {d["xback"]} '
              f'y {d["ymin"][2]}..{d["ymax"][2]}')
