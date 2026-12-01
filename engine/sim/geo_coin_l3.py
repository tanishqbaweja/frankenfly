"""Level run L3 (local, before the plan): light local geometry check for the coin height (numpy + json only; no physics, no simulation): virtual coin spheres
placed by level run 1's coin rule on RECORDED run-2 walking (forward kinematics of the recorded poses with the replay's
NeuroMechFly manifest); which body part meets a sensor sphere first, for several centre heights.
Usage: py -I coin_geo.py <out.json> <manifest.json> <meshes.bin> <recording.json> [<recording.json> ...]"""
import json
import math
import sys

import numpy as np

out_p, man_p, bin_p = sys.argv[1:4]
recs = sys.argv[4:]
M = json.load(open(man_p))
raw = open(bin_p, 'rb').read()
RADIUS = 1.05
ZC = [0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.35]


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
    return np.array([math.cos(a / 2)] + list(math.sin(a / 2) * np.asarray(ax, float)))


segs = M['segments']
axes = {k: np.array(v, float) for k, v in M['dof_axes'].items()}
flipped = set(M['right_side_flipped_axes'])
verts = {}
for s in segs:
    m = M['meshes'][s['mesh']]
    P = np.frombuffer(raw, dtype=np.float32, count=m['n_vert'] * 3, offset=m['pos_offset']).reshape(-1, 3).astype(float)
    if s['mirror']:
        P = P * np.array([1, -1, 1.0])
    verts[s['name']] = P
GROUPS = {'haustellum': ['c_haustellum'], 'rostrum': ['c_rostrum'],
          'antenna': ['l_pedicel', 'l_funiculus', 'l_arista', 'r_pedicel', 'r_funiculus', 'r_arista'],
          'head_eyes': ['c_head', 'l_eye', 'r_eye'], 'thorax': ['c_thorax']}
for leg in ('lf', 'rf', 'lm', 'rm', 'lh', 'rh'):
    GROUPS[f'{leg}_tarsus'] = [f'{leg}_tarsus{i}' for i in range(1, 6)]
    GROUPS[f'{leg}_tibia_femur'] = [f'{leg}_tibia', f'{leg}_trochanterfemur']


def fk(root, q, dofs, order):
    W = {}
    for s in segs:
        nm = s['name']
        if s['parent'] is None:
            W[nm] = (np.array(root[:3]), np.array(root[3:7]))
            continue
        pp, pq = W[s['parent']]
        lq = np.array(s['quat_wxyz'], float)
        for ax in order:
            if nm in dofs and ax in dofs[nm]:
                v = axes[ax].copy()
                if nm.startswith('r') and ax in flipped:
                    v = -v
                lq = qmul(lq, axang(v, q[dofs[nm][ax]]))
        W[nm] = (pp + np.dot(qmat(pq), np.array(s['pos'], float)), qmul(pq, lq))
    return W


result = {f'{z:.2f}': [] for z in ZC}
for rp in recs:
    R = json.load(open(rp))
    jn = R['fly']['joint_names']
    order = R['fly']['axis_order']
    dofs = {}
    for i, n in enumerate(jn):
        p, c, ax = n.split('-')
        dofs.setdefault(c, {})[ax] = i
    fr = R['frames']
    T = np.array([f['t'] for f in fr])
    root = np.array([f['root'][:3] for f in fr])
    walk = np.array([f.get('walk', [1])[0] for f in fr])
    # head centre proxy per frame (head mesh vertex mean) and steady-walking frames
    ev = R['events']
    jumps = [e['t'] for e in ev if e['type'] == 'jump_start']
    coin_touch = [e['t'] for e in ev if e['type'] == 'coin_touch']
    bad_t = jumps + (coin_touch if 'walk' in fr[0] else [])
    # per frame: all group vertices (level frame)
    cache = {}

    def parts(i):
        if i in cache:
            return cache[i]
        W = fk(fr[i]['root'], fr[i]['q'], dofs, order)
        d = {}
        for g, names in GROUPS.items():
            d[g] = np.concatenate([np.dot(qmat(W[nm][1]), verts[nm].T).T + W[nm][0] for nm in names])
        hp, hq = W['c_head']
        d['_head'] = np.dot(qmat(hq), verts['c_head'].mean(0)) + hp
        cache[i] = d
        return d
    # head x per frame (cheap: from FK of the head only)
    headx = np.zeros(len(fr))
    heady = np.zeros(len(fr))
    for i in range(len(fr)):
        q = np.array(fr[i]['root'][3:7])
        hpos = np.array(fr[i]['root'][:3]) + np.dot(qmat(q), np.array([0.0287, 0, 0.000698]) + verts['c_head'].mean(0))
        headx[i], heady[i] = hpos[0], hpos[1]
    t_end = T[-1]
    for xc in np.arange(30.0, 125.0, 1.5):
        ip = np.flatnonzero(headx >= xc - 8.0)
        if len(ip) == 0:
            continue
        ip = ip[0]
        ia = np.flatnonzero(headx >= xc + 3.0)
        if len(ia) == 0:
            continue
        ia = ia[0]
        tw = (T[ip], T[ia])
        if any(tw[0] - 1.0 <= b <= tw[1] + 0.2 for b in bad_t) or not np.all(walk[ip:ia + 1] == 1):
            continue
        # level run 1's placement rule: walking direction from the last 250 ms of thorax motion
        i0 = np.flatnonzero(T >= T[ip] - 0.25)[0]
        d = root[ip, :2] - root[i0, :2]
        if np.linalg.norm(d) < 1e-6:
            continue
        u = d / np.linalg.norm(d)
        yc = heady[ip] + (xc - headx[ip]) * u[1] / u[0] if u[0] > 0.3 else heady[ip]
        i_start = np.flatnonzero(headx >= xc - 3.0)[0]
        for z in ZC:
            C = np.array([xc, yc, z])
            first = {}
            touching = {}
            for i in range(i_start, ia + 1):
                P = parts(i)
                for g in GROUPS:
                    dmin = float(np.min(np.linalg.norm(P[g] - C, axis=1))) - RADIUS
                    if dmin < 0:
                        first.setdefault(g, T[i])
                        touching[g] = touching.get(g, 0) + 1
            result[f'{z:.2f}'].append(dict(rec=rp.split('/')[-1], xc=round(float(xc), 2), y_off=round(float(yc - heady[i_start]), 3),
                                           first={g: round(float(t - T[i_start]), 4) for g, t in first.items()},
                                           frames_touching=touching))
    print(rp.split('/')[-1], 'done', len(result['1.05']))
summ = {}
for z, L in result.items():
    n = len(L)
    hau = [r for r in L if 'haustellum' in r['first']]
    tars = [r for r in L if any(k.endswith('_tarsus') for k in r['first'])]
    firstpart = {}
    first_taste = {'haustellum': 0, 'tarsus': 0, 'none': 0}
    lag_any_to_h = []
    lag_h_to_tar = []
    for r in L:
        if r['first']:
            g0 = min(r['first'], key=r['first'].get)
            firstpart[g0] = firstpart.get(g0, 0) + 1
        th = r['first'].get('haustellum')
        tt = [v for k, v in r['first'].items() if k.endswith('_tarsus')]
        tt = min(tt) if tt else None
        if th is None and tt is None:
            first_taste['none'] += 1
        elif tt is None or (th is not None and th <= tt):
            first_taste['haustellum'] += 1
        else:
            first_taste['tarsus'] += 1
        if th is not None and r['first']:
            lag_any_to_h.append(th - min(r['first'].values()))
        if th is not None and tt is not None:
            lag_h_to_tar.append(tt - th)
    tars_which = {}
    for r in tars:
        for k in r['first']:
            if k.endswith('_tarsus'):
                tars_which[k] = tars_which.get(k, 0) + 1
    hfr = [r['frames_touching'].get('haustellum', 0) for r in L]
    summ[z] = dict(n=n, haustellum_touch=len(hau), tarsus_touch=len(tars), tarsus_which=tars_which, first_part=firstpart,
                   first_tasting=first_taste,
                   lag_first_any_to_haustellum_ms=[round(1000 * float(np.percentile(lag_any_to_h, p)), 1) for p in (0, 50, 100)] if lag_any_to_h else None,
                   lag_haustellum_to_tarsus_ms=[round(1000 * float(np.percentile(lag_h_to_tar, p)), 1) for p in (0, 50, 100)] if lag_h_to_tar else None,
                   haustellum_frames_touching_median=float(np.median(hfr)) if hfr else None,
                   y_off_abs_median=float(np.median([abs(r['y_off']) for r in L])) if L else None)
json.dump(dict(radius=RADIUS, per_coin=result, summary=summ), open(out_p, 'w'), indent=1)
for z, s in summ.items():
    print(z, json.dumps(s))
