"""Build the brain renderer's asset packs on a Colab CPU runtime, from public MaleCNS v1.0 data (CC BY 4.0).

    python3 prep_job.py <in dir> <out dir> [<cache dir>]

<in dir> holds what the laptop uploads (all small): selection.json (select_neurons.py), neurons_positions.npz,
groups.json, spikes_*.npz, readouts_*.json, events_*.json, paths_best_*.json, synapses_danger_to_GF.json,
lplc2_gf_links.json, subgraph_escape_drawable.json, meshes_manifest.json.

Downloads (public, no sign-in, storage.googleapis.com/flyem-male-cns): the SWC skeleton of every selected neuron,
the full-resolution single-res mesh (.ngmesh) of every key neuron, and the neuropil shells. Downloaded files are
only parsed as numbers (never executed).

Writes BRP1 packs (brp.py) into <out dir>:
  fibres.brp        the selected neurons' skeletons, pruned (twigs < 5 um) and simplified (Douglas-Peucker 0.8 um,
                    segments <= 40 um), rooted at the soma: positions (uint16, 0.02 um), parent, path distance
  somata.brp        all 166,700 neurons: position, region, input role, read-out family
  shells.brp        brain / optic lobes / nerve cord / neck neuropil shells, quadric-simplified + Taubin-smoothed
  meshes_key.brp    every key neuron's surface (quadric-simplified for whole-map shots) + its full skeleton, and per
                    vertex the nearest skeleton node (the renderer measures spike travel along the skeleton)
  mesh_full_<label>.brp   full-resolution surfaces for close-ups (GF_R, LPLC2 20103)
  spikes_<run>.brp  every neuron's spike times (CSR, ms) per run
  data.json         groups, best paths, synapse sites, the escape subgraph, read-outs and events
  PREP.json         counts, timings, md5 of every pack
"""
import concurrent.futures as cf
import hashlib
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brp  # noqa: E402

IN, OUT = sys.argv[1], sys.argv[2]
CACHE = sys.argv[3] if len(sys.argv) > 3 else '/content/cache'
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(CACHE, 'swc'), exist_ok=True)
os.makedirs(os.path.join(CACHE, 'mesh'), exist_ok=True)
AT = chr(64)
T0 = time.time()
BUCKET = 'https://storage.googleapis.com/flyem-male-cns'
SWC_URL = BUCKET + '/v1.0/segmentation/skeletons-malecns/skeletons-swc/%d.swc'
MESH_URL = BUCKET + '/v1.0/segmentation/meshes-malecns/single-res-meshes/%d.ngmesh'
SHELLS = {
    'CB': BUCKET + '/rois/fullbrain-major-shells/mesh/CB.ngmesh',
    'OL_L': BUCKET + '/rois/fullbrain-major-shells/mesh/OL(L).ngmesh',
    'OL_R': BUCKET + '/rois/fullbrain-major-shells/mesh/OL(R).ngmesh',
    'VNC': BUCKET + '/rois/vnc-neuropil-shell-v2/mesh/vnc-neuropil-shell.ngmesh',
    'CV': BUCKET + '/rois/malecns-major-compartments-v2/mesh/CV.ngmesh',
}
SHELL_FACES = {'CB': 260000, 'OL_L': 120000, 'OL_R': 120000, 'VNC': 240000, 'CV': 24000}
WIRE_FACES = {'CB': 5000, 'OL_L': 2600, 'OL_R': 2600, 'VNC': 5000, 'CV': 600}
POS_STEP = 0.02     # um per uint16 step
DIST_STEP = 0.1     # um per uint16 step of path distance
RAD_STEP = 0.05     # um per uint8 step of radius
LOG = open(os.path.join(OUT, 'prep_log.txt'), 'a', encoding='utf-8')


def log(*a):
    s = time.strftime('%H:%M:%S ') + '[%5.0f s] ' % (time.time() - T0) + ' '.join(str(x) for x in a)
    s = s.replace(AT, '[at]')
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    HAVE_NUMBA = False

    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f


# ----------------------------------------------------------------------------------------------- downloads
def fetch(url, dest, tries=5):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest, 'cached'
    q = urllib.parse.quote(url, safe=':/')
    last = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(q, timeout=120) as r:
                b = r.read()
            tmp = dest + '.part'
            with open(tmp, 'wb') as f:
                f.write(b)
            os.replace(tmp, dest)
            return dest, 'ok'
        except urllib.error.HTTPError as e:  # noqa: PERF203
            last = 'HTTP %d' % e.code
            if e.code == 404:
                return None, last
        except Exception as e:  # noqa: BLE001
            last = type(e).__name__
        time.sleep(1.5 * (k + 1))
    return None, last


def fetch_many(jobs, workers=48, what=''):
    res = {}
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch, u, d): key for key, u, d in jobs}
        for i, f in enumerate(cf.as_completed(futs)):
            res[futs[f]] = f.result()
            if (i + 1) % 2000 == 0:
                log('  %s: %d/%d fetched' % (what, i + 1, len(jobs)))
    bad = {k: v[1] for k, v in res.items() if v[0] is None}
    log('%s: %d files, %d failed (%s), %.0f s' % (what, len(jobs), len(bad), list(bad.items())[:5], time.time() - t0))
    return res


# ----------------------------------------------------------------------------------------------- skeletons
def parse_swc(path):
    txt = open(path, 'r', encoding='utf-8', errors='replace').read()
    rows = [ln for ln in txt.split('\n') if ln and ln[0] != '#']
    a = np.array(' '.join(rows).split(), dtype=np.float64).reshape(-1, 7)
    ids = a[:, 0].astype(np.int64)
    pid = a[:, 6].astype(np.int64)
    order = np.argsort(ids)
    ids, pid, a = ids[order], pid[order], a[order]
    pos = np.searchsorted(ids, pid)
    pos = np.where((pid < 0) | (pos >= len(ids)), -1, pos)
    ok = pos >= 0
    ok[ok] = ids[pos[ok]] == pid[ok]
    par = np.where(ok, pos, -1).astype(np.int64)
    xyz = a[:, 2:5] * 0.008
    r = a[:, 5] * 0.008
    return xyz, r, par


@njit(cache=True)
def tree_bfs(par, xyz, rt):
    n = par.shape[0]
    deg = np.zeros(n, np.int64)
    for i in range(n):
        p = par[i]
        if p >= 0:
            deg[i] += 1
            deg[p] += 1
    start = np.zeros(n + 1, np.int64)
    for i in range(n):
        start[i + 1] = start[i] + deg[i]
    fill = start[:n].copy()
    adj = np.empty(start[n], np.int64)
    for i in range(n):
        p = par[i]
        if p >= 0:
            adj[fill[i]] = p
            fill[i] += 1
            adj[fill[p]] = i
            fill[p] += 1
    visited = np.zeros(n, np.bool_)
    order = np.empty(n, np.int64)
    newpar = np.full(n, -1, np.int64)
    dist = np.zeros(n)
    head = 0
    tail = 0
    cand = rt
    while True:
        d0 = 0.0
        if cand < 0:
            found = -1
            for i in range(n):
                if (not visited[i]) and par[i] == -1:
                    found = i
                    break
            if found < 0:
                for i in range(n):
                    if not visited[i]:
                        found = i
                        break
            if found < 0:
                break
            cand = found
            dx = xyz[cand, 0] - xyz[rt, 0]
            dy = xyz[cand, 1] - xyz[rt, 1]
            dz = xyz[cand, 2] - xyz[rt, 2]
            d0 = math.sqrt(dx * dx + dy * dy + dz * dz)
        visited[cand] = True
        order[tail] = cand
        tail += 1
        dist[cand] = d0
        newpar[cand] = -1
        while head < tail:
            u = order[head]
            head += 1
            for k in range(start[u], start[u + 1]):
                v = adj[k]
                if not visited[v]:
                    visited[v] = True
                    newpar[v] = u
                    dx = xyz[v, 0] - xyz[u, 0]
                    dy = xyz[v, 1] - xyz[u, 1]
                    dz = xyz[v, 2] - xyz[u, 2]
                    dist[v] = dist[u] + math.sqrt(dx * dx + dy * dy + dz * dz)
                    order[tail] = v
                    tail += 1
        cand = -1
    return order, newpar, dist


@njit(cache=True)
def prune_simplify(order, newpar, dist, xyz, twig, eps, maxseg):
    n = order.shape[0]
    seg = np.zeros(n)
    for i in range(n):
        p = newpar[i]
        if p >= 0:
            dx = xyz[i, 0] - xyz[p, 0]
            dy = xyz[i, 1] - xyz[p, 1]
            dz = xyz[i, 2] - xyz[p, 2]
            seg[i] = math.sqrt(dx * dx + dy * dy + dz * dz)
    nch = np.zeros(n, np.int64)
    for i in range(n):
        if newpar[i] >= 0:
            nch[newpar[i]] += 1
    h = np.zeros(n)
    for j in range(n - 1, -1, -1):
        u = order[j]
        p = newpar[u]
        if p >= 0:
            v = h[u] + seg[u]
            if v > h[p]:
                h[p] = v
    removed = np.zeros(n, np.bool_)
    for j in range(n):
        u = order[j]
        p = newpar[u]
        if p >= 0:
            if removed[p]:
                removed[u] = True
            elif nch[p] >= 2 and (h[u] + seg[u]) < twig:
                removed[u] = True
    nch2 = np.zeros(n, np.int64)
    for i in range(n):
        p = newpar[i]
        if p >= 0 and not removed[i]:
            nch2[p] += 1
    key = np.zeros(n, np.bool_)
    for i in range(n):
        if removed[i]:
            continue
        if newpar[i] < 0 or nch2[i] != 1:
            key[i] = True
    # children CSR among kept nodes
    cstart = np.zeros(n + 1, np.int64)
    for i in range(n):
        cstart[i + 1] = cstart[i] + nch2[i]
    cfill = cstart[:n].copy()
    kids = np.empty(cstart[n], np.int64)
    for j in range(n):
        u = order[j]
        p = newpar[u]
        if p >= 0 and not removed[u]:
            kids[cfill[p]] = u
            cfill[p] += 1
    keep = key.copy()
    buf = np.empty(n + 2, np.int64)
    stk = np.empty((2 * n + 4, 2), np.int64)
    for j in range(n):
        k = order[j]
        if removed[k] or not key[k]:
            continue
        for q in range(cstart[k], cstart[k + 1]):
            m = 0
            buf[m] = k
            m += 1
            u = kids[q]
            while True:
                buf[m] = u
                m += 1
                if key[u]:
                    break
                u = kids[cstart[u]]
            # Douglas-Peucker on buf[0..m-1], plus a max path length per kept segment
            sp = 0
            stk[sp, 0] = 0
            stk[sp, 1] = m - 1
            sp += 1
            while sp > 0:
                sp -= 1
                a = stk[sp, 0]
                b = stk[sp, 1]
                if b - a < 2:
                    continue
                A = buf[a]
                B = buf[b]
                ax, ay, az = xyz[A, 0], xyz[A, 1], xyz[A, 2]
                bx, by, bz = xyz[B, 0] - ax, xyz[B, 1] - ay, xyz[B, 2] - az
                bl2 = bx * bx + by * by + bz * bz
                dmax = -1.0
                imax = -1
                for c in range(a + 1, b):
                    C = buf[c]
                    cx, cy, cz = xyz[C, 0] - ax, xyz[C, 1] - ay, xyz[C, 2] - az
                    if bl2 > 1e-12:
                        t = (cx * bx + cy * by + cz * bz) / bl2
                        if t < 0.0:
                            t = 0.0
                        elif t > 1.0:
                            t = 1.0
                    else:
                        t = 0.0
                    ex, ey, ez = cx - t * bx, cy - t * by, cz - t * bz
                    d = ex * ex + ey * ey + ez * ez
                    if d > dmax:
                        dmax = d
                        imax = c
                split = -1
                if dmax > eps * eps:
                    split = imax
                elif dist[B] - dist[A] > maxseg:
                    half = 0.5 * (dist[A] + dist[B])
                    best = 1e30
                    for c in range(a + 1, b):
                        dd = abs(dist[buf[c]] - half)
                        if dd < best:
                            best = dd
                            split = c
                if split > 0:
                    keep[buf[split]] = True
                    stk[sp, 0] = a
                    stk[sp, 1] = split
                    sp += 1
                    stk[sp, 0] = split
                    stk[sp, 1] = b
                    sp += 1
    # nearest kept ancestor
    anc = np.full(n, -1, np.int64)
    for j in range(n):
        u = order[j]
        p = newpar[u]
        if p >= 0:
            anc[u] = p if keep[p] else anc[p]
    return keep, removed, anc


def skeleton_tree(xyz, par, soma=None):
    roots = np.nonzero(par < 0)[0]
    rt = int(roots[0]) if len(roots) else 0
    if soma is not None:
        d = ((xyz - soma) ** 2).sum(1)
        rt = int(np.argmin(d))
    order, newpar, dist = tree_bfs(par, xyz, rt)
    return rt, order, newpar, dist


# ----------------------------------------------------------------------------------------------- meshes
def parse_ngmesh(path, expect_bbox=None):
    raw = open(path, 'rb').read()
    nv = int(np.frombuffer(raw[:4], '<u4')[0])
    v = np.frombuffer(raw, '<f4', count=nv * 3, offset=4).reshape(nv, 3).astype(np.float64)
    f = np.frombuffer(raw, '<u4', offset=4 + nv * 12).reshape(-1, 3).astype(np.int64)
    best = None
    for s in (0.001, 0.008, 1.0):
        lo, hi = v.min(0) * s, v.max(0) * s
        if expect_bbox is not None:
            err = np.abs(lo - expect_bbox[0]).sum() + np.abs(hi - expect_bbox[1]).sum()
        else:
            err = abs(hi.max() - 900.0)
        if best is None or err < best[0]:
            best = (err, s)
    return v * best[1], f, best[1]


def simplify(v, f, target):
    if len(f) <= target:
        return v, f, 'none'
    try:
        import fast_simplification
        v2, f2 = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1.0 - target / len(f))
        return np.asarray(v2, np.float64), np.asarray(f2, np.int64), 'fast_simplification'
    except Exception as e:  # noqa: BLE001
        log('  fast_simplification failed (%s), trying pyfqmr' % type(e).__name__)
    try:
        import pyfqmr
        s = pyfqmr.Simplify()
        s.setMesh(v.astype(np.float64), f.astype(np.int32))
        s.simplify_mesh(target_count=int(target), aggressiveness=7, preserve_border=True, verbose=0)
        v2, f2, _ = s.getMesh()
        return np.asarray(v2, np.float64), np.asarray(f2, np.int64), 'pyfqmr'
    except Exception as e:  # noqa: BLE001
        log('  pyfqmr failed (%s); keeping full resolution' % type(e).__name__)
    return v, f, 'none'


def clean_mesh(v, f):
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    used = np.unique(f)
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return v[used], remap[f]


def vertex_normals(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(ln, 1e-12)
    return n


def taubin(v, f, iters=12, lam=0.5, mu=-0.53):
    import scipy.sparse as sp
    n = len(v)
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    W = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    W.data[:] = 1.0
    deg = np.asarray(W.sum(1)).ravel()
    deg[deg == 0] = 1
    Dinv = sp.diags(1.0 / deg)
    L = Dinv @ W
    x = v.copy()
    for _ in range(iters):
        x = x + lam * (L @ x - x)
        x = x + mu * (L @ x - x)
    return x


def q_normals(n):
    return np.clip(np.round(n * 127.0), -127, 127).astype(np.int8)


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# =============================================================================================== main
def main():
    log('prep start; numba', HAVE_NUMBA)
    sel = json.load(open(os.path.join(IN, 'selection.json'), encoding='utf-8'))
    P = np.load(os.path.join(IN, 'neurons_positions.npz'))
    body = P['bodyId'].astype(np.int64)
    xyz_all = P['xyz_um'].astype(np.float64)
    pos_kind = P['pos_kind']
    region = P['region']
    G = json.load(open(os.path.join(IN, 'groups.json'), encoding='utf-8'))['groups']
    man = json.load(open(os.path.join(IN, 'meshes_manifest.json'), encoding='utf-8'))
    N = len(body)
    row_of = {int(b): i for i, b in enumerate(body)}

    # ---------------- key neurons (surface meshes): the manifest's 117 + every best-path neuron
    key = []
    seen = set()
    for n in man['neurons']:
        if n.get('glb'):
            key.append({'label': n['label'], 'bodyId': int(n['bodyId']), 'group': n['group'], 'type': n['type'],
                        'bbox': [n['bbox_min_um'], n['bbox_max_um']]})
            seen.add(int(n['bodyId']))
    for f in sorted(x for x in os.listdir(IN) if x.startswith('paths_best_')):
        for p in json.load(open(os.path.join(IN, f), encoding='utf-8'))['paths']:
            for st in p['steps']:
                b = int(st['bodyId'])
                if b not in seen:
                    seen.add(b)
                    key.append({'label': '%s_%s_%d' % (st['type'], st['side'], b), 'bodyId': b, 'group': 'path',
                                'type': st['type'], 'bbox': None})
    TARGET = {'escape_GF': 140000, 'walk_DNg100': 140000, 'stop_cells': 70000, 'tongue_MN9': 70000, 'leg_MNs': 45000,
              'danger_LC4': 22000, 'danger_LPLC2': 22000, 'motion_T4T5': 9000, 'mouth_sugar': 5000, 'leg_sugar': 5000,
              'path': 40000}
    FULL = {10001: 'GF_R', 20103: 'LPLC2_R_20103'}
    log('key neurons:', len(key), 'fibre neurons:', len(sel['neurons']))

    # ---------------- downloads
    swc_ids = sorted(set(int(b) for _, b, _ in sel['neurons']) | set(k['bodyId'] for k in key))
    swc = fetch_many([(b, SWC_URL % b, os.path.join(CACHE, 'swc', '%d.swc' % b)) for b in swc_ids], 64, 'swc')
    meshes = fetch_many([(k['bodyId'], MESH_URL % k['bodyId'], os.path.join(CACHE, 'mesh', '%d.ngmesh' % k['bodyId']))
                         for k in key], 16, 'neuron meshes')
    shells = fetch_many([(k, u, os.path.join(CACHE, 'mesh', 'shell_%s.ngmesh' % k)) for k, u in SHELLS.items()], 5, 'shells')

    # ---------------- fibres
    t0 = time.time()
    rows_out, body_out, noff, why_out = [], [], [0], []
    P_pos, P_par, P_dist, P_rad = [], [], [], []
    tot_raw = 0
    tot_keep = 0
    WHY = ['fired', 'groups', 'paths', 'escape', 't4t5', 'texture']
    missing = []
    gbase = 0
    for i, (row, b, why) in enumerate(sel['neurons']):
        fp = swc.get(b, (None,))[0]
        if fp is None:
            missing.append(b)
            continue
        try:
            xyz, r, par = parse_swc(fp)
        except Exception as e:  # noqa: BLE001
            missing.append(b)
            log('  parse failed', b, type(e).__name__)
            continue
        soma = xyz_all[row] if pos_kind[row] == 1 else None
        rt, order, newpar, dist = skeleton_tree(xyz, par, soma)
        keep, removed, anc = prune_simplify(order, newpar, dist, xyz, 5.0, 0.8, 40.0)
        idx = order[keep[order]]
        loc = np.full(len(xyz), -1, np.int64)
        loc[idx] = np.arange(len(idx))
        pp = anc[idx]
        pl = np.where(pp >= 0, loc[np.maximum(pp, 0)], -1)
        P_pos.append(xyz[idx])
        P_par.append(np.where(pl >= 0, pl + gbase, -1))
        P_dist.append(dist[idx])
        P_rad.append(r[idx])
        gbase += len(idx)
        noff.append(gbase)
        rows_out.append(row)
        body_out.append(b)
        why_out.append(sum(1 << k for k, w in enumerate(WHY) if w in why.split(',')))
        tot_raw += len(xyz)
        tot_keep += len(idx)
        if (i + 1) % 2000 == 0:
            log('  fibres: %d/%d neurons, %d -> %d nodes' % (i + 1, len(sel['neurons']), tot_raw, tot_keep))
    pos = np.concatenate(P_pos)
    q = np.clip(np.round(pos / POS_STEP), 0, 65535).astype(np.uint16)
    brp.write(os.path.join(OUT, 'fibres.brp'), {
        'rows': np.array(rows_out, np.uint32), 'body': np.array(body_out, np.uint32), 'why': np.array(why_out, np.uint8),
        'noff': np.array(noff, np.uint32), 'pos': q, 'par': np.concatenate(P_par).astype(np.int32),
        'dist': np.clip(np.round(np.concatenate(P_dist) / DIST_STEP), 0, 65535).astype(np.uint16),
        'rad': np.clip(np.round(np.concatenate(P_rad) / RAD_STEP), 0, 255).astype(np.uint8)},
        {'pos_step_um': POS_STEP, 'dist_step_um': DIST_STEP, 'rad_step_um': RAD_STEP, 'why_bits': WHY,
         'nodes_raw': tot_raw, 'nodes_kept': tot_keep, 'neurons': len(rows_out), 'missing': missing[:200],
         'prune_twig_um': 5.0, 'dp_eps_um': 0.8, 'max_seg_um': 40.0,
         'credit': 'MaleCNS v1.0, Berg et al., Cell 2026 (CC BY 4.0)'})
    log('fibres: %d neurons, %d -> %d nodes, %d missing, %.0f s' % (len(rows_out), tot_raw, tot_keep, len(missing), time.time() - t0))

    # ---------------- somata
    fam = np.zeros(N, np.uint8)        # 0 map, 1 go, 2 stop, 3 jump, 4 tongue, 5 danger, 6 motion, 7 mouth sugar, 8 leg sugar, 9 leg MN, 10 other named
    FAMC = {'go': 1, 'stop': 2, 'jump': 3, 'tongue': 4, 'danger': 5, 'signal': 6, 'leg': 9, 'other': 10}
    for k, g in G.items():
        c = FAMC.get(g['family'], 10)
        if k.startswith('mouth_sugar'):
            c = 7
        elif k.startswith('leg_sugar'):
            c = 8
        elif k.startswith('BRK') or k.startswith('MDN') or k.startswith('P9'):
            c = 10
        elif k.startswith('rhythm'):
            c = 9
        for r in g['idx']:
            if fam[r] == 0 or c in (1, 2, 3, 4):
                fam[r] = c
    REG = ['optic_lobe_R', 'optic_lobe_L', 'central_brain', 'nerve_cord', 'ascending', 'descending', 'enteric']
    reg = np.array([REG.index(x) if x in REG else 255 for x in region], np.uint8)
    s0 = np.load(os.path.join(IN, 'spikes_a_real_88001.npz'))
    brp.write(os.path.join(OUT, 'somata.brp'), {
        'pos': np.clip(np.round(xyz_all / POS_STEP), 0, 65535).astype(np.uint16), 'kind': pos_kind.astype(np.uint8),
        'region': reg, 'role': s0['input_role'].astype(np.uint8), 'family': fam, 'body': body.astype(np.uint32)},
        {'pos_step_um': POS_STEP, 'regions': REG, 'families': ['map', 'go', 'stop', 'jump', 'tongue', 'danger', 'motion',
                                                               'mouth_sugar', 'leg_sugar', 'leg_mn', 'other'],
         'roles': ['none', 'T4/T5 (our eye model)', 'LC4/LPLC2 (our input list)', 'mouthpart sugar (our coin input)'],
         'kinds': ['', 'official soma', 'to-soma', 'skeleton root']})
    log('somata written')

    # ---------------- shells
    arrs = {}
    meta = {'parts': []}
    warrs = {}
    wmeta = {'parts': []}
    for name in SHELLS:
        fp = shells.get(name, (None,))[0]
        if fp is None:
            log('shell missing', name)
            continue
        v, f, sc = parse_ngmesh(fp)
        nf0 = len(f)
        v, f = clean_mesh(v, f)
        v2, f2, how = simplify(v, f, SHELL_FACES[name])
        v2, f2 = clean_mesh(v2, f2)
        v3 = taubin(v2, f2, iters=10)
        nrm = vertex_normals(v3, f2)
        arrs[name + '_pos'] = v3.astype(np.float32)
        arrs[name + '_nrm'] = q_normals(nrm)
        arrs[name + '_idx'] = f2.astype(np.uint32)
        meta['parts'].append({'name': name, 'faces_full': int(nf0), 'faces': int(len(f2)), 'verts': int(len(v3)), 'scale': sc,
                              'simplify': how, 'bbox': [v3.min(0).round(1).tolist(), v3.max(0).round(1).tolist()]})
        log('shell', name, nf0, '->', len(f2), how, 'scale', sc)
        # a coarse copy for the wireframe look (BR-A13)
        vw, fw, _ = simplify(v3, f2, WIRE_FACES[name])
        vw, fw = clean_mesh(vw, fw)
        warrs[name + '_pos'] = vw.astype(np.float32)
        warrs[name + '_nrm'] = q_normals(vertex_normals(vw, fw))
        warrs[name + '_idx'] = fw.astype(np.uint32)
        wmeta['parts'].append({'name': name, 'faces': int(len(fw)), 'verts': int(len(vw))})
    brp.write(os.path.join(OUT, 'shells.brp'), arrs, meta)
    brp.write(os.path.join(OUT, 'shells_wire.brp'), warrs, wmeta)

    # ---------------- key neuron meshes
    def build_mesh(k, target):
        fp = meshes.get(k['bodyId'], (None,))[0]
        if fp is None:
            return None
        exp = (np.array(k['bbox'][0]), np.array(k['bbox'][1])) if k.get('bbox') else None
        v, f, sc = parse_ngmesh(fp, exp)
        nf0 = len(f)
        v, f = clean_mesh(v, f)
        if target:
            v, f, how = simplify(v, f, target)
            v, f = clean_mesh(v, f)
        else:
            how = 'full'
        nrm = vertex_normals(v, f)
        # skeleton (full SWC) rooted at the soma, and the nearest skeleton node of every vertex
        sk = swc.get(k['bodyId'], (None,))[0]
        row = row_of.get(k['bodyId'], -1)
        if sk is not None:
            sxyz, sr, spar = parse_swc(sk)
            soma = xyz_all[row] if row >= 0 and pos_kind[row] == 1 else None
            rt, order, newpar, dist = skeleton_tree(sxyz, spar, soma)
        else:
            sxyz = v[:1].copy()
            sr = np.ones(1)
            newpar = np.array([-1])
            dist = np.zeros(1)
        from scipy.spatial import cKDTree
        _, nn = cKDTree(sxyz).query(v, k=1)
        return {'v': v, 'f': f, 'n': nrm, 'nn': nn.astype(np.int64), 'sxyz': sxyz, 'sr': sr, 'spar': newpar, 'sdist': dist,
                'faces_full': nf0, 'how': how, 'scale': sc, 'row': row}

    def pack_meshes(path, items):
        A = {k: [] for k in ['pos', 'nrm', 'vskel', 'idx', 'skel_pos', 'skel_par', 'skel_rad', 'skel_dist']}
        vo, io_, so = [0], [0], [0]
        info = []
        for k, m in items:
            sb = so[-1]
            vb = vo[-1]
            A['pos'].append(m['v'].astype(np.float32))
            A['nrm'].append(q_normals(m['n']))
            A['vskel'].append((m['nn'] + sb).astype(np.uint32))
            A['idx'].append((m['f'] + vb).astype(np.uint32))
            A['skel_pos'].append(m['sxyz'].astype(np.float32))
            A['skel_par'].append(np.where(m['spar'] >= 0, m['spar'] + sb, -1).astype(np.int32))
            A['skel_rad'].append(m['sr'].astype(np.float32))
            A['skel_dist'].append(m['sdist'].astype(np.float32))
            vo.append(vb + len(m['v']))
            io_.append(io_[-1] + len(m['f']) * 3)
            so.append(sb + len(m['sxyz']))
            info.append({'label': k['label'], 'bodyId': k['bodyId'], 'group': k['group'], 'type': k['type'], 'row': m['row'],
                         'faces_full': int(m['faces_full']), 'faces': int(len(m['f'])), 'simplify': m['how']})
        out = {k: np.concatenate(v) for k, v in A.items()}
        out['vert_off'] = np.array(vo, np.uint32)
        out['idx_off'] = np.array(io_, np.uint32)
        out['skel_off'] = np.array(so, np.uint32)
        brp.write(path, out, {'neurons': info, 'units': 'um, MaleCNS v1.0 EM space',
                              'credit': 'MaleCNS v1.0, Berg et al., Cell 2026 (CC BY 4.0)'})
        return sum(i['faces'] for i in info)

    t0 = time.time()
    items = []
    for k in key:
        m = build_mesh(k, TARGET.get(k['group'], 30000))
        if m is None:
            log('  no mesh for', k['label'])
            continue
        items.append((k, m))
    nf = pack_meshes(os.path.join(OUT, 'meshes_key.brp'), items)
    log('meshes_key: %d neurons, %d faces, %.0f s' % (len(items), nf, time.time() - t0))
    for b, lab in FULL.items():
        k = next(x for x in key if x['bodyId'] == b)
        m = build_mesh(k, None)
        if m is not None:
            nf = pack_meshes(os.path.join(OUT, 'mesh_full_%s.brp' % lab), [(k, m)])
            log('full mesh', lab, nf, 'faces')

    # ---------------- spikes
    for f in sorted(x for x in os.listdir(IN) if x.startswith('spikes_') and x.endswith('.npz')):
        s = np.load(os.path.join(IN, f))
        run = f[len('spikes_'):-4]
        assert np.array_equal(s['bodyId'].astype(np.int64), body)
        brp.write(os.path.join(OUT, 'spikes_%s.brp' % run), {
            'ptr': s['ptr'].astype(np.uint32), 't': (s['t_step'].astype(np.float64) * float(s['dt_ms'])).astype(np.float32)},
            {'run': run, 'sim_end_ms': float(s['sim_end_ms']), 'meta': json.loads(str(s['meta']))})
        log('spikes', run, int(s['ptr'][-1]))

    # ---------------- data.json
    D = {'groups': {k: {'idx': g['idx'], 'family': g['family'], 'colour': g['colour'], 'note': g['note']} for k, g in G.items()
                    if not (k.startswith('T4T5_') and k != 'T4T5_column1385_R')},
         'paths': {}, 'synapses': {}, 'readouts': {}, 'events': {}}
    for f in sorted(os.listdir(IN)):
        if f.startswith('paths_best_'):
            D['paths'][f[len('paths_best_'):-5]] = json.load(open(os.path.join(IN, f), encoding='utf-8'))['paths']
        elif f.startswith('readouts_'):
            D['readouts'][f[len('readouts_'):-5]] = json.load(open(os.path.join(IN, f), encoding='utf-8'))
        elif f.startswith('events_'):
            D['events'][f[len('events_'):-5]] = json.load(open(os.path.join(IN, f), encoding='utf-8'))
    syn = json.load(open(os.path.join(IN, 'synapses_danger_to_GF.json'), encoding='utf-8'))
    D['synapses'] = {'fields': syn['fields'], 'br_b': syn['br_b'], 'gf': {k: {kk: vv for kk, vv in v.items()} for k, v in syn['gf'].items()}}
    D['lplc2_gf_links'] = json.load(open(os.path.join(IN, 'lplc2_gf_links.json'), encoding='utf-8'))
    D['subgraph_escape_drawable'] = json.load(open(os.path.join(IN, 'subgraph_escape_drawable.json'), encoding='utf-8'))
    with open(os.path.join(OUT, 'data.json'), 'w', encoding='utf-8') as fh:
        json.dump(D, fh, separators=(',', ':'))

    rep = {'seconds': round(time.time() - T0, 1), 'numba': HAVE_NUMBA, 'files': {}}
    for f in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, f)
        if os.path.isfile(p) and f != 'PREP.json':
            rep['files'][f] = {'bytes': os.path.getsize(p), 'md5': md5(p)}
    json.dump(rep, open(os.path.join(OUT, 'PREP.json'), 'w', encoding='utf-8'), indent=1)
    files = [{'name': f, 'bytes': os.path.getsize(os.path.join(OUT, f)), 'md5': md5(os.path.join(OUT, f))}
             for f in sorted(os.listdir(OUT)) if os.path.isfile(os.path.join(OUT, f)) and f != 'DONE.json']
    json.dump({'results': [{'id': 'prep', 'files': files, 'frames': 0, 'fps_render': 0, 'errors': []}], 'failed': []},
              open(os.path.join(OUT, 'DONE.json'), 'w', encoding='utf-8'), indent=1)
    log('PREP DONE', json.dumps({k: v['bytes'] for k, v in rep['files'].items()}))


if __name__ == '__main__':
    try:
        main()
    except Exception as e:  # noqa: BLE001
        import traceback
        log('PREP FAILED', type(e).__name__, str(e)[:500])
        log(traceback.format_exc()[-3000:])
        raise
