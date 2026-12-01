"""Level run L1: contacts between the fly's MuJoCo geoms and the level's objects, judged by MuJoCo's own geom distance
(mj_geomDistance, CPU MuJoCo; meshes through their convex hulls). Uses test V2's contact_v2.py unchanged (ContactModel,
interp_q, GRAZE_MM) and generalises its first_contact() from one straight path to any object path. Ours.

- enemy: a 12 mm sphere; its path S(t) = S0 + V * clip(t - (k0 + 0.5), 0, walk) / 1000 (t in ms; bin k0 = its trigger),
  checked only while it is in the scene. PRIMARY contact = head group (c_head, eyes, rostrum, haustellum) or c_thorax
  (V2's definition); also any fly geom.
- coin: a small static sphere, checked from its placement on, against ANY fly geom.
- escape counterfactual: for an enemy the fly escaped, the first primary contact if the fly had kept walking from the
  first GF spike, approximated by translating its pose at that spike along its walking velocity (no leg motion).
Coarse pass on the recorded qpos (every 1 ms); the first crossing is refined at 0.1 ms with interpolated qpos, and every
1 ms interval whose two ends are both closer than GRAZE_MM is refined too (as contact_v2.first_contact).
"""
import numpy as np

import contact_v2 as CV

SHARED = {}          # the parent sets SHARED['qrec'] [n, T+1, nq] before forking the worker pool


def enemy_path(S0, V, k0, walk_ms):
    S0, V = np.asarray(S0, np.float64), np.asarray(V, np.float64)

    def f(t):
        return S0 + V * (min(max(t - (k0 + 0.5), 0.0), walk_ms) / 1000.0)
    return f


def static_path(S):
    S = np.asarray(S, np.float64)
    return lambda t: S


def first_contact_path(cm, qrec, path, k_start, k_end, which, qfun=None):
    """First time (ms) in [k_start, k_end] with signed distance < 0 between cm's sphere (centre path(t)) and the geoms
    `which`; None if none. Also the minimum distance found and the index (into which) of the first contact geom.
    qfun(t) -> qpos overrides the recorded pose (used by the counterfactual)."""
    qadr = cm.qadr
    k_start = int(max(0, np.ceil(k_start)))
    k_end = int(min(len(qrec) - 1, np.floor(k_end)))
    if k_end < k_start:
        return None, None, -1
    getq = (lambda t: CV.interp_q(qrec, t, qadr)) if qfun is None else qfun
    ks = np.arange(k_start, k_end + 1)
    dk = np.full(len(ks), np.inf)
    gk = np.full(len(ks), -1)
    for i, k in enumerate(ks):
        q = getq(float(k))
        S = path(float(k))
        if np.linalg.norm(S - q[qadr:qadr + 3]) - cm.R >= 6.0:     # the fly reaches < ~3.5 mm from its root
            continue
        dd = cm.dists(q, S, which)
        dk[i] = dd.min()
        gk[i] = int(np.argmin(dd))
    fin = np.isfinite(dk)
    dmin = float(dk[fin].min()) if fin.any() else None
    for i in range(len(ks) - 1):
        a, b = dk[i], dk[i + 1]
        if not (np.isfinite(a) or np.isfinite(b)):
            continue
        if a < 0:
            return float(ks[i]), dmin, int(gk[i])
        if b < 0 or min(a, b) < CV.GRAZE_MM:
            for j in range(1, 11):
                t = ks[i] + j / 10.0
                dd = cm.dists(getq(t), path(t), which)
                if dd.min() < 0:
                    dm = float(dd.min())
                    return float(t), (min(dmin, dm) if dmin is not None else dm), int(np.argmin(dd))
    if len(ks) and dk[-1] < 0:
        return float(ks[-1]), dmin, int(gk[-1])
    return None, dmin, -1


def translated_q(qrec, t0, vel_xy, qadr):
    """qpos at t0 translated along vel_xy (mm/s) for t >= t0: the walking-only counterfactual (legs frozen)."""
    q0 = CV.interp_q(qrec, t0, qadr)
    v = np.asarray(vel_xy, np.float64)

    def f(t):
        q = q0.copy()
        dt = max(t - t0, 0.0) / 1000.0
        q[qadr] += v[0] * dt
        q[qadr + 1] += v[1] * dt
        return q
    return f


def name_of(cm, which, gi):
    import mujoco as mj
    if gi is None or gi < 0:
        return None
    return (mj.mj_id2name(cm.m, mj.mjtObj.mjOBJ_GEOM, which[gi]) or '').split('/')[-1]


def worker(args):
    """args = (R, qadr, items); item = (key, world row in SHARED['qrec'], kind, params). kinds:
    'enemy' params = dict(S0, V, k0, walk_ms, k_end, cf=None or dict(t_gf, vel_xy, horizon_ms));
    'coin' params = dict(S, k_place, k_end). Returns {key: result dict}."""
    import vbody as VB
    R, qadr, items = args
    cm = CV.ContactModel(VB.make_world, R, qadr)
    out = {}
    for key, qi, kind, p in items:
        qrec = SHARED['qrec'][qi]
        if kind == 'enemy':
            path = enemy_path(p['S0'], p['V'], p['k0'], p['walk_ms'])
            k1 = min(p['k0'] + p['walk_ms'] + 1, p['k_end'])
            tp, dmin, gi = first_contact_path(cm, qrec, path, p['k0'], k1, cm.prim)
            ta, dmin_a, ga = first_contact_path(cm, qrec, path, p['k0'], k1, cm.allg)
            r = dict(primary_ms=tp, primary_geom=(cm.prim_names[gi] if tp is not None and gi >= 0 else None),
                     primary_min_mm=dmin, any_ms=ta, any_geom=(name_of(cm, cm.allg, ga) if ta is not None else None),
                     any_min_mm=dmin_a)
            cf = p.get('cf')
            if cf is not None and tp is None:
                qf = translated_q(qrec, cf['t_gf'], cf['vel_xy'], qadr)
                tc, dmc, gc = first_contact_path(cm, qrec, path, cf['t_gf'], min(cf['t_gf'] + cf['horizon_ms'], k1),
                                                 cm.prim, qfun=qf)
                r.update(counterfactual_ms=tc, counterfactual_min_mm=dmc,
                         counterfactual_geom=(cm.prim_names[gc] if tc is not None and gc >= 0 else None))
            out[key] = r
        elif kind == 'coin':
            path = static_path(p['S'])
            ta, dmin, ga = first_contact_path(cm, qrec, path, p['k_place'], p['k_end'], cm.allg)
            out[key] = dict(touch_ms=ta, geom=(name_of(cm, cm.allg, ga) if ta is not None else None), min_mm=dmin)
        else:
            raise ValueError(kind)
    return out


class OnlineCoinCheck:
    """The online coin touch test inside the closed loop: MuJoCo geom distance between a coin sphere of radius r and
    every fly geom at the current pose (one CPU model per coin radius)."""

    def __init__(self, make_world, radii, qadr):
        self.cms = {float(r): CV.ContactModel(make_world, float(r), qadr) for r in sorted(set(radii))}
        self.calls = 0

    def touch(self, qpos, S, r):
        cm = self.cms[float(r)]
        self.calls += 1
        dd = cm.dists(np.asarray(qpos, np.float64), np.asarray(S, np.float64), cm.allg)
        i = int(np.argmin(dd))
        return bool(dd[i] < 0), float(dd[i]), name_of(cm, cm.allg, i)
