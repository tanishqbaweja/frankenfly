"""Test V2: contact between the obstacle sphere and the fly's REAL meshes, by MuJoCo's own collision geometry
(mj_geomDistance: MuJoCo's narrow phase, which collides mesh geoms through their convex hulls), CPU MuJoCo, on the
recorded runs (qpos every 1 ms) and the planned obstacle path. Runs ON the runtime (CPU part of the job). Ours.

- head group = c_head, l_eye, r_eye, c_rostrum, c_haustellum (all rigid on the thorax); thorax = c_thorax.
- PRIMARY contact = the first time the signed distance between the obstacle sphere and any head-group or thorax geom is
  < 0. Coarse pass at every recorded 1 ms sample; the first crossing is refined at 0.1 ms with linearly interpolated
  qpos (free-joint quaternion renormalised) and the exact ball position; every 1 ms interval whose end samples are both
  closer than GRAZE_MM is also refined, so a contact shorter than 1 ms between two samples is not missed.
- ANY-PART contact (reported only) = the same for every geom of the fly (legs, wings, antennae, abdomen included).
- The obstacle is visual only in the physics (it never pushes the fly); contact is judged here, after the run.
"""
import math

import numpy as np

import mujoco as mj

HEAD_GROUP = ('c_head', 'l_eye', 'r_eye', 'c_rostrum', 'c_haustellum')
THORAX = ('c_thorax',)
GRAZE_MM = 1.2
DISTMAX = 3.0
SHARED = {}          # the parent sets SHARED['qrec'] before forking the worker pool (shared, not pickled)


def _fid(m, objtype, suffix):
    n = {mj.mjtObj.mjOBJ_BODY: m.nbody, mj.mjtObj.mjOBJ_GEOM: m.ngeom}[objtype]
    for i in range(n):
        nm = mj.mj_id2name(m, objtype, i) or ''
        if nm == suffix or nm.endswith('/' + suffix):
            return i
    return -1


class ContactModel:
    """CPU model = vbody.make_world() + a mocap obstacle sphere of radius R (contype 0: it only exists for distances)."""

    def __init__(self, make_world, R, qadr):
        fly, world = make_world()
        s = world.mjcf_root
        ob = s.worldbody.add_body(name='obstacle', mocap=True, pos=[0.0, 0.0, -100.0])
        ob.add_geom(name='obstacle_geom', type=mj.mjtGeom.mjGEOM_SPHERE, size=[float(R), 0, 0], contype=0,
                    conaffinity=0, group=1)
        m, d = world.compile()
        self.m, self.d, self.R, self.qadr = m, d, float(R), int(qadr)
        self.og = _fid(m, mj.mjtObj.mjOBJ_GEOM, 'obstacle_geom')
        self.mocap = int(m.body_mocapid[_fid(m, mj.mjtObj.mjOBJ_BODY, 'obstacle')])
        self.prim = [_fid(m, mj.mjtObj.mjOBJ_GEOM, g) for g in HEAD_GROUP + THORAX]
        assert min(self.prim) >= 0, f'missing head/thorax geoms: {self.prim}'
        self.prim_names = list(HEAD_GROUP + THORAX)
        fly_g = []
        for g in range(m.ngeom):
            nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or ''
            if nm.startswith(fly.name + '/'):
                fly_g.append(g)
        self.allg = fly_g
        self.rb = np.asarray(m.geom_rbound, np.float64)
        self.ft = np.zeros(6)
        self.mesh_types = {self.prim_names[i]: int(m.geom_type[g]) for i, g in enumerate(self.prim)}

    def _pose(self, q, S):
        d = self.d
        d.qpos[:] = q
        d.mocap_pos[self.mocap] = S
        mj.mj_kinematics(self.m, d)

    def dists(self, q, S, which):
        """Signed distances (mm) from the obstacle to the geoms `which` (list of ids) at pose q, ball centre S; geoms
        whose bounding sphere is farther than DISTMAX get DISTMAX."""
        self._pose(q, S)
        d = self.d
        out = np.full(len(which), DISTMAX)
        for i, g in enumerate(which):
            if np.linalg.norm(d.geom_xpos[g] - S) - self.rb[g] - self.R > DISTMAX:
                continue
            out[i] = mj.mj_geomDistance(self.m, d, self.og, g, DISTMAX, self.ft)
        return out


def interp_q(qrec, t_ms, qadr):
    k0 = int(np.clip(math.floor(t_ms), 0, len(qrec) - 1))
    k1 = min(k0 + 1, len(qrec) - 1)
    a = float(np.clip(t_ms - k0, 0.0, 1.0))
    q = (1 - a) * np.asarray(qrec[k0], np.float64) + a * np.asarray(qrec[k1], np.float64)
    qq = q[qadr + 3:qadr + 7]
    n = np.linalg.norm(qq)
    if n > 0:
        q[qadr + 3:qadr + 7] = qq / n
    return q


def first_contact(cm, qrec, S0, V, t_end_ms, which):
    """First contact time (ms) between the ball (S(t) = S0 + V t/1000) and the geoms `which`; None if none in
    [0, t_end_ms]. Also returns the minimum signed distance found and the geom index of the first contact."""
    qadr = cm.qadr
    T = min(len(qrec) - 1, int(t_end_ms))
    root = np.asarray(qrec[:T + 1, qadr:qadr + 3], np.float64)
    ks = np.arange(T + 1)
    S = S0[None, :] + V[None, :] * (ks[:, None] / 1000.0)
    near = np.linalg.norm(S - root, axis=1) - cm.R < 6.0          # the fly is < ~3.5 mm from its root to any part
    dk = np.full(T + 1, np.inf)
    gk = np.full(T + 1, -1)
    for k in np.flatnonzero(near):
        dd = cm.dists(qrec[k], S[k], which)
        dk[k] = dd.min()
        gk[k] = int(np.argmin(dd))
    dmin = float(dk[np.isfinite(dk)].min()) if np.isfinite(dk).any() else None
    for k in range(T):
        a, b = dk[k], dk[k + 1]
        if not (np.isfinite(a) or np.isfinite(b)):
            continue
        if a < 0:
            return float(k), dmin, int(gk[k])
        if b < 0 or (min(a, b) < GRAZE_MM):
            for j in range(1, 11):
                t = k + j / 10.0
                dd = cm.dists(interp_q(qrec, t, qadr), S0 + V * (t / 1000.0), which)
                if dd.min() < 0:
                    return float(t), min(dmin, float(dd.min())) if dmin is not None else float(dd.min()), int(np.argmin(dd))
    return None, dmin, -1


def bounding_contact(H, TH, S0, V, R, Rh, Rt):
    """Test V's definition: first k + 0.5 ms with the ball surface touching the head (Rh) or thorax (Rt) bounding
    sphere (geom centres H, TH [T, 3] sampled at k + 0.5); and the minimum clearance."""
    T = len(H)
    t = (np.arange(T) + 0.5) / 1000.0
    S = S0[None, :] + V[None, :] * t[:, None]
    c = np.minimum(np.linalg.norm(S - H, axis=1) - (R + Rh), np.linalg.norm(S - TH, axis=1) - (R + Rt))
    hit = np.flatnonzero(c <= 0)
    return (float(hit[0] + 0.5) if len(hit) else None), float(c.min())


def world_contacts(args):
    """Worker: args = (make_world_module, R, qadr, items); items = [(key, row of SHARED['qrec'], S0, V, t_end)].
    Returns {key: dict(primary_ms, primary_geom, primary_min_mm, any_ms, any_geom)}."""
    import importlib
    mod, R, qadr, items = args
    M = importlib.import_module(mod)
    cm = ContactModel(M.make_world, R, qadr)
    out = {}
    for key, qi, S0, V, t_end in items:
        qrec = SHARED['qrec'][qi]
        S0 = np.asarray(S0, np.float64)
        V = np.asarray(V, np.float64)
        tp, dmin, gi = first_contact(cm, qrec, S0, V, t_end, cm.prim)
        ta, _, ga = first_contact(cm, qrec, S0, V, t_end, cm.allg)
        out[key] = dict(primary_ms=tp, primary_geom=(cm.prim_names[gi] if (tp is not None and gi >= 0) else None),
                        primary_min_mm=dmin, any_ms=ta,
                        any_geom=((mj.mj_id2name(cm.m, mj.mjtObj.mjOBJ_GEOM, cm.allg[ga]) or '').split('/')[-1]
                                  if (ta is not None and ga >= 0) else None))
    return out


def model_facts(make_world, R, qadr):
    cm = ContactModel(make_world, R, qadr)
    m = cm.m
    return dict(head_group=list(HEAD_GROUP), thorax=list(THORAX), geom_types=cm.mesh_types,
                n_fly_geoms=len(cm.allg), rbound={n: float(cm.rb[g]) for n, g in zip(cm.prim_names, cm.prim)},
                mujoco=mj.__version__, nq=int(m.nq),
                mesh_hull_graph=bool(getattr(m, 'mesh_graphadr', None) is not None and len(m.mesh_graphadr) > 0
                                     and int(np.max(m.mesh_graphadr)) >= 0))
