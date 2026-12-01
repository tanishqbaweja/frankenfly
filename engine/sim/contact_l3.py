"""Level run L3: the online coin contact test BY BODY PART inside the closed loop (OURS). MuJoCo's own geom distance
(mj_geomDistance, CPU MuJoCo; meshes through their convex hulls) between a coin sphere and EVERY fly geom, through test
V2's contact_v2.ContactModel (imported unchanged; the coin is a mocap sphere with contype 0: a sensor volume that never
pushes the fly). Returns the short names of all overlapping geoms; level_l3 classifies them (mouthparts, tarsi,
antennae, other) and applies our game rule.

AMENDMENT A1 (2026-11-02, before any smoke test or result; run_plan.json "amendments"): the r02 selftest showed that a
coin centred on a geom does NOT report that geom (all five test geoms: c_haustellum, lf_tarsus5, rh_tarsus3, l_arista,
c_thorax). MuJoCo's convex distance misses a geom that lies wholly inside the coin (test F saw the same function return
spurious exact 0.0 values [C]). So a geom now overlaps a coin if
    (a) MuJoCo's geom distance is < 0 (unchanged; an exact 0.0 never counts), OR
    (b) at least one vertex of the geom's own mesh lies inside the coin sphere (|v - S| < r), with the vertices placed in
        the world by MuJoCo's own kinematics (geom_xpos + geom_xmat v; test F's diagnostic used the same transform), OR
    (c) for a geom that is not a mesh (none expected), its centre lies inside the coin.
For every overlapping geom touching() also says which test found it ('both', 'mj' = MuJoCo only, 'vertex' = vertex/centre
only), so the job can log how often (b) was needed.
"""
import numpy as np

import contact_v2 as CV
import level_l3 as L3


class CoinParts:
    """One CPU contact model per coin radius; touching() at the pose sampled in the bin (after 6 of its 10 steps)."""

    def __init__(self, make_world, radii, qadr):
        import mujoco as mj
        self.cms = {float(r): CV.ContactModel(make_world, float(r), qadr) for r in sorted(set(radii))}
        cm = next(iter(self.cms.values()))
        self.names = [(mj.mj_id2name(cm.m, mj.mjtObj.mjOBJ_GEOM, g) or '').split('/')[-1] for g in cm.allg]
        for cm2 in self.cms.values():
            assert [(mj.mj_id2name(cm2.m, mj.mjtObj.mjOBJ_GEOM, g) or '').split('/')[-1] for g in cm2.allg] == self.names
        missing = [g for g in L3.MOUTH_GEOMS + L3.TARSUS_GEOMS if g not in self.names]
        assert not missing, f'run 3 coin rule: geoms missing from the fly model: {missing}'
        self.part = np.array([L3.part_of(nm) for nm in self.names])
        self.calls = 0
        # A1: each fly geom's mesh vertices in its own geom frame (MuJoCo's compiled mesh_vert), and their largest
        # distance from the geom centre (an exact bound for the vertex test's pre-filter)
        m = cm.m
        mesh_t = int(mj.mjtGeom.mjGEOM_MESH)
        self.verts, self.vrad = [], np.zeros(len(cm.allg))
        for i, g in enumerate(cm.allg):
            if int(m.geom_type[g]) == mesh_t and int(m.geom_dataid[g]) >= 0:
                did = int(m.geom_dataid[g])
                va, vn = int(m.mesh_vertadr[did]), int(m.mesh_vertnum[did])
                V = np.asarray(m.mesh_vert[va:va + vn], np.float64).copy()
                self.verts.append(V)
                self.vrad[i] = float(np.sqrt((V ** 2).sum(1)).max())
            else:
                self.verts.append(None)
                self.vrad[i] = 0.0
        self.n_mesh = int(sum(v is not None for v in self.verts))
        self.n_verts = int(sum(len(v) for v in self.verts if v is not None))

    def inventory(self):
        """Which geom names fall in which part class (for the plan's checks and the log)."""
        return {p: [nm for nm, q in zip(self.names, self.part) if q == p] for p in L3.PARTS}

    def _world_verts(self, cm, i):
        d = cm.d
        g = cm.allg[i]
        C = np.asarray(d.geom_xpos[g], np.float64)
        Rm = np.asarray(d.geom_xmat[g], np.float64).reshape(3, 3)
        return C, C[None, :] + self.verts[i].dot(Rm.T)

    def vertex_dists(self, S, r, cm=None):
        """A1: for every fly geom at the pose last set in cm.d, min over its mesh vertices of |v - S| - r (mm; < 0 = a
        vertex inside the coin). Where the geom's vertex radius cannot reach the coin, the positive lower bound
        |centre - S| - vertex radius - r is returned instead; for a non-mesh geom, |centre - S| - r."""
        cm = cm or next(iter(self.cms.values()))
        d = cm.d
        S = np.asarray(S, np.float64)
        G = np.asarray(cm.allg, np.int64)
        C = np.asarray(d.geom_xpos[G], np.float64)
        dc = np.sqrt(((C - S[None, :]) ** 2).sum(1))
        out = dc - self.vrad - r
        for i in np.flatnonzero(out <= 0.0):
            if self.verts[i] is None:
                continue
            _, W = self._world_verts(cm, i)
            out[i] = float(np.sqrt(((W - S[None, :]) ** 2).sum(1)).min()) - r
        return out

    def touching(self, qpos, S, r):
        """Short names of the fly geoms overlapping the coin sphere (centre S, radius r) at pose qpos (the A1 rule), the
        overall closest distance (mm), the closest distance per part class, and for each named geom which test found it
        ('both', 'mj', 'vertex'). Logged distances: MuJoCo's (geoms farther than contact_v2.DISTMAX report DISTMAX);
        where the vertex test finds an overlap, the smaller of the two; where MuJoCo returned exactly 0.0 without a
        vertex inside, the vertex distance."""
        cm = self.cms[float(r)]
        self.calls += 1
        S = np.asarray(S, np.float64)
        dd = cm.dists(np.asarray(qpos, np.float64), S, cm.allg)      # also sets the pose (mj_kinematics)
        dv = self.vertex_dists(S, r, cm)
        mjin = dd < 0
        vin = dv < 0
        hit = mjin | vin
        dl = np.asarray(dd, np.float64).copy()
        dl[vin] = np.minimum(dd[vin], dv[vin])
        z = (dd == 0.0) & ~vin
        dl[z] = dv[z]
        idx = np.flatnonzero(hit)
        kinds = ['both' if (mjin[i] and vin[i]) else ('mj' if mjin[i] else 'vertex') for i in idx]
        dparts = {p: float(dl[self.part == p].min()) for p in L3.PARTS if np.any(self.part == p)}
        return [self.names[i] for i in idx], float(dl.min()), dparts, kinds

    def at_geom(self, qpos, geom, r, offset=(0.0, 0.0, 0.0)):
        """Selftest helper: the touching list for a coin centred on geom `geom` (its MuJoCo geom centre at pose qpos)
        plus an offset (mm)."""
        import mujoco as mj
        cm = self.cms[float(r)]
        d = cm.d
        d.qpos[:] = np.asarray(qpos, np.float64)
        mj.mj_kinematics(cm.m, d)
        g = cm.allg[self.names.index(geom)]
        S = np.array(d.geom_xpos[g], np.float64) + np.asarray(offset, np.float64)
        return self.touching(qpos, S, r)[0], S

    def selftest_a1(self, qpos, r, geoms):
        """A1 selftest (no physics step; the CPU model at pose qpos):
        (1) frame check (pass mark): for every fly mesh geom, a coin placed so that the geom's vertex farthest from its
            centre lies 0.01 mm inside the coin must give a MuJoCo distance of about -0.01 mm: our world-space vertices
            are where MuJoCo puts the geom (median within 0.003 mm of -0.01 mm, none above +0.005 mm);
        (2) containment diagnostic (logged only): MuJoCo's distance and the vertex distance for a coin centred on each
            geom in `geoms`, and along a line into the first of them."""
        import mujoco as mj
        cm = self.cms[float(r)]
        m, d = cm.m, cm.d
        q = np.asarray(qpos, np.float64)
        ft = np.zeros(6)

        def mjdist(g, S):
            d.qpos[:] = q
            d.mocap_pos[cm.mocap] = S
            mj.mj_kinematics(m, d)
            return float(mj.mj_geomDistance(m, d, cm.og, g, CV.DISTMAX, ft))

        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        frame = []
        for i, g in enumerate(cm.allg):
            if self.verts[i] is None:
                continue
            C, W = self._world_verts(cm, i)
            j = int(np.argmax(((W - C[None, :]) ** 2).sum(1)))
            u = W[j] - C
            nu = float(np.linalg.norm(u))
            if nu < 1e-9:
                continue
            S = W[j] + u / nu * (r - 0.01)
            dm = mjdist(g, S)
            dvt = float(self.vertex_dists(S, r, cm)[i])
            frame.append(dict(geom=self.names[i], mj=round(dm, 6), vertex=round(dvt, 6),
                              vrad=round(float(self.vrad[i]), 4), rbound=round(float(m.geom_rbound[g]), 4)))
        mjv = np.array([x['mj'] for x in frame]) if frame else np.zeros(0)
        fr = dict(n=len(frame), mj_median=(round(float(np.median(mjv)), 6) if len(mjv) else None),
                  mj_min=(round(float(mjv.min()), 6) if len(mjv) else None),
                  mj_max=(round(float(mjv.max()), 6) if len(mjv) else None),
                  n_mj_exact_zero=int((mjv == 0.0).sum()), n_within_3um_of_minus_10um=int((np.abs(mjv + 0.01) < 0.003).sum()),
                  n_above_5um=int((mjv > 0.005).sum()),
                  vrad_le_rbound=bool(all(x['vrad'] <= x['rbound'] + 1e-4 for x in frame)), rows=frame)
        fr['ok'] = bool(len(mjv) > 0 and abs(fr['mj_median'] + 0.01) < 0.003 and fr['n_above_5um'] == 0)
        cont = {}
        for geom in geoms:
            i = self.names.index(geom)
            g = cm.allg[i]
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            C = np.array(d.geom_xpos[g], np.float64)
            dm = mjdist(g, C)
            dvt = float(self.vertex_dists(C, r, cm)[i])
            vmax = None
            if self.verts[i] is not None:
                _, W = self._world_verts(cm, i)
                vmax = float(np.sqrt(((W - C[None, :]) ** 2).sum(1)).max())
            cont[geom] = dict(mj_centred=round(dm, 6), vertex_centred=round(dvt, 6),
                              farthest_vertex_mm=(None if vmax is None else round(vmax, 4)),
                              wholly_inside=(None if vmax is None else bool(vmax < r)))
        geom = geoms[0]
        i = self.names.index(geom)
        g = cm.allg[i]
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        C = np.array(d.geom_xpos[g], np.float64)
        scan = []
        for s in np.linspace(r + self.vrad[i] + 0.1, 0.0, 15):
            S = C + np.array([1.0, 0.0, 0.0]) * float(s)
            dm = mjdist(g, S)
            dvt = float(self.vertex_dists(S, r, cm)[i])
            scan.append([round(float(s), 4), round(dm, 6), round(dvt, 6)])
        out = dict(n_fly_geoms=len(cm.allg), n_mesh_geoms=self.n_mesh, n_vertices=self.n_verts, frame_check=fr,
                   containment=cont, scan_geom=geom, scan_dir='world +x from the geom centre (qpos0)',
                   scan_rows='[coin centre offset from the geom centre mm, MuJoCo distance mm, vertex distance mm]',
                   scan=scan)
        out['ok'] = bool(fr['ok'] and self.n_mesh > 0)
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        return out
