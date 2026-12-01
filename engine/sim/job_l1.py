"""Level run L1: the MaleCNS v1.0 brain (sim.py, plain model, scale 0.6) in a NeuroMechFly body (FlyGym 2.1.0) plays
our platformer level on the LABELLED SHORTCUT (test V2's settings). Runs ON the Colab runtime (T4):

    python -u /content/work/job_l1.py --stages install,specs,data,graph,check --run-id r01

Reused unchanged (md5s asserted in `specs`): test V/V2's job_v.py (helpers: install/specs/data/graph stages, EyeCtx,
BrainCtx, readout_list, spike_times, first_bit), vbody.py + vbody2.py (body, walking program, jump, landing assist),
contact_v2.py, veyes.py, sim.py, mcns_lib.py, job_part1.py, eyes2.py, motion.py, job_motion.py. New (ours):
level_sim.py (the level's rules), contact_level.py (contacts with the level's objects), preview_l1.py (raw MuJoCo
preview), export_l1.py (the three.js replay format).

Stages:
  install, specs, data, graph   test V's (job_v.s_*), plus md5 checks of the new scripts against run_plan.json
  check    NO simulation: the input sets (LC4 + LPLC2 per side; test T's sugar sets), the degree shuffle (rng from the
           plan) and its static facts, the CPU contact model, joint names and axis order
  smoke    code check: the 2 smoke worlds (seeds from the plan), a short run through the whole pipeline (loop, contacts,
           summary, recordings, previews) into l1/smoke/; never used for any setting or result
  main     the 32 runs (16 real wiring, 16 degree-shuffled) in one physics batch, until every fly passed the flagpole or
           30 s; contacts; per-run summary -> l1/summary_raw.json, l1/per_run.json; arrays in /content/scratch
  export   the clip runs by the plan's rule: recordings (flylevel-recording v1 + eye columns), per-run level files,
           raw MuJoCo previews -> l1/
Writes /content/out/l1/*; prints ASCII only; no at-signs.
"""
import argparse
import json
import math
import os
import sys
import time
import traceback

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('MUJOCO_GL', 'egl')
WORK = os.environ.get('WORK', '/content/work')
OUT = os.environ.get('OUT', '/content/out')
SCR = os.environ.get('SCRATCH', '/content/scratch')
L1 = f'{OUT}/l1'
sys.path.insert(0, WORK)
for _d in (OUT, SCR, L1):
    os.makedirs(_d, exist_ok=True)

import numpy as np  # noqa: E402

import job_v as JV  # noqa: E402
import level_sim as LS  # noqa: E402
import mcns_lib as L  # noqa: E402

JV.RES = f'{L1}/jv_results.json'
JV._LOGF.append(open(f'{L1}/job_l1_log.txt', 'a'))
log, clean, utc, dump = JV.log, JV.clean, JV.utc, JV.dump
DEV = JV.DEV
PLAN = f'{OUT}/prereg.json'                     # = run_plan.json, uploaded under the name test V's helpers read
RES = f'{L1}/results_l1.json'
R = {}
CHUNK_MS = 1.8
NEW_SCRIPTS = ('job_l1.py', 'level_sim.py', 'contact_level.py', 'preview_l1.py', 'export_l1.py', 'steer_l1.py')
REUSED = ('job_v.py', 'vbody.py', 'vbody2.py', 'contact_v2.py', 'veyes.py', 'sim.py', 'mcns_lib.py', 'job_part1.py',
          'eyes2.py', 'motion.py', 'job_motion.py')
EXTRA_READ = ('MN9',)


def save():
    dump(R, RES)


def plan():
    return json.load(open(PLAN))


def v2frozen():
    return json.load(open(f'{OUT}/frozen_v2.json'))


def sync(torch):
    if DEV == 'cuda':
        torch.cuda.synchronize()


# ================================================================================================ stages: setup
def s_specs1():
    JV.s_specs()
    P = plan()
    d = dict(new_md5={f: L.md5(f'{WORK}/{f}') for f in NEW_SCRIPTS},
             reused_md5={f: L.md5(f'{WORK}/{f}') for f in REUSED},
             plan_md5=L.md5(PLAN), frozen_v2_md5=L.md5(f'{OUT}/frozen_v2.json'),
             eye_dirs_md5=L.md5(f'{OUT}/eye_dirs_local_v2.npz'))
    for f, m in d['new_md5'].items():
        assert m == P['code_md5'][f], f'{f} differs from run_plan.json'
    for f, m in d['reused_md5'].items():
        assert m == P['reuse_scripts_md5'][f], f'{f} differs from the V2 copy'
    assert d['frozen_v2_md5'] == P['v2_settings']['frozen_v2_md5'], 'frozen_v2.json differs'
    assert d['eye_dirs_md5'] == P['v2_settings']['eye_dirs_local_v2_md5'], 'eye_dirs_local_v2.npz differs'
    R['specs'] = d
    save()
    log('specs l1', json.dumps(d))


def resolve(N, types, side):
    ty = N['type'].astype(str).to_numpy()
    sd = N['side'].astype(str).to_numpy()
    return [int(i) for i in np.flatnonzero(np.isin(ty, list(types)) & (sd == side))]


def input_sets(P, Pop, N):
    """The brain's input cells: LC4 + LPLC2 of each side (V2's shortcut sets) and test T's sugar sets. Returns
    (sorted input list, group of each input: 0 = left looming cells, 1 = right looming cells, 2 = sugar cells, sets)."""
    pp = Pop['pops']
    sets = dict(loom_L=sorted(pp['LC4']['by_side']['L']['idx'] + pp['LPLC2']['by_side']['L']['idx']),
                loom_R=sorted(pp['LC4']['by_side']['R']['idx'] + pp['LPLC2']['by_side']['R']['idx']))
    T = P['taste_sets']
    for nm in ('sugar_L', 'sugar_R'):
        ix = resolve(N, T[nm]['types'], T[nm]['side'])
        assert ix == sorted(T[nm]['idx']), f'{nm} differs from test T'
        sets[nm] = ix
    allin = [i for v in sets.values() for i in v]
    assert len(allin) == len(set(allin)), 'input sets overlap'
    inputs = sorted(allin)
    grp = {}
    for i in sets['loom_L']:
        grp[i] = 0
    for i in sets['loom_R']:
        grp[i] = 1
    for i in sets['sugar_L'] + sets['sugar_R']:
        grp[i] = 2
    return inputs, np.array([grp[i] for i in inputs], np.int64), sets


def readouts(Pop):
    rd = JV.readout_list(Pop)
    for name in EXTRA_READ:
        for sd in ('L', 'R'):
            for i in Pop['pops'][name]['by_side'].get(sd, {}).get('idx', []):
                rd.append((name, sd, int(i)))
    assert rd[0][:2] == ('GF', 'L') and rd[1][:2] == ('GF', 'R')
    return rd


def walk_drive(pre, post, w, src, n, steps=3):
    u = np.zeros(n, np.float64)
    u[np.asarray(src, np.int64)] = 1.0
    out = []
    for _ in range(steps):
        u = np.bincount(post, weights=w * u[pre], minlength=n)
        out.append(u)
    return out


def s_check():
    import job_part1 as J
    import contact_v2 as CV
    import vbody as VB
    import mujoco as mj
    P = plan()
    g, N = J.graph()
    Pop = J.pops_load()
    inputs, grp, sets = input_sets(P, Pop, N)
    rd = readouts(Pop)
    mn9 = Pop['pops']['MN9']['by_side']['L']['idx']
    assert mn9 == [int(P['taste_sets']['MN9_L_idx'])], 'MN9_L index differs from test T'
    out = dict(inputs=dict(n=len(inputs), per_set={k: len(v) for k, v in sets.items()}),
               readouts=dict(n=len(rd), names=sorted(set(f'{a}_{b}' for a, b, _ in rd))))
    rng = int(P['runs']['scrambled']['degree_shuffle_rng'])
    gd = L.shuffled(g, rng)
    pre = np.asarray(g['pre'], np.int64)
    n = g['n']
    gf = {sd: Pop['pops']['GF']['by_side'][sd]['idx'][0] for sd in ('L', 'R')}
    facts = {}
    for lab, post in (('real', np.asarray(g['post'], np.int64)), ('scrambled', np.asarray(gd['post'], np.int64))):
        cnt = np.asarray(g['cnt'], np.float64)
        f = {}
        for s_in in ('loom_L', 'loom_R'):
            src = np.zeros(n, bool)
            src[sets[s_in]] = True
            m = src[pre]
            direct = np.bincount(post[m], weights=cnt[m], minlength=n)
            f[f'{s_in}_direct_to_GF'] = {sd: int(direct[gf[sd]]) for sd in ('L', 'R')}
            wd = walk_drive(pre, post, cnt, sets[s_in], n, 2)
            f[f'{s_in}_walk2_to_GF'] = {sd: float(f'{wd[1][gf[sd]]:.6g}') for sd in ('L', 'R')}
        sug = sets['sugar_L'] + sets['sugar_R']
        src = np.zeros(n, bool)
        src[sug] = True
        m = src[pre]
        direct = np.bincount(post[m], weights=cnt[m], minlength=n)
        f['sugar_direct_to_MN9_L'] = int(direct[mn9[0]])
        wd = walk_drive(pre, post, cnt, sug, n, 3)
        wa = walk_drive(pre, post, np.abs(cnt), sug, n, 3)
        f['sugar_walk_to_MN9_L'] = dict(signed=[float(f'{u[mn9[0]]:.6g}') for u in wd],
                                        unsigned=[float(f'{u[mn9[0]]:.6g}') for u in wa])
        facts[lab] = f
    out['wiring'] = dict(degree_shuffle=dict(rng=rng, hash=gd['hash'],
                                             post_changed_frac=round(float((np.asarray(gd['post']) != np.asarray(g['post'])).mean()), 6)),
                         facts=facts, real_hash=g['hash'])
    cm = CV.ContactModel(VB.make_world, 6.0, 0)
    m = cm.m
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE]
    jn = []
    for j in range(m.njnt):
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            continue
        jn.append((int(m.jnt_qposadr[j]), (mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or '').split('/')[-1],
                   int(m.jnt_bodyid[j])))
    jn.sort()
    by_body = {}
    for adr, nm, b in jn:
        by_body.setdefault(b, []).append(nm.split('-')[-1])
    orders = sorted(set(tuple(v) for v in by_body.values() if len(v) == 3))
    out['model'] = dict(contact=CV.model_facts(VB.make_world, 6.0, 0), free_joints=len(free),
                        free_joint_body=(mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(m.jnt_bodyid[free[0]])) or ''),
                        n_joints=len(jn), joint_names=[nm for _, nm, _ in jn], qposadr=[a for a, _, _ in jn],
                        three_dof_orders=[list(o) for o in orders])
    R['check'] = out
    save()
    log('check', json.dumps(out)[:3000])


# ================================================================================================ amendment A1: steering
STEER_CAL = f'{L1}/steer_cal.json'


def s_steer_cal():
    """Amendment A1: calibration of our heading hold WITHOUT the brain: fixed CPG asymmetry per world, turning rate
    from 0.8 s to the end; the controller constants by the rule in the plan (steer_l1.calibrate)."""
    import torch
    import warp as wp
    import steer_l1 as ST
    import vbody2 as VB2
    P = plan()
    C = P['steering']['calibration']
    FV = v2frozen()
    seeds = [int(x) for x in C['walk_seeds']]
    asym = [float(x) for x in C['asym_per_world']]
    n, T = len(seeds), int(C['T_ms'])
    t0 = time.time()
    body = VB2.Body2(n, max_ms=T, noise_sigma=P['body']['cpg_noise_sigma'], record_qpos=False, log=log)
    prm = np.zeros((n, len(body.cpg.names)))
    assert body.cpg.names[-1] == 'asym'
    prm[:, -1] = asym
    tv = body.torch_views(torch)
    body.start(seeds, params=prm)
    TH = np.zeros((n, T // 10, 3))
    for k in range(T):
        body.replay(10)
        if k % 10 == 9:
            wp.synchronize_device()
            TH[:, k // 10] = tv['geom_xpos'][:, body.thorax_gid].cpu().numpy()
    wp.synchronize_device()
    th_rest = np.array(FV['thorax_rest'], np.float64)
    frames = LS.Frames(FV['track_axis'], th_rest[:2], P['level_game']['level_origin']['thorax_rest_level_xy_mm'])
    cal = ST.calibrate(asym, TH, frames, 10.0, P['steering']['rule'])
    sp = np.linalg.norm(TH[:, -1, :2] - TH[:, 80, :2], axis=1) / ((T - 810) / 1000.0)
    cal['speed_mm_s'] = [round(float(x), 3) for x in sp]
    cal.update(seeds=seeds, T_ms=T, wall_s=round(time.time() - t0, 1), written_utc=utc())
    dump(cal, STEER_CAL)
    R['steer_cal'] = cal
    save()
    log('steer_cal', json.dumps(cal)[:2500])
    del body


def steer_setup(P, frames, n):
    import steer_l1 as ST
    if 'steering' not in P or not os.path.exists(STEER_CAL):
        return None, None
    cal = json.load(open(STEER_CAL))
    if not cal['use']:
        return None, cal
    return ST.Steer(cal, frames, n), cal


# ================================================================================================ the closed loop
class SparseChunks:
    """eyes2.chunk_matrix's weights (exact time-average of 1 ms bins over 1.8 ms chunks), row by row."""

    def __init__(self, T_ms, cms, nch):
        self.rows, self.last = [], []
        for j in range(nch):
            t0, t1 = j * cms, (j + 1) * cms
            ks, ws = [], []
            for k in range(int(math.floor(t0)), min(int(math.ceil(t1)), T_ms)):
                ov = min(t1, k + 1) - max(t0, k)
                if ov > 0:
                    ks.append(k)
                    ws.append(ov / cms)
            self.rows.append((ks, ws))
            self.last.append(max(ks))


def build_rows(P, which):
    rows = []
    if which == 'smoke':
        S = P['smoke']
        for wiring, seed in zip(S['wirings'], S['walk_seeds']):
            rows.append(dict(wiring=wiring, walk_seed=int(seed)))
    else:
        for wiring in ('real', 'scrambled'):
            for seed in P['runs'][wiring]['walk_seeds']:
                rows.append(dict(wiring=wiring, walk_seed=int(seed)))
    return rows


def run_level(P, rows, T_max, tag):
    """Physics + our level code + the brain in lockstep (test V2's closed loop, extended to the level)."""
    import torch
    import warp as wp
    import contact_level as CL
    import job_part1 as J
    import vbody as VB
    import vbody2 as VB2
    J.torch_setup()
    torch.backends.cuda.matmul.allow_tf32 = False
    FV = v2frozen()
    G = P['level_game']
    n = len(rows)
    seeds = [r['walk_seed'] for r in rows]
    g, N = J.graph()
    Pop = J.pops_load()
    inputs, grp, sets = input_sets(P, Pop, N)
    rd = readouts(Pop)
    read_idx = [i for _, _, i in rd]
    scale = float(P['reuse']['weight_scale'])
    # brains: one per wiring (contiguous world ranges)
    brains, binfo = [], []
    for wiring in ('real', 'scrambled'):
        ws = [i for i, r in enumerate(rows) if r['wiring'] == wiring]
        if not ws:
            continue
        lo, hi = min(ws), max(ws) + 1
        assert ws == list(range(lo, hi))
        if wiring == 'real':
            gg = dict(g, label='real')
        else:
            gg = L.shuffled(g, int(P['runs']['scrambled']['degree_shuffle_rng']))
        seed = int(P['smoke']['brain_seeds'][wiring] if tag == 'smoke' else P['runs'][wiring]['brain_seed'])
        bc = JV.BrainCtx(torch, gg, lo, hi, scale, inputs, read_idx, gg.get('label', wiring), gg.get('hash'))
        bc.seed = seed
        bc.wiring = wiring
        brains.append(bc)
        binfo.append(dict(wiring=wiring, lo=lo, hi=hi, seed=seed, graph_hash=gg.get('hash'), n_inputs=len(inputs)))
        del gg
    gidx = torch.as_tensor(grp, device=DEV)
    t0 = time.time()
    body = VB2.Body2(n, max_ms=T_max, noise_sigma=P['body']['cpg_noise_sigma'], record_qpos=True, log=log)
    build_s = round(time.time() - t0, 1)
    tv = body.torch_views(torch)
    body.start(seeds)
    wp.synchronize_device()
    th_rest = tv['geom_xpos'][0, body.thorax_gid].cpu().numpy().astype(np.float64)
    R0 = tv['xmat'][0, body.thorax_bid].cpu().numpy().astype(np.float64)
    up_local = R0[2, :]
    rest_dev = dict(thorax_rest_mm=float(np.abs(th_rest - np.array(FV['thorax_rest'])).max()),
                    up_local=float(np.abs(up_local - np.array(FV['assist']['up_local'])).max()))
    log(f'{tag}: rest pose vs V2 {json.dumps(rest_dev)}')
    assert rest_dev['thorax_rest_mm'] < 1e-2 and rest_dev['up_local'] < 1e-3, 'rest pose differs from V2'
    frames = LS.Frames(FV['track_axis'], th_rest[:2], G['level_origin']['thorax_rest_level_xy_mm'])
    game = LS.LevelGame(G, frames, n, FV['head_rbound'], T_max)
    coin_chk = CL.OnlineCoinCheck(VB.make_world, [c['radius_mm'] for c in G['coins']], body.qadr)
    steer, steer_cal = steer_setup(P, frames, n)
    prm = np.zeros((n, len(body.cpg.names)))
    asym_log = np.zeros((n, T_max // 10 + 1), np.float32)
    head_log = np.full((n, T_max // 10 + 1), np.nan, np.float32)
    log(f'{tag}: steering ' + ('ON ' + json.dumps({k: steer_cal[k] for k in ('slope_deg_s_per_unit', 'r2', 'tau_s', 'amax')})
                               if steer is not None else ('OFF (calibration rule not met)' if steer_cal else 'OFF')))
    Jg = G['jump']
    body.set_jump(legs_on=np.ones(n, np.int32), kick_on=np.ones(n, np.int32), kvec=np.zeros((n, 3)),
                  ext=np.tile(np.array(FV['jump']['ext_pose']), (n, 1)), ovr=np.array(FV['jump']['ovr'], np.int32),
                  ext_steps=np.full(n, int(round(Jg['legs_ext_ms'] * 10)), np.int32),
                  adh_off=np.full(n, int(round(Jg['adhesion_off_ms'] * 10)), np.int32))
    A = FV['assist']
    assert A['on_steps'] == int(Jg['assist']['on_steps']) and A['off_steps'] == int(Jg['assist']['off_steps'])
    body.set_assist(A['on_steps'], A['off_steps'], A['gain_per_s'], A['up_local'])
    for bc in brains:
        bc.reset(bc.seed)
    nch = int(math.floor(T_max / CHUNK_MS + 1e-9))
    avg = SparseChunks(T_max, CHUNK_MS, nch)
    recs = [torch.zeros((nch, bc.B, len(bc.ridx)), dtype=torch.int32, device=DEV) for bc in brains]
    H_all = np.zeros((n, T_max, 3), np.float32)
    TH_all = np.zeros((n, T_max, 3), np.float32)
    RM_all = np.zeros((n, T_max, 3, 3), np.float32)
    drive_all = np.zeros((n, T_max, 3), np.float32)
    theta_all = np.full((n, T_max, game.E), np.nan, np.float32)
    K_all = np.zeros((n, 3))
    J_all = np.full(n, VB.BIG, np.int64)
    dt_ms = body.timestep * 1000.0
    lock = dict(exchanges=0, max_lead_ms=-1.0, min_lead_ms=1e9, violations=0)
    sched_ok = True
    bins = {}
    j = 0
    k_stop = T_max
    coin_wall = 0.0
    t_start = time.perf_counter()
    last_log = t_start
    for k in range(T_max):
        body.replay(6)
        wp.synchronize_device()
        Hk = tv['geom_xpos'][:, body.head_gid].cpu().numpy().astype(np.float64)
        THk = tv['geom_xpos'][:, body.thorax_gid].cpu().numpy().astype(np.float64)
        RMk = tv['xmat'][:, body.thorax_bid].cpu().numpy()
        cands = game.coin_candidates(THk)
        qnow = tv['qpos'].cpu().numpy() if cands else None
        sync(torch)
        body.replay(4)
        H_all[:, k], TH_all[:, k], RM_all[:, k] = Hk, THk, RMk
        if cands:
            tc = time.perf_counter()
            for w, c, S, r in cands:
                hit, dist, geom = coin_chk.touch(qnow[w], S, r)
                if hit:
                    game.coin_touched(w, c, k, geom=geom, dist=round(dist, 4))
            coin_wall += time.perf_counter() - tc
        drive, th = game.step(k, Hk, THk)
        if steer is not None and k % 10 == 0:
            a_, hd_ = steer.update(k, game)
            asym_log[:, k // 10], head_log[:, k // 10] = a_, hd_
            if np.any(prm[:, -1] != a_):
                prm[:, -1] = a_
                wp.copy(body.cpg.params, wp.array(prm, dtype=wp.float64))
        drive_all[:, k] = drive
        theta_all[:, k] = th
        bins[k] = drive
        while j < nch and avg.last[j] <= k:
            ks, wsj = avg.rows[j]
            rc = None
            for kk, ww in zip(ks, wsj):
                x = bins[kk] * ww
                rc = x if rc is None else rc + x
            rct = torch.as_tensor(rc, dtype=torch.float32, device=DEV)
            for bi, bc in enumerate(brains):
                r_in = rct[bc.lo:bc.hi][:, gidx]
                recs[bi][j] = bc.chunk(r_in)
            gfb = torch.cat([rc_[j][:, :2] for rc_ in recs], 0).cpu().numpy()
            new = np.flatnonzero((gfb != 0).any(1))
            changed = False
            for w in new:
                st = [JV.first_bit(gfb[w, s_]) if gfb[w, s_] != 0 else 99 for s_ in (0, 1)]
                ts = j * CHUNK_MS + min(st) * 0.1
                res = game.on_gf(int(w), ts, k, 'LR'[int(np.argmin(st))])
                if res is not None:
                    onset, kick = res
                    js = int(round(onset / dt_ms))
                    if js <= body.steps_done:
                        sched_ok = False
                    J_all[w] = js
                    K_all[w] = kick
                    changed = True
            if changed:
                body.set_jump(kvec=K_all)
                body.schedule(np.minimum(J_all, VB.BIG).astype(np.int32))
            lead = (k + 1.0) - (j + 1) * CHUNK_MS
            lock['exchanges'] += 1
            lock['max_lead_ms'] = max(lock['max_lead_ms'], lead)
            lock['min_lead_ms'] = min(lock['min_lead_ms'], lead)
            if lead < -1e-9 or avg.last[j] > k or body.steps_done != 10 * (k + 1):
                lock['violations'] += 1
            j += 1
        for kk in [x for x in bins if x < k - 3]:
            del bins[kk]
        if time.perf_counter() - last_log > 60:
            last_log = time.perf_counter()
            log(f'  {tag}: t = {k / 1000:.2f} s, finished {int((game.finish_k >= 0).sum())}/{n}, wall '
                f'{last_log - t_start:.0f} s')
        if (game.finish_k >= 0).all() and k >= game.finish_k.max() + int(P['runs']['after_last_finish_ms']):
            k_stop = k + 1
            break
    wp.synchronize_device()
    sync(torch)
    wall = time.perf_counter() - t_start
    lock.update(brain_sim_ms=round(j * CHUNK_MS, 2), world_sim_ms=float(body.steps_done) * dt_ms, chunks=j,
                jump_schedule_in_future=bool(sched_ok))
    lock['ok'] = bool(lock['violations'] == 0 and sched_ok and lock['min_lead_ms'] >= -1e-9
                      and lock['brain_sim_ms'] <= lock['world_sim_ms'] + 1e-6)
    qrec = body.qrec.numpy()[:, :k_stop + 1].copy()
    rec_np = [r[:j].cpu().numpy() for r in recs]
    meta = dict(n=n, T_max=T_max, k_stop=k_stop, body_build_s=build_s, wall_s=round(wall, 1),
                wall_per_sim_s=round(wall / max(k_stop / 1000.0, 1e-9), 2), coin_check_wall_s=round(coin_wall, 2),
                coin_check_calls=coin_chk.calls, lock=lock, brains=binfo, gpu_used_mb=JV.gpu_used_mb(),
                vram_peak_torch_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
                frames=dict(phi_deg=math.degrees(frames.phi), o_sim=frames.o_sim.tolist(), o_lvl=frames.o_lvl.tolist()),
                qadr=body.qadr, head_gid=body.head_gid, thorax_gid=body.thorax_gid, thorax_bid=body.thorax_bid,
                timestep=body.timestep, rest_vs_v2=rest_dev,
                steering=(dict(on=True, **{k_: steer_cal[k_] for k_ in ('slope_deg_s_per_unit', 'r2', 'tau_s', 'amax')})
                          if steer is not None else dict(on=False)))
    log(f'closed loop {tag}: {n} worlds, {k_stop} ms, wall {wall:.1f} s, lock {json.dumps(lock)}')
    for bc in brains:
        bc.run.close()
    del body, brains, recs
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    arrays = dict(H=H_all[:, :k_stop], TH=TH_all[:, :k_stop], RM=RM_all[:, :k_stop], drive=drive_all[:, :k_stop],
                  theta=theta_all[:, :k_stop], asym10=asym_log[:, :k_stop // 10 + 1], heading10=head_log[:, :k_stop // 10 + 1])
    return dict(meta=meta, game=game, frames=frames, qrec=qrec, recs=rec_np, rd=rd, arrays=arrays, rows=rows,
                sets=sets, inputs=inputs)


# ================================================================================================ contacts
def contacts(res, P):
    import multiprocessing as mp
    import contact_level as CL
    game, qrec, rows = res['game'], res['qrec'], res['rows']
    k_end = res['meta']['k_stop']
    qadr = res['meta']['qadr']
    t0 = time.time()
    CL.SHARED['qrec'] = qrec
    items = {}
    for w in range(len(rows)):
        for e in range(game.E):
            if game.e_k0[w, e] < 0:
                continue
            walk = float(game.t_arr[e] + game.t_after[e])
            cf = None
            js = [jj for jj in game.jumps[w] if jj['enemy'] == e]
            if js:
                vel = game.e_u[w, e][:2] * game.e_s[w, e]
                cf = dict(t_gf=float(js[0]['gf_ms']), vel_xy=vel.tolist(), horizon_ms=float(P['contact']['counterfactual_horizon_ms']))
            items.setdefault(float(game.R[e]), []).append(((w, 'e', e), w, 'enemy', dict(
                S0=game.e_S0[w, e], V=game.e_V[w, e], k0=int(game.e_k0[w, e]), walk_ms=walk, k_end=k_end, cf=cf)))
        for c in range(game.C):
            if game.c_k_place[w, c] < 0:
                continue
            kt = int(game.c_k_touch[w, c])
            ke = min(k_end, kt + 100) if kt >= 0 else k_end
            items.setdefault(float(game.cr[c]), []).append(((w, 'c', c), w, 'coin', dict(
                S=game.c_pos[w, c], k_place=int(game.c_k_place[w, c]), k_end=ke)))
    nproc = max(1, min(8, os.cpu_count() or 1))
    jobs = []
    for Rr, its in items.items():
        for i in range(nproc):
            part = its[i::nproc]
            if part:
                jobs.append((Rr, qadr, part))
    out = {}
    with mp.get_context('fork').Pool(nproc) as pool:
        for d in pool.imap_unordered(CL.worker, jobs):
            out.update(d)
    log(f'contacts: {len(out)} objects in {time.time() - t0:.1f} s ({nproc} processes)')
    return out


# ================================================================================================ per-run records
def jump_stats(onset_ms, k_end, TH, RM, H, z_rest):
    """test V2's jump_stats, limited to [onset, k_end): apex rise, landing, distance, upright index."""
    T = len(TH)
    k0 = int(min(max(onset_ms, 0), T - 1))
    k_end = int(min(max(k_end, k0 + 1), T))
    z = TH[:, 2]
    ka = k0 + int(np.argmax(z[k0:k_end]))
    land = None
    for k in range(ka, k_end):
        if z[k] < z_rest + 0.25:
            land = k
            break
    up = RM[:, 2, 2]
    d = dict(apex_rise_mm=float(z[ka] - z_rest), apex_ms_after_onset=float(ka - k0), landing_ms=land,
             airborne_ms=(float(land - k0) if land is not None else None),
             distance_mm=(float(np.linalg.norm(H[land, :2] - H[k0, :2])) if land is not None else None),
             upright_landing_50=(float(up[min(land + 50, T - 1)]) if land is not None else None),
             upright_window_end=float(up[k_end - 1]), min_upright_after=float(up[k0:k_end].min()))
    d['upright_ok'] = bool(d['upright_landing_50'] is not None and d['upright_landing_50'] > 0.8)
    return d


def spike_channels(res):
    """Exact spike times (ms) per readout channel (cells of a population merged per side), per world."""
    rd = res['rd']
    names = [f'{a}_{b}' for a, b, _ in rd]
    out = [dict() for _ in res['rows']]
    for bi, binfo in enumerate(res['meta']['brains']):
        rec = res['recs'][bi]
        st = JV.spike_times(rec, rec.shape[1], rec.shape[2])
        for (b, r_), ts in st.items():
            w = binfo['lo'] + b
            out[w].setdefault(names[r_], []).extend(ts)
    for d in out:
        for k in d:
            d[k] = sorted(d[k])
    return out


def per_run(res, cons, P):
    game, rows, A = res['game'], res['rows'], res['arrays']
    FV = v2frozen()
    z_rest = float(FV['thorax_rest_height_mm'])
    spikes = spike_channels(res)
    k_stop = res['meta']['k_stop']
    runs = []
    for w, rw in enumerate(rows):
        sp = spikes[w]
        ev = []
        en = []
        for e in range(game.E):
            k0 = int(game.e_k0[w, e])
            d = dict(id=f'e{e + 1}', side='R' if game.side[e] else 'L', triggered=k0 >= 0)
            if k0 < 0:
                en.append(d)
                continue
            c = cons.get((w, 'e', e), {})
            walk = float(game.t_arr[e] + game.t_after[e])
            gfs = sorted(sp.get('GF_L', []) + sp.get('GF_R', []))
            gin = [t for t in gfs if k0 <= t < k0 + walk]
            js = [jj for jj in game.jumps[w] if jj['enemy'] == e]
            tp = c.get('primary_ms')
            d.update(trigger_ms=k0, planned_contact_ms=k0 + float(game.t_arr[e]), hit=tp is not None,
                     contact_ms=tp, contact_geom=c.get('primary_geom'), contact_min_mm=c.get('primary_min_mm'),
                     any_part_ms=c.get('any_ms'), any_part_geom=c.get('any_geom'),
                     gf_spikes_in_walk=gin, gf_first_ms=(gin[0] if gin else None),
                     jumped=bool(js), jump_gf_ms=(js[0]['gf_ms'] if js else None),
                     jump_onset_ms=(js[0]['onset_ms'] if js else None),
                     counterfactual_contact_ms=c.get('counterfactual_ms'),
                     counterfactual_min_mm=c.get('counterfactual_min_mm'),
                     speed_est_mm_s=float(game.e_s[w, e]), dir_fallback=bool(game.e_dir_fallback[w, e]),
                     trigger_delayed=bool(game.e_trig_delayed[w, e]),
                     S0_level=res['frames'].to_level(game.e_S0[w, e]).tolist(),
                     aim_level=res['frames'].to_level(game.e_aim[w, e]).tolist(),
                     velocity_level=res['frames'].vec_to_level(game.e_V[w, e]).tolist())
            g1 = d['jump_gf_ms']
            if g1 is not None and tp is not None and g1 < tp:
                d['lead_ms'], d['lead_ref'] = round(tp - g1, 2), 'actual_contact'
            elif g1 is not None and tp is None and d['counterfactual_contact_ms'] is not None:
                d['lead_ms'], d['lead_ref'] = round(d['counterfactual_contact_ms'] - g1, 2), 'counterfactual_mesh_contact'
            else:
                d['lead_ms'], d['lead_ref'] = None, None
            d['lead_planned_ms'] = round(d['planned_contact_ms'] - g1, 2) if g1 is not None else None
            d['dodged'] = tp is None
            kk = int(min(max(math.floor(g1 - 0.5), 0), k_stop - 1)) if g1 is not None else None
            d['theta_at_gf_deg'] = float(np.degrees(A['theta'][w, kk, e])) if kk is not None else None
            opp = 'L' if game.side[e] else 'R'
            d['offside_loom_spikes_in_walk'] = int(sum(1 for nm in (f'LC4_{opp}', f'LPLC2_{opp}')
                                                       for t in sp.get(nm, []) if k0 <= t < k0 + walk))
            side = 'R' if game.side[e] else 'L'
            d['enemyside_loom_spikes_in_walk'] = int(sum(1 for nm in (f'LC4_{side}', f'LPLC2_{side}')
                                                         for t in sp.get(nm, []) if k0 <= t < k0 + walk))
            d['drive_input_per_cell'] = float(A['drive'][w, k0:int(min(k0 + walk, k_stop)), 1 if game.side[e] else 0].sum() * 1e-3)
            en.append(d)
        co = []
        mn9 = sp.get('MN9_L', [])
        for c in range(game.C):
            kt = int(game.c_k_touch[w, c])
            d = dict(id=f'c{c + 1}', placed_ms=int(game.c_k_place[w, c]), y_level_mm=(None if np.isnan(game.c_ylvl[w, c]) else
                                                                                   float(game.c_ylvl[w, c])),
                     placed_late=bool(game.c_late[w, c]), touched=kt >= 0, touch_ms=(kt if kt >= 0 else None))
            cc = cons.get((w, 'c', c), {})
            d.update(touch_refined_ms=cc.get('touch_ms'), touch_geom=cc.get('geom'), min_dist_mm=cc.get('min_mm'))
            if kt >= 0:
                a, b = kt + 1, kt + 1 + int(game.sugar_ms)
                d['mn9_l_spikes_sugar_on'] = int(sum(1 for t in mn9 if a <= t < b))
                d['mn9_l_spikes_100ms_after'] = int(sum(1 for t in mn9 if b <= t < b + 100))
                f1 = [t for t in mn9 if t >= a]
                d['mn9_l_first_spike_latency_ms'] = round(f1[0] - kt, 2) if f1 and f1[0] < b + 100 else None
                d['mn9_l_rate_hz'] = round(d['mn9_l_spikes_sugar_on'] / (game.sugar_ms / 1000.0), 2)
                d['gf_spikes_sugar_on'] = int(sum(1 for t in sp.get('GF_L', []) + sp.get('GF_R', []) if a <= t < b))
            co.append(d)
        jumps = []
        for i, jj in enumerate(game.jumps[w]):
            nxt = game.jumps[w][i + 1]['onset_ms'] if i + 1 < len(game.jumps[w]) else k_stop
            st = jump_stats(jj['onset_ms'], nxt, A['TH'][w], A['RM'][w], A['H'][w], z_rest)
            st.update(jj)
            jumps.append(st)
        fk = int(game.finish_k[w])
        HL = res['frames'].to_level(A['H'][w].astype(np.float64))
        runs.append(dict(world=w, wiring=rw['wiring'], walk_seed=rw['walk_seed'],
                         finish_ms=(fk if fk >= 0 else None), finished=fk >= 0,
                         enemies=en, coins=co, jumps=jumps, gf_log=game.gf_log[w], events=game.events[w],
                         n_spikes={k: len(v) for k, v in sp.items()},
                         head_y_level_range_mm=[float(HL[:, 1].min()), float(HL[:, 1].max())],
                         upright_min=float(A['RM'][w, :, 2, 2].min()), upright_end=float(A['RM'][w, -1, 2, 2])))
    return runs, spikes


def summarise(runs):
    out = {}
    for wiring in ('real', 'scrambled'):
        X = [r for r in runs if r['wiring'] == wiring]
        if not X:
            continue
        E = [e for r in X for e in r['enemies'] if e.get('triggered')]
        C = [c for r in X for c in r['coins']]
        Jm = [j for r in X for j in r['jumps']]
        leads = [e['lead_ms'] for e in E if e.get('lead_ms') is not None]
        out[wiring] = dict(
            runs=len(X), finished=sum(r['finished'] for r in X),
            finish_s=L.msd([r['finish_ms'] / 1000.0 for r in X if r['finished']]),
            enemies_triggered=len(E), dodged=sum(e['dodged'] for e in E), hits=sum(e['hit'] for e in E),
            dodged_frac=L.frac(sum(e['dodged'] for e in E), len(E)),
            jumps=len(Jm), jumped_enemies=sum(e['jumped'] for e in E),
            jumped_but_hit=sum(1 for e in E if e['jumped'] and e['hit']),
            lead_ms=L.msd(leads), lead_ms_q=([float(np.percentile(leads, q)) for q in (25, 50, 75)] if leads else None),
            lead_by_enemy={eid: L.msd([e['lead_ms'] for e in E if e['id'] == eid and e.get('lead_ms') is not None])
                           for eid in ('e1', 'e2', 'e3')},
            hits_by_enemy={eid: sum(1 for e in E if e['id'] == eid and e['hit']) for eid in ('e1', 'e2', 'e3')},
            coins_placed=sum(c['placed_ms'] >= 0 for c in C), coins_eaten=sum(c['touched'] for c in C),
            mn9_spikes_per_coin=L.msd([c['mn9_l_spikes_sugar_on'] for c in C if c['touched']]),
            mn9_fired_coins=sum(1 for c in C if c['touched'] and c['mn9_l_spikes_sugar_on'] > 0),
            mn9_latency_ms=L.msd([c['mn9_l_first_spike_latency_ms'] for c in C if c['touched'] and
                                  c.get('mn9_l_first_spike_latency_ms') is not None]),
            landings_upright=sum(1 for j in Jm if j['upright_ok']), jump_apex_mm=L.msd([j['apex_rise_mm'] for j in Jm]),
            jump_distance_mm=L.msd([j['distance_mm'] for j in Jm if j['distance_mm'] is not None]),
            no_enemy_jumps=sum(1 for j in Jm if j['no_enemy']),
            gf_spikes_ignored=sum(1 for r in X for gl in r['gf_log'] if gl['action'].startswith('ignored')),
            offside_loom_spikes=L.msd([e['offside_loom_spikes_in_walk'] for e in E]),
            upright_min=float(min(r['upright_min'] for r in X)))
    return out


def save_arrays(res, tag):
    A = res['arrays']
    np.save(f'{SCR}/qrec_{tag}.npy', res['qrec'])
    np.savez(f'{SCR}/arrays_{tag}.npz', **A)
    np.savez(f'{SCR}/recs_{tag}.npz', **{f'b{i}': r for i, r in enumerate(res['recs'])})
    st = res['game'].state_dict()
    np.savez(f'{SCR}/game_{tag}.npz', **st)
    json.dump(dict(meta=res['meta'], rows=res['rows'], rd=res['rd'], jumps=res['game'].jumps,
                   gf_log=res['game'].gf_log, events=res['game'].events), open(f'{SCR}/run_{tag}.json', 'w'),
              default=JV.jdef)


def compact_all(res, runs, tag, path):
    """All runs, compact (verifier input): head/thorax centres (level frame) every 1 ms, drive, theta, events."""
    A, F = res['arrays'], res['frames']
    np.savez_compressed(path, head_level=F.to_level(A['H'].astype(np.float64)).astype(np.float32),
                        thorax_level=F.to_level(A['TH'].astype(np.float64)).astype(np.float32),
                        upright=A['RM'][:, :, 2, 2].astype(np.float32), drive=A['drive'], theta=A['theta'],
                        asym10=A['asym10'], heading10=A['heading10'],
                        walk_seeds=np.array([r['walk_seed'] for r in res['rows']]),
                        wiring=np.array([r['wiring'] for r in res['rows']]))


def run_stage(tag):
    P = plan()
    rows = build_rows(P, tag)
    T_max = int(P['smoke'].get('T_ms_A1', P['smoke']['T_ms']) if tag == 'smoke' else P['runs']['T_max_ms'])
    res = run_level(P, rows, T_max, tag)
    cons = contacts(res, P)
    runs, spikes = per_run(res, cons, P)
    S = summarise(runs)
    od = f'{L1}/smoke' if tag == 'smoke' else L1
    os.makedirs(od, exist_ok=True)
    dump(dict(meta=res['meta'], summary=S, created_utc=utc()), f'{od}/summary_raw.json')
    dump(dict(runs=runs, spikes=[{k: v for k, v in s.items()} for s in spikes]), f'{od}/per_run.json')
    compact_all(res, runs, tag, f'{od}/all_runs_compact.npz')
    save_arrays(res, tag)
    R.setdefault('stages', {})[tag] = dict(meta=res['meta'], summary=S)
    save()
    log(f'{tag} summary', json.dumps(S)[:3000])
    return res, runs, spikes


def s_smoke():
    res, runs, spikes = run_stage('smoke')
    export_runs(res, runs, spikes, [r['walk_seed'] for r in res['rows']], f'{L1}/smoke', 'smoke')


def s_main():
    run_stage('main')


def load_res(tag):
    J = json.load(open(f'{SCR}/run_{tag}.json'))
    z = np.load(f'{SCR}/game_{tag}.npz')
    P = plan()
    FV = v2frozen()
    G = P['level_game']
    meta = J['meta']
    frames = LS.Frames(FV['track_axis'], meta['frames']['o_sim'], meta['frames']['o_lvl'])
    game = LS.LevelGame(G, frames, meta['n'], FV['head_rbound'], 1)
    for k in z.files:
        setattr(game, k, z[k])
    game.jumps, game.gf_log, game.events = J['jumps'], J['gf_log'], J['events']
    A = dict(np.load(f'{SCR}/arrays_{tag}.npz'))
    rz = np.load(f'{SCR}/recs_{tag}.npz')
    recs = [rz[f'b{i}'] for i in range(len(rz.files))]
    return dict(meta=meta, game=game, frames=frames, qrec=np.load(f'{SCR}/qrec_{tag}.npy', mmap_mode='r'), recs=recs,
                rd=[tuple(x) for x in J['rd']], arrays=A, rows=J['rows'])


def s_export():
    P = plan()
    res = load_res('main')
    pr = json.load(open(f'{L1}/per_run.json'))
    runs, spikes = pr['runs'], pr['spikes']
    export_runs(res, runs, spikes, [int(s) for s in P['clip_rule']['seeds']], L1, 'main')


def export_runs(res, runs, spikes, seeds, od, tag):
    import export_l1 as EX
    import preview_l1 as PV
    import vbody as VB
    P = plan()
    FV = v2frozen()
    eyes = JV.EyeCtx(P)
    d_local = np.load(f'{OUT}/eye_dirs_local_v2.npz')['d_local']
    info = {}
    for seed in seeds:
        w = [i for i, r in enumerate(res['rows']) if r['walk_seed'] == seed][0]
        run = runs[w]
        t0 = time.time()
        rec, lvl, meta = EX.build(P, FV, res, run, spikes[w], w, eyes, d_local, VB.make_world, log)
        base = f"rec_seed{seed}_{run['wiring']}"
        paths = EX.write(rec, lvl, od, base, f"level_run1_seed{seed}.json", P)
        mp4 = f'{od}/preview_seed{seed}_{run["wiring"]}.mp4'
        pv = PV.render(VB.make_world, res, run, w, P, mp4, log)
        info[base] = dict(world=w, files=paths, preview=pv, meta=meta, s=round(time.time() - t0, 1))
        R.setdefault('export', {})[f'{tag}_{base}'] = info[base]
        save()
        log('export', base, json.dumps(info[base])[:1500])
    return info


STAGES = dict(install=JV.s_install, specs=s_specs1, data=JV.s_data, graph=JV.s_graph, check=s_check, smoke=s_smoke,
              main=s_main, export=s_export, steer_cal=s_steer_cal)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', required=True)
    ap.add_argument('--run-id', required=True)
    a = ap.parse_args()
    t_start = time.time()
    errors = {}
    if os.path.exists(RES):
        R.update(json.load(open(RES)))
    if os.path.exists(JV.RES):
        JV.R.update(json.load(open(JV.RES)))
    md5s = {f: L.md5(f'{WORK}/{f}') for f in NEW_SCRIPTS + REUSED if os.path.exists(f'{WORK}/{f}')}
    R.setdefault('runs', {})[a.run_id] = dict(stages=a.stages, code_md5=md5s, started_utc=utc())
    save()
    for st in a.stages.split(','):
        t0 = time.time()
        log(f'== stage {st} ({a.run_id})')
        try:
            STAGES[st]()
            R['runs'][a.run_id].setdefault('stage_s', {})[st] = round(time.time() - t0, 1)
        except Exception:  # noqa: BLE001
            tb = clean(traceback.format_exc())
            errors[st] = tb[-3000:]
            log(f'stage {st} FAILED:\n{tb[-3000:]}')
            R['runs'][a.run_id].setdefault('errors', {})[st] = tb[-3000:]
            save()
            break
        save()
    R['runs'][a.run_id]['ended_utc'] = utc()
    R['runs'][a.run_id]['total_s'] = round(time.time() - t_start, 1)
    save()
    with open(f'{L1}/run_{a.run_id}.done', 'w') as f:
        f.write(json.dumps(dict(run_id=a.run_id, ok=not errors, failed=list(errors), total_s=round(time.time() - t_start, 1))))
