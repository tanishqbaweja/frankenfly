"""Level run L2: the MaleCNS v1.0 brain (sim.py, plain model, scale 0.6) in a NeuroMechFly body (FlyGym 2.1.0) plays
level run 1's platformer level, but the fly WALKS ONLY WHEN ITS OWN LOCOMOTION NEURONS SAY SO (test W2's mapping),
with its eyes on (test W2's optics + motion detector into T4/T5). Runs ON the Colab runtime (T4):

    python -u /content/work/job_l2.py --stages install,specs,data,graph,check,selftest,smoke --run-id r02

Built by copying level run 1's job_l1.py (closed loop, contacts, per-run records, export) and test W2's job_w2.py
(optics, motion detector, mapping, command-driven body). Reused UNCHANGED (md5s asserted in `specs`): level_sim.py,
contact_level.py, steer_l1.py, export_l1.py, preview_l1.py (run 1); mapping_w2.py, vbody_w2.py, veyes_w2.py (W2);
job_v.py, vbody.py, vbody2.py, contact_v2.py, veyes.py, sim.py, mcns_lib.py, job_part1.py, eyes2.py, motion.py,
job_motion.py (tests V/V2). New: job_l2.py, level_l2.py, export_l2.py, preview_l2.py.

Stages:
  install, specs, data, graph   test V's (job_v.s_*), plus md5 checks of every script and input against run_plan.json
  check     NO simulation: input sets (T4/T5 from the eye model; LC4 + LPLC2 per side; test T's sugar sets), read-outs
            (W2's 35 cells + run 1's populations), the degree shuffle (rng 99301, hash asserted), static facts
  selftest  NO brain, NO physics: chunk weights, drift schedule, our optics (torch vs numpy, with enemy spheres), the
            input assembly, the mapping rule
  smoke     code check: 4 worlds (arm A/B x real/scrambled), 6 s, the whole pipeline (loop, contacts, per-run records,
            recordings, previews) into l2/smoke/ plus automatic code checks; never used for any setting or result
  main      the 64 runs in one physics batch until every fly passed the flagpole or 40 s; raw arrays saved first; then
            contacts, per-run records, summaries, compact arrays of every run, and the four clip recordings
  previews  low-res raw MuJoCo previews of the four clip runs
  post      (recovery only, by a dated amendment) redo everything after the loop from the saved arrays
Writes /content/out/l2/*; prints ASCII only; no at-signs.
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
L2 = f'{OUT}/l2'
sys.path.insert(0, WORK)
for _d in (OUT, SCR, L2):
    os.makedirs(_d, exist_ok=True)

import numpy as np  # noqa: E402

import job_v as JV  # noqa: E402
import level_l2 as LL  # noqa: E402
import level_sim as LS  # noqa: E402
import mapping_w2 as MW  # noqa: E402
import mcns_lib as L  # noqa: E402

JV.RES = f'{L2}/jv_results.json'
JV._LOGF.append(open(f'{L2}/job_l2_log.txt', 'a'))
log, clean, utc, dump = JV.log, JV.clean, JV.utc, JV.dump
DEV = JV.DEV
PLAN = f'{OUT}/prereg.json'                     # = run_plan.json, uploaded under the name test V's helpers read
RES = f'{L2}/results_l2.json'
R = {}
CHUNK_MS = 1.8
NEW_SCRIPTS = ('job_l2.py', 'level_l2.py', 'export_l2.py', 'preview_l2.py')
REUSED = ('level_sim.py', 'contact_level.py', 'steer_l1.py', 'export_l1.py', 'preview_l1.py', 'mapping_w2.py',
          'vbody_w2.py', 'veyes_w2.py', 'job_v.py', 'vbody.py', 'vbody2.py', 'contact_v2.py', 'veyes.py', 'sim.py',
          'mcns_lib.py', 'job_part1.py', 'eyes2.py', 'motion.py', 'job_motion.py')
INPUTS = ('frozen_v2.json', 'eye_dirs_local_v2.npz', 'frozen_w2.json', 'eye_dirs_local_w2.npz', 'steer_cal.json',
          'level_run1.json')
EXTRA_READ = ('MN9',)
_G = {}


def save():
    dump(R, RES)


def plan():
    return json.load(open(PLAN))


def v2frozen():
    return json.load(open(f'{OUT}/frozen_v2.json'))


def w2frozen():
    return json.load(open(f'{OUT}/frozen_w2.json'))


def sync(torch):
    if DEV == 'cuda':
        torch.cuda.synchronize()


def r4(x):
    return [round(float(v), 4) for v in np.asarray(x).ravel()]


# ================================================================================================ setup stages
def s_specs2():
    JV.s_specs()
    P = plan()
    d = dict(new_md5={f: L.md5(f'{WORK}/{f}') for f in NEW_SCRIPTS},
             reused_md5={f: L.md5(f'{WORK}/{f}') for f in REUSED},
             inputs_md5={f: L.md5(f'{OUT}/{f}') for f in INPUTS}, plan_md5=L.md5(PLAN))
    bad = [f for f, m in d['new_md5'].items() if m != P['code_md5'][f]]
    bad += [f for f, m in d['reused_md5'].items() if m != P['reuse_scripts_md5'][f]['md5']]
    bad += [f for f, m in d['inputs_md5'].items() if m != P['inputs_md5'][f]['md5']]
    R['specs'] = d
    save()
    log('specs l2', json.dumps(d))
    assert not bad, f'md5 differs from run_plan.json: {bad}'
    FW = w2frozen()
    assert L.md5(f'{OUT}/eye_dirs_local_w2.npz') == FW['eye_dirs_local_md5'], 'eye_dirs_local_w2.npz differs from W2'


def resolve(N, types, side):
    ty = N['type'].astype(str).to_numpy()
    sd = N['side'].astype(str).to_numpy()
    return [int(i) for i in np.flatnonzero(np.isin(ty, list(types)) & (sd == side))]


def context(P, Pop, N, eyes):
    """Input list (T4/T5 from the eye model, then the level's inputs), read-outs and the mapping's columns, each checked
    against the plan (asserts are fatal)."""
    if 'X' in _G:
        return _G['X']
    pp = Pop['pops']
    sets = dict(loom_L=sorted(pp['LC4']['by_side']['L']['idx'] + pp['LPLC2']['by_side']['L']['idx']),
                loom_R=sorted(pp['LC4']['by_side']['R']['idx'] + pp['LPLC2']['by_side']['R']['idx']))
    T = P['taste_sets']
    for nm in ('sugar_L', 'sugar_R'):
        ix = resolve(N, T[nm]['types'], T[nm]['side'])
        assert ix == sorted(T[nm]['idx']), f'{nm} differs from test T'
        sets[nm] = ix
    lvl = [i for v in sets.values() for i in v]
    assert len(lvl) == len(set(lvl)), 'level input sets overlap'
    lvl = sorted(lvl)
    grp = {}
    for i in sets['loom_L']:
        grp[i] = 0
    for i in sets['loom_R']:
        grp[i] = 1
    for i in sets['sugar_L'] + sets['sugar_R']:
        grp[i] = 2
    eye_in = np.asarray(eyes.inputs, np.int64)
    inputs = np.concatenate([eye_in, np.asarray(lvl, np.int64)])
    assert len(np.unique(inputs)) == len(inputs), 'eye inputs overlap the level inputs'
    BI = P['brain']['inputs_expected']
    assert len(eye_in) == int(BI['t4t5']) and len(lvl) == int(BI['level']), 'input counts differ from the plan'
    # read-outs: GF L/R first, then test W2's recorded cells (exact idx, re-resolved by type/side/k), then run 1's
    ty = N['type'].astype(str).to_numpy()
    sd = N['side'].astype(str).to_numpy()
    W = P['walking']['recorded_w2']
    byname = {c['name']: c for c in W}
    for c in W:
        ix = np.flatnonzero((ty == c['type']) & (sd == c['side']))
        k = int(c['k'])
        assert len(ix) > k and int(ix[k]) == int(c['idx']), f'recorded cell {c["name"]}: idx differs from W2'
    rd = [('GF', byname[nm]['side'], int(byname[nm]['idx'])) for nm in ('GF_L', 'GF_R')]
    for c in W:
        if c['name'] in ('GF_L', 'GF_R'):
            continue
        a, b = c['name'].rsplit('_', 1)
        rd.append((a, b, int(c['idx'])))
    have = set(i for _, _, i in rd)
    run1 = JV.readout_list(Pop)
    for name in EXTRA_READ:
        for s_ in ('L', 'R'):
            for i in pp[name]['by_side'].get(s_, {}).get('idx', []):
                run1.append((name, s_, int(i)))
    for a, b, i in run1:
        if i not in have:
            rd.append((a, b, int(i)))
            have.add(i)
    for grp_name in ('GF', 'MDN', 'DNg100', 'P9', 'DNa01', 'DNa02', 'MN9'):
        for s_ in ('L', 'R'):
            want = sorted(pp[grp_name]['by_side'].get(s_, {}).get('idx', []))
            got = sorted(i for a, b, i in rd if a == grp_name and b.startswith(s_))
            assert want == got, f'{grp_name}_{s_}: populations.json {want} vs read-outs {got}'
    names = [f'{a}_{b}' for a, b, _ in rd]
    col = {}
    for i, nm in enumerate(names):
        col.setdefault(nm, i)
    MP = P['walking']['mapping']
    fcols = [col[c] for c in MP['F_cells']]
    bcols = [col[c] for c in MP['B_cells']]
    scols = [col[c] for c in MP['S_cells']]
    for c in MP['F_cells'] + MP['B_cells'] + MP['S_cells']:
        assert names.count(c) == 1, f'mapping cell {c} is not unique in the read-outs'
    sel = [0, 1] + fcols + bcols + scols
    o = 2
    map_cols = dict(F=list(range(o, o + len(fcols))), B=list(range(o + len(fcols), o + len(fcols) + len(bcols))),
                    S=list(range(o + len(fcols) + len(bcols), len(sel))))
    X = dict(sets=sets, lvl=lvl, grp=np.array([grp[i] for i in lvl], np.int64), inputs=inputs, n_eye=int(len(eye_in)),
             rd=rd, read_idx=[i for _, _, i in rd], names=names, sel=sel, map_cols=map_cols)
    _G['X'] = X
    return X


def s_check():
    import job_part1 as J
    P = plan()
    g, N = J.graph()
    Pop = J.pops_load()
    eyes = JV.EyeCtx(P)
    X = context(P, Pop, N, eyes)
    out = dict(inputs=dict(n=int(len(X['inputs'])), t4t5=X['n_eye'], level={k: len(v) for k, v in X['sets'].items()}),
               readouts=dict(n=len(X['rd']), channels=sorted(set(X['names']))), mapping_sel=X['sel'])
    SW = P['runs']['scrambled_wiring']
    t0 = time.time()
    gd = L.shuffled(g, int(SW['degree_shuffle_rng']))
    pre = np.asarray(g['pre'], np.int64)
    post = np.asarray(g['post'], np.int64)
    pdd = np.asarray(gd['post'], np.int64)
    out['degree_shuffle'] = dict(rng=int(SW['degree_shuffle_rng']), hash=gd['hash'],
                                 hash_equals_run1=gd['hash'] == SW['graph_hash'],
                                 post_changed_frac=round(float((pdd != post).mean()), 6),
                                 indegree_preserved=bool(np.array_equal(np.bincount(pdd, minlength=g['n']),
                                                                       np.bincount(post, minlength=g['n']))),
                                 build_s=round(time.time() - t0, 1))
    cnt = np.asarray(g['cnt'], np.float64)
    tgt = {nm: X['read_idx'][X['names'].index(nm)] for nm in ('GF_L', 'GF_R', 'DNg100_L', 'DNg100_R', 'MN9_L')}
    facts = {}
    for lab, pst in (('real', post), ('scrambled', pdd)):
        f = {}
        for s_in, ix in (('t4t5', X['inputs'][:X['n_eye']]), ('loom_L', X['sets']['loom_L']), ('loom_R', X['sets']['loom_R']),
                         ('sugar', X['sets']['sugar_L'] + X['sets']['sugar_R'])):
            src = np.zeros(g['n'], bool)
            src[np.asarray(ix, np.int64)] = True
            m = src[pre]
            direct = np.bincount(pst[m], weights=cnt[m], minlength=g['n'])
            f[f'{s_in}_direct'] = {nm: int(direct[i]) for nm, i in tgt.items()}
        facts[lab] = f
    out['direct_signed_synapses'] = facts
    R['check'] = out
    save()
    log('check', json.dumps(out)[:3000])
    assert out['degree_shuffle']['hash_equals_run1'], 'the degree shuffle differs from level run 1'


# ================================================================================================ selftest (no brain)
def s_selftest():
    import torch
    import eyes2 as E2
    import veyes_w2 as VW
    P = plan()
    FW = w2frozen()
    out = {}
    # 1. chunk weights = eyes2.chunk_matrix (small T)
    Tt = 3600
    nch = int(math.floor(Tt / CHUNK_MS + 1e-9))
    W = E2.chunk_matrix(Tt, CHUNK_MS, nch)
    sc = LL.SparseChunks(Tt, CHUNK_MS, nch)
    bad = 0
    for j in range(nch):
        ks = np.flatnonzero(W[j] > 0)
        if list(ks) != sc.rows[j][0] or not np.array_equal(W[j][ks], np.asarray(sc.rows[j][1])):
            bad += 1
    out['chunk_rows_mismatch'] = bad
    # 2. drift schedule
    SD = P['stimulus']
    ts = np.arange(0.0, 40000.0, 0.5)
    wa = LL.drift_windows('A', 40000, SD)
    wb = LL.drift_windows('B', 40000, SD)
    da = float(np.abs(LL.band_shift(ts, wa, SD['speed_deg_s']) - VW.band_shift_deg(ts, 500.0, 1500.0, 100.0)).max())
    out['drift'] = dict(armA_windows=wa, armB_windows=wb, armA_vs_W2_max_abs_deg=da,
                        armB_shift_at=[float(x) for x in LL.band_shift([400, 1000, 1500, 5000, 6000, 39999], wb,
                                                                       SD['speed_deg_s'])])
    # 3. optics: torch vs numpy, without and with enemy spheres
    eyes = JV.EyeCtx(P)
    d_local = np.load(f'{OUT}/eye_dirs_local_w2.npz')['d_local']
    GT = P['optics']['ground_texture']
    waves = VW.ground_waves(int(GT['seed']), int(GT['n_waves']), tuple(GT['lambda_mm']), float(GT['lum_sd']))
    az = float(FW['az_track_deg'])
    scene = VW.SceneOptics(torch, d_local, DEV, az, fwhm_deg=eyes.fwhm, sky=eyes.sky, waves=waves)
    rng = np.random.default_rng(int(P['selftest']['seed']))
    diffs, diffs_sph = [], []
    for i in range(6):
        yaw = math.radians(float(rng.uniform(-30, 30)))
        pit = math.radians(float(rng.uniform(-8, 8)))
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
        Ry = np.array([[math.cos(pit), 0, math.sin(pit)], [0, 1.0, 0], [-math.sin(pit), 0, math.cos(pit)]])
        Rm = np.dot(Rz, Ry)
        Pk = np.array([float(rng.uniform(0, 120)), float(rng.uniform(-20, 20)), float(rng.uniform(0.9, 1.2))])
        shv = [0.0, 37.0, 100.0, 250.0, 333.3, 800.0][i]
        S1 = Pk + np.array([20.0, 8.0, 6.0 - Pk[2]])
        S2 = Pk + np.array([-15.0, -12.0, 6.0 - Pk[2]])
        Rt = torch.as_tensor(Rm[None], dtype=torch.float32, device=DEV)
        Pt = torch.as_tensor(Pk[None], dtype=torch.float32, device=DEV)
        sh = torch.tensor([shv], dtype=torch.float32, device=DEV)
        Lt = scene.luminance(Rt, Pt, sh)[0].cpu().numpy()
        Ln = VW.scene_np(np.dot(d_local, Rm.T), Pk, az, shv, waves, fwhm=eyes.fwhm, sky=eyes.sky)
        diffs.append(round(float(np.abs(Lt - Ln).max()), 6))
        # two spheres, composed as in the loop (each multiplies by 1 - coverage), vs numpy
        Lc = optics_bin(torch, scene, Rt, Pt, sh, [np.asarray(S1)[None], np.asarray(S2)[None]], [6.0, 6.0],
                        [np.array([True]), np.array([True])])[0].cpu().numpy()
        s = eyes.fwhm * VW.FWHM_TO_SIGMA
        Dw = np.dot(d_local, Rm.T)
        Ln2 = Ln.copy()
        for S_ in (S1, S2):
            V_ = S_ - Pk
            dist = float(np.linalg.norm(V_))
            rho = math.degrees(math.asin(min(6.0 / dist, 1.0)))
            ang = np.degrees(np.arccos(np.clip(np.dot(Dw, V_ / dist), -1.0, 1.0)))
            Ln2 = Ln2 * (1.0 - VW.disc_cov_np(ang, rho, s))
        diffs_sph.append(round(float(np.abs(Lc - Ln2).max()), 6))
        # single sphere through W2's own call must equal our composition with one sphere
        if i == 0:
            Lw = scene.luminance(Rt, Pt, sh, sph=(torch.as_tensor(S1[None], dtype=torch.float32, device=DEV),
                                                  torch.tensor([6.0], device=DEV), torch.tensor([True], device=DEV)))
            Lo = optics_bin(torch, scene, Rt, Pt, sh, [np.asarray(S1)[None]], [6.0], [np.array([True])])
            out['w2_single_sphere_vs_ours_max_abs'] = float((Lw - Lo).abs().max().cpu())
    out['optics_torch_vs_numpy_max_abs'] = diffs
    out['optics_two_spheres_torch_vs_numpy_max_abs'] = diffs_sph
    tol = float(P['selftest']['optics_tol'])
    # 4. input assembly: eye part = rc[:, cell_col, cell_ch], level part = drive[:, group]
    import job_part1 as J
    g, N = J.graph()
    Pop = J.pops_load()
    X = context(P, Pop, N, eyes)
    rc = torch.arange(2 * eyes.C * 8, dtype=torch.float64, device=DEV).view(2, eyes.C, 8)
    drv = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=DEV)
    rin = assemble_inputs(torch, rc, drv, torch.as_tensor(eyes.cell_col, device=DEV),
                          torch.as_tensor(eyes.cell_ch, device=DEV), torch.as_tensor(X['grp'], device=DEV), 0, 2)
    ok_in = bool(rin.shape[1] == len(X['inputs'])
                 and torch.equal(rin[:, :X['n_eye']], rc[:, torch.as_tensor(eyes.cell_col, device=DEV),
                                                       torch.as_tensor(eyes.cell_ch, device=DEV)].float())
                 and torch.equal(rin[:, X['n_eye']:], drv[:, torch.as_tensor(X['grp'], device=DEV)]))
    out['input_assembly_ok'] = ok_in
    # 5. the mapping rule (W2's decide) on fixed vectors
    thr = P['walking']['mapping']['thresholds']
    mode, frac = MW.decide([0, 10, 50, 0, 0], [0, 0, 60, 40, 0], [0, 0, 0, 0, 60], thr)
    out['decide'] = dict(mode=mode.tolist(), frac=[round(float(x), 4) for x in frac])
    out['ok'] = bool(bad == 0 and da < 1e-9 and max(diffs) < tol and max(diffs_sph) < tol and ok_in
                     and out['w2_single_sphere_vs_ours_max_abs'] < 1e-5
                     and out['decide']['mode'] == [0, 1, -1, -1, 0])
    R['selftest'] = out
    save()
    log('selftest', json.dumps(out)[:3000])
    assert out['ok'], 'selftest failed'


# ================================================================================================ helpers in the loop
def optics_bin(torch, scene, Rt, Pt, sh, S_list, r_list, act_list):
    """Our scene optics for one bin (test W2's veyes_w2.SceneOptics, unchanged) with every walking enemy as a dark
    sphere: L = W2's luminance without a sphere, then for each enemy L *= 1 - test V's sphere coverage (W2's own
    formula for its one ball, applied once per enemy). S_list[e] [B, 3] (sim, mm), act_list[e] [B] bool (numpy)."""
    Lk = scene.luminance(Rt, Pt, sh)
    if not any(bool(np.any(a)) for a in act_list):
        return Lk
    Dw = scene.world_dirs(Rt).to(torch.float32)
    B = Rt.shape[0]
    for S, r, act in zip(S_list, r_list, act_list):
        if not bool(np.any(act)):
            continue
        St = torch.as_tensor(np.asarray(S, np.float32), device=Rt.device)
        rr = torch.full((B,), float(r), dtype=torch.float32, device=Rt.device)
        at = torch.as_tensor(np.asarray(act, bool), device=Rt.device)
        Lk = Lk * (1.0 - scene.base.sphere_cov(Dw, Pt, St, rr, at).to(Lk.dtype))
    return Lk


def assemble_inputs(torch, rc_eye, rct_lvl, cc, ch, gidx, lo, hi):
    """Brain input rates for worlds [lo, hi): the T4/T5 cells' rates from our motion detector (W2: rc[:, cell_col,
    cell_ch]) followed by the level inputs (run 1: drive[:, group])."""
    return torch.cat([rc_eye[lo:hi][:, cc, ch].float(), rct_lvl[lo:hi][:, gidx].float()], 1)


def steer_setup(P, frames, n):
    import steer_l1 as ST
    cal = json.load(open(f'{OUT}/steer_cal.json'))
    assert cal['use'], 'level run 1 used its heading hold'
    return ST.Steer(cal, frames, n), cal


def build_rows(P, which):
    rows = []
    if which == 'smoke':
        S = P['smoke']
        for (arm, wiring), seed in zip(S['rows'], S['walk_seeds']):
            rows.append(dict(arm=arm, wiring=wiring, walk_seed=int(seed)))
    else:
        for wiring in ('real', 'scrambled'):
            for arm in ('A', 'B'):
                for seed in P['runs']['walk_seeds'][f'{arm}_{wiring}']:
                    rows.append(dict(arm=arm, wiring=wiring, walk_seed=int(seed)))
    for w, r in enumerate(rows):
        r['world'] = w
    return rows


# ================================================================================================ the closed loop
def run_level2(P, rows, T_max, tag, eye_worlds):
    """Physics + our level code + our optics and motion detector + the brain + our mapping, in lockstep (level run 1's
    loop with test W2's eyes and command-driven walking program)."""
    import torch
    import warp as wp
    import contact_level as CL
    import job_part1 as J
    import vbody as VB
    import vbody_w2 as VBW
    import veyes as V
    import veyes_w2 as VW
    J.torch_setup()
    torch.backends.cuda.matmul.allow_tf32 = False
    FV, FW = v2frozen(), w2frozen()
    G = P['level_game']
    n = len(rows)
    seeds = [r['walk_seed'] for r in rows]
    g, N = J.graph()
    Pop = J.pops_load()
    eyes = JV.EyeCtx(P)
    X = context(P, Pop, N, eyes)
    scale = float(P['reuse']['weight_scale'])
    SW = P['runs']['scrambled_wiring']
    brains, binfo = [], []
    tb0 = time.time()
    for wiring in ('real', 'scrambled'):
        ws = [i for i, r in enumerate(rows) if r['wiring'] == wiring]
        if not ws:
            continue
        lo, hi = min(ws), max(ws) + 1
        assert ws == list(range(lo, hi))
        if wiring == 'real':
            gg = dict(g, label='real')
        else:
            gg = L.shuffled(g, int(SW['degree_shuffle_rng']))
            assert gg['hash'] == SW['graph_hash'], 'scrambled wiring differs from level run 1'
        seed = int(P['smoke']['brain_seeds'][wiring] if tag == 'smoke' else P['runs']['brain_seeds'][wiring])
        bc = JV.BrainCtx(torch, gg, lo, hi, scale, X['inputs'], X['read_idx'], gg.get('label', wiring), gg.get('hash'))
        bc.seed, bc.wiring = seed, wiring
        brains.append(bc)
        binfo.append(dict(wiring=wiring, lo=lo, hi=hi, seed=seed, graph_hash=gg.get('hash'), n_inputs=int(len(X['inputs']))))
        del gg
    brain_build_s = round(time.time() - tb0, 1)
    gidx = torch.as_tensor(X['grp'], device=DEV)
    selc = torch.as_tensor(np.asarray(X['sel'], np.int64), device=DEV)
    t0 = time.time()
    body = VBW.BodyW2(n, max_ms=T_max, noise_sigma=P['body']['cpg_noise_sigma'], record_qpos=True, log=log)
    build_s = round(time.time() - t0, 1)
    tv = body.torch_views(torch)
    body.start(seeds)
    wp.synchronize_device()
    th_rest = tv['geom_xpos'][0, body.thorax_gid].cpu().numpy().astype(np.float64)
    R0 = tv['xmat'][0, body.thorax_bid].cpu().numpy().astype(np.float64)
    rest_dev = dict(thorax_rest_mm=float(np.abs(th_rest - np.array(FV['thorax_rest'])).max()),
                    up_local=float(np.abs(R0[2, :] - np.array(FV['assist']['up_local'])).max()),
                    R0_vs_W2=float(np.abs(R0 - np.array(FW['R0'])).max()))
    log(f'{tag}: rest pose vs V2/W2 {json.dumps(rest_dev)}')
    assert rest_dev['thorax_rest_mm'] < 1e-2 and rest_dev['up_local'] < 1e-3 and rest_dev['R0_vs_W2'] < 1e-3, 'rest pose'
    frames = LS.Frames(FV['track_axis'], th_rest[:2], G['level_origin']['thorax_rest_level_xy_mm'])
    game = LL.LevelGame2(G, frames, n, FV['head_rbound'], T_max)
    coin_chk = CL.OnlineCoinCheck(VB.make_world, [c['radius_mm'] for c in G['coins']], body.qadr)
    steer, steer_cal = steer_setup(P, frames, n)
    prm = np.zeros((n, len(body.cpg.names)))
    assert body.cpg.names[-1] == 'asym'
    asym_log = np.zeros((n, T_max // 10 + 1), np.float32)
    head_log = np.full((n, T_max // 10 + 1), np.nan, np.float32)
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
    # ---- our eyes (test W2): scene optics + motion detector, the eye frame and band axis from W2's frozen settings
    d_local = np.load(f'{OUT}/eye_dirs_local_w2.npz')['d_local']
    GT = P['optics']['ground_texture']
    waves = VW.ground_waves(int(GT['seed']), int(GT['n_waves']), tuple(GT['lambda_mm']), float(GT['lum_sd']))
    scene = VW.SceneOptics(torch, d_local, DEV, float(FW['az_track_deg']), fwhm_deg=eyes.fwhm, sky=eyes.sky, waves=waves)
    enc = V.OnlineEncoder(torch, eyes.up, eyes.gain, n, DEV, eyes.tau_in, eyes.tau_d, eyes.cap, eyes.floor)
    cnt8 = torch.as_tensor(eyes.cnt8, dtype=torch.float64, device=DEV)
    sideL = torch.nonzero(torch.as_tensor(eyes.col_side, device=DEV) == 0).squeeze(1)
    sideR = torch.nonzero(torch.as_tensor(eyes.col_side, device=DEV) == 1).squeeze(1)
    cc = torch.as_tensor(eyes.cell_col, device=DEV)
    ch = torch.as_tensor(eyes.cell_ch, device=DEV)
    # ---- the sky drift (our input; arm A once, arm B every 5 s): stripe displacement per world and bin
    SD = P['stimulus']
    wins = {a: LL.drift_windows(a, T_max, SD) for a in ('A', 'B')}
    tm = np.arange(T_max) + 0.5
    shift_np = np.stack([LL.band_shift(tm, wins[r['arm']], float(SD['speed_deg_s'])) for r in rows], 0).astype(np.float32)
    shift_t = torch.as_tensor(shift_np, device=DEV)
    # ---- records
    nch = int(math.floor(T_max / CHUNK_MS + 1e-9))
    avg = LL.SparseChunks(T_max, CHUNK_MS, nch)
    nr = len(X['read_idx'])
    recs = [torch.zeros((nch, bc.B, nr), dtype=torch.int32, device=DEV) for bc in brains]
    H_all = np.zeros((n, T_max, 3), np.float32)
    TH_all = np.zeros((n, T_max, 3), np.float32)
    RM_all = np.zeros((n, T_max, 3, 3), np.float32)
    drive_all = np.zeros((n, T_max, 3), np.float32)
    theta_all = np.full((n, T_max, game.E), np.nan, np.float32)
    eye_in = torch.zeros((n, T_max, 2), dtype=torch.float32, device=DEV)
    RC = P['recording']
    fps, efps = int(RC['fps']), int(RC['eye_fps'])
    step_e = fps // efps
    nf_max = int(math.floor((T_max - 1) / 1000.0 * fps + 1e-9)) + 1
    ef_bins = np.clip(np.floor(np.arange(0, nf_max, step_e) * 1000.0 / fps).astype(np.int64), 0, T_max - 1)
    ef_of_bin = {}
    for i, kb in enumerate(ef_bins.tolist()):
        ef_of_bin.setdefault(int(kb), []).append(i)
    ew = torch.as_tensor(np.asarray(eye_worlds, np.int64), device=DEV)
    eyerec = torch.zeros((len(eye_worlds), len(ef_bins), eyes.C), dtype=torch.uint8, device=DEV)
    mapper = MW.Mapper(n, T_max, X['map_cols'], P['walking']['mapping']['thresholds'])
    dec_j = []
    K_all = np.zeros((n, 3))
    J_all = np.full(n, VB.BIG, np.int64)
    dt_ms = body.timestep * 1000.0
    lock = dict(exchanges=0, max_lead_ms=-1.0, min_lead_ms=1e9, violations=0, decisions=0)
    sched_ok = True
    bins_e, bins_l = {}, {}
    j = 0
    k_stop = T_max
    coin_wall = 0.0
    last_mode = np.zeros(n, np.int8)
    deadline = float(os.environ.get('DEADLINE_EPOCH', 'inf')) - 60.0 * float(P['budget']['loop_stop_margin_min'])
    stopped_early = None
    t_start = time.perf_counter()
    last_log = t_start
    log(f'{tag}: loop starts: {n} worlds, T_max {T_max} ms, brains {json.dumps(binfo)}, steering ON '
        + json.dumps({k_: steer_cal[k_] for k_ in ('slope_deg_s_per_unit', 'r2', 'tau_s', 'amax')}))
    for k in range(T_max):
        body.replay(6)
        wp.synchronize_device()
        Ht = tv['geom_xpos'][:, body.head_gid].to(torch.float32).clone()
        THt = tv['geom_xpos'][:, body.thorax_gid].to(torch.float32).clone()
        RMt = tv['xmat'][:, body.thorax_bid].to(torch.float32).clone()
        Hk = Ht.cpu().numpy().astype(np.float64)
        THk = THt.cpu().numpy().astype(np.float64)
        RMk = RMt.cpu().numpy()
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
        if k % 10 == 0:
            a_, hd_ = steer.update(k, game)
            asym_log[:, k // 10], head_log[:, k // 10] = a_, hd_
            if np.any(prm[:, -1] != a_):
                prm[:, -1] = a_
                wp.copy(body.cpg.params, wp.array(prm, dtype=wp.float64))
        drive_all[:, k] = drive
        theta_all[:, k] = th
        bins_l[k] = drive
        # our optics (W2's scene; every walking enemy a dark sphere) and our motion detector
        walk = game.e_state == LS.WALK
        if walk.any():
            Sk = game.pos(k)
            S_list = [Sk[:, e] for e in range(game.E)]
            act_list = [walk[:, e] for e in range(game.E)]
        else:
            S_list, act_list = [], []
        Lk = optics_bin(torch, scene, RMt, Ht, shift_t[:, k], S_list, [float(x) for x in game.R], act_list)
        rk = enc.step(Lk)
        cell = (rk * cnt8).sum(-1)
        eye_in[:, k, 0] = cell.index_select(1, sideL).sum(-1).float()
        eye_in[:, k, 1] = cell.index_select(1, sideR).sum(-1).float()
        ii = ef_of_bin.get(k)
        if ii is not None:
            u8 = torch.clamp(torch.round(Lk.index_select(0, ew).float() * 255.0), 0, 255).to(torch.uint8)
            for i in ii:
                eyerec[:, i] = u8
        bins_e[k] = rk
        # brain chunks whose last bin exists
        while j < nch and avg.last[j] <= k:
            rc_e = avg.average(j, bins_e)
            rc_l = avg.average(j, bins_l)
            rct = torch.as_tensor(rc_l, dtype=torch.float32, device=DEV)
            for bi, bc in enumerate(brains):
                recs[bi][j] = bc.chunk(assemble_inputs(torch, rc_e, rct, cc, ch, gidx, bc.lo, bc.hi))
            selb = torch.cat([rc_[j].index_select(1, selc) for rc_ in recs], 0).cpu().numpy()
            mapper.add_chunk(j, selb)
            gfb = selb[:, :2]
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
        # our mapping (W2): every 10 ms, the command for the next 10 ms
        if (k + 1) % 10 == 0:
            mode, frac = mapper.step(float(k + 1))
            body.set_drive(*MW.cpg_command(mode, frac))
            dec_j.append(j)
            last_mode = mode
            lock['decisions'] += 1
        for kk in [x for x in bins_e if x < k - 3]:
            del bins_e[kk]
        for kk in [x for x in bins_l if x < k - 3]:
            del bins_l[kk]
        if time.perf_counter() - last_log > 60:
            last_log = time.perf_counter()
            log(f'  {tag}: t = {k / 1000:.2f} s, walking {int((last_mode != 0).sum())}/{n}, finished '
                f'{int((game.finish_k >= 0).sum())}/{n}, wall {last_log - t_start:.0f} s')
        if (game.finish_k >= 0).all() and k >= game.finish_k.max() + int(P['runs']['after_last_finish_ms']):
            k_stop = k + 1
            break
        if k % 500 == 499 and time.time() > deadline:
            k_stop = k + 1
            stopped_early = dict(at_ms=k_stop, reason='the session guard deadline (plan budget.loop_stop_rule)')
            log(f'{tag}: LOOP STOPPED EARLY at t = {k_stop} ms to save the data before the session guard')
            break
    wp.synchronize_device()
    sync(torch)
    wall = time.perf_counter() - t_start
    lock.update(brain_sim_ms=round(j * CHUNK_MS, 2), world_sim_ms=float(body.steps_done) * dt_ms, chunks=j,
                jump_schedule_in_future=bool(sched_ok))
    lock['ok'] = bool(lock['violations'] == 0 and sched_ok and lock['min_lead_ms'] >= -1e-9
                      and lock['brain_sim_ms'] <= lock['world_sim_ms'] + 1e-6)
    q_all = body.qrec.numpy()
    qrec = q_all if k_stop + 1 >= q_all.shape[1] else q_all[:, :k_stop + 1].copy()
    del q_all
    rec_np = [r[:j].cpu().numpy() for r in recs]
    eye_np = eye_in[:, :k_stop].cpu().numpy()
    eyerec_np = eyerec.cpu().numpy()
    hist = mapper.history()
    meta = dict(n=n, T_max=T_max, k_stop=k_stop, body_build_s=build_s, brain_build_s=brain_build_s, wall_s=round(wall, 1),
                wall_per_sim_s=round(wall / max(k_stop / 1000.0, 1e-9), 2), coin_check_wall_s=round(coin_wall, 2),
                coin_check_calls=coin_chk.calls, lock=lock, brains=binfo, gpu_used_mb=JV.gpu_used_mb(),
                vram_peak_torch_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
                frames=dict(phi_deg=math.degrees(frames.phi), o_sim=frames.o_sim.tolist(), o_lvl=frames.o_lvl.tolist()),
                qadr=body.qadr, head_gid=body.head_gid, thorax_gid=body.thorax_gid, thorax_bid=body.thorax_bid,
                timestep=body.timestep, rest_vs_v2_w2=rest_dev, eye_worlds=list(eye_worlds),
                ef_bins=ef_bins.tolist(), drift_windows=wins, az_track_deg=float(FW['az_track_deg']),
                steering=dict(on=True, **{k_: steer_cal[k_] for k_ in ('slope_deg_s_per_unit', 'r2', 'tau_s', 'amax')}),
                stopped_early=stopped_early, dec_j=dec_j)
    log(f'closed loop {tag}: {n} worlds, {k_stop} ms, wall {wall:.1f} s ({meta["wall_per_sim_s"]} s per sim s), '
        f'lock {json.dumps(lock)}')
    for bc in brains:
        bc.run.close()
    del body, brains, recs, eye_in, eyerec
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    arrays = dict(H=H_all[:, :k_stop], TH=TH_all[:, :k_stop], RM=RM_all[:, :k_stop], drive=drive_all[:, :k_stop],
                  theta=theta_all[:, :k_stop], asym10=asym_log[:, :k_stop // 10 + 1],
                  heading10=head_log[:, :k_stop // 10 + 1], eye_in=eye_np, shift=shift_np[:, :k_stop])
    return dict(meta=meta, game=game, frames=frames, qrec=qrec, recs=rec_np, rd=X['rd'], arrays=arrays, rows=rows,
                hist=hist, eyerec=eyerec_np)


# ================================================================================================ save / load
def save_arrays(res, tag):
    t0 = time.time()
    np.save(f'{SCR}/qrec_{tag}.npy', res['qrec'])
    np.savez(f'{SCR}/arrays_{tag}.npz', **res['arrays'])
    np.savez(f'{SCR}/recs_{tag}.npz', **{f'b{i}': r for i, r in enumerate(res['recs'])})
    np.savez(f'{SCR}/hist_{tag}.npz', **res['hist'])
    np.save(f'{SCR}/eyerec_{tag}.npy', res['eyerec'])
    np.savez(f'{SCR}/game_{tag}.npz', **res['game'].state_dict())
    json.dump(dict(meta=res['meta'], rows=res['rows'], rd=res['rd'], jumps=res['game'].jumps, gf_log=res['game'].gf_log,
                   events=res['game'].events), open(f'{SCR}/run_{tag}.json', 'w'), default=JV.jdef)
    log(f'{tag}: raw arrays saved to scratch in {time.time() - t0:.1f} s')


def load_res(tag, need_recs=True):
    J_ = json.load(open(f'{SCR}/run_{tag}.json'))
    z = np.load(f'{SCR}/game_{tag}.npz')
    P = plan()
    FV = v2frozen()
    G = P['level_game']
    meta = J_['meta']
    frames = LS.Frames(FV['track_axis'], meta['frames']['o_sim'], meta['frames']['o_lvl'])
    game = LL.LevelGame2(G, frames, meta['n'], FV['head_rbound'], 1)
    for k in z.files:
        setattr(game, k, z[k])
    game.jumps, game.gf_log, game.events = J_['jumps'], J_['gf_log'], J_['events']
    A = dict(np.load(f'{SCR}/arrays_{tag}.npz'))
    recs = None
    if need_recs:
        rz = np.load(f'{SCR}/recs_{tag}.npz')
        recs = [rz[f'b{i}'] for i in range(len(rz.files))]
    hist = dict(np.load(f'{SCR}/hist_{tag}.npz'))
    return dict(meta=meta, game=game, frames=frames, qrec=np.load(f'{SCR}/qrec_{tag}.npy', mmap_mode='r'), recs=recs,
                rd=[tuple(x) for x in J_['rd']], arrays=A, rows=J_['rows'], hist=hist,
                eyerec=np.load(f'{SCR}/eyerec_{tag}.npy'))


# ================================================================================================ contacts (run 1's)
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
    if jobs:
        with mp.get_context('fork').Pool(nproc) as pool:
            for d in pool.imap_unordered(CL.worker, jobs):
                out.update(d)
    log(f'contacts: {len(out)} objects in {time.time() - t0:.1f} s ({nproc} processes)')
    return out


# ================================================================================================ per-run records
def jump_stats(onset_ms, k_end, TH, RM, H, z_rest):
    """test V2's jump_stats, limited to [onset, k_end) (level run 1's copy)."""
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
    """Exact spike times (ms) per read-out channel (cells of a population merged per side), per world."""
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


def gf_spike_log(sp, gf_log_w):
    """EVERY GF spike of one world (exact times, both sides), with what our jump rule did with it. The loop passes only
    the first GF spike of each 1.8 ms brain chunk to the rule (level run 1's scheme); its online log gives that spike's
    action and the enemy walking at that moment. Any later GF spike in the same chunk never reached the rule
    ('ignored_same_chunk', with the chunk's enemy)."""
    allg = sorted([(round(float(t), 2), 'L') for t in sp.get('GF_L', [])] +
                  [(round(float(t), 2), 'R') for t in sp.get('GF_R', [])])
    by_chunk = {}
    for g_ in gf_log_w:
        by_chunk.setdefault(int(math.floor(float(g_['t_ms']) / CHUNK_MS + 1e-9)), []).append(g_)
    out = []
    used = set()
    for t, s_ in allg:
        ci = int(math.floor(t / CHUNK_MS + 1e-9))
        ent = by_chunk.get(ci, [None])[0]
        en = None if ent is None or ent.get('enemy') is None else f"e{int(ent['enemy']) + 1}"
        rec = dict(t_ms=t, side=s_, enemy=en, no_enemy=en is None)
        if ent is not None and ci not in used and abs(float(ent['t_ms']) - t) < 0.006:
            rec['action'] = ent['action']
            used.add(ci)
        elif ent is not None:
            rec['action'] = 'ignored_same_chunk'
        else:
            rec['action'] = 'not_in_online_log'
        out.append(rec)
    return out


def per_run(res, cons, P):
    game, rows, A = res['game'], res['rows'], res['arrays']
    FV = v2frozen()
    z_rest = float(FV['thorax_rest_height_mm'])
    spikes = spike_channels(res)
    k_stop = res['meta']['k_stop']
    hist = res['hist']
    m10 = np.arange(9, k_stop, 10)
    nd = len(m10)
    runs = []
    for w, rw in enumerate(rows):
        sp = spikes[w]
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
            i_tr = min(max(int(k0 // 10) - 1, 0), nd - 1) if nd else None
            d['command_at_trigger'] = int(hist['mode'][w, i_tr]) if i_tr is not None else None
            i_pc = min(max(int((k0 + game.t_arr[e]) // 10) - 1, 0), nd - 1) if nd else None
            d['command_at_planned_contact'] = int(hist['mode'][w, i_pc]) if i_pc is not None else None
            en.append(d)
        co = []
        mn9 = sp.get('MN9_L', [])
        for c in range(game.C):
            kt = int(game.c_k_touch[w, c])
            d = dict(id=f'c{c + 1}', placed_ms=int(game.c_k_place[w, c]), y_level_mm=(None if np.isnan(game.c_ylvl[w, c]) else
                                                                                   float(game.c_ylvl[w, c])),
                     placed_late=bool(game.c_late[w, c]), touched=kt >= 0, touch_ms=(kt if kt >= 0 else None))
            cc_ = cons.get((w, 'c', c), {})
            d.update(touch_refined_ms=cc_.get('touch_ms'), touch_geom=cc_.get('geom'), min_dist_mm=cc_.get('min_mm'))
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
        THL = res['frames'].to_level(A['TH'][w].astype(np.float64))
        ei = A['eye_in'][w][:nd * 10].reshape(nd, 10, 2).mean(1) if nd else np.zeros((0, 2))
        runs.append(dict(world=w, arm=rw['arm'], wiring=rw['wiring'], walk_seed=rw['walk_seed'],
                         finish_ms=(fk if fk >= 0 else None), finished=fk >= 0, end_ms=(fk if fk >= 0 else k_stop),
                         enemies=en, coins=co, jumps=jumps, gf_log=game.gf_log[w],
                         gf_spikes=gf_spike_log(sp, game.gf_log[w]), events=game.events[w],
                         n_spikes={k: len(v) for k, v in sp.items()},
                         head_y_level_range_mm=[float(HL[:, 1].min()), float(HL[:, 1].max())],
                         upright_min=float(A['RM'][w, :, 2, 2].min()), upright_end=float(A['RM'][w, -1, 2, 2]),
                         drift_windows_ms=res['meta']['drift_windows'][rw['arm']],
                         d10=dict(t_ms=[int(x) for x in hist['t'][:nd]], mode=[int(x) for x in hist['mode'][w, :nd]],
                                  frac=r4(hist['frac'][w, :nd]), F=[round(float(x), 1) for x in hist['F'][w, :nd]],
                                  B=[round(float(x), 1) for x in hist['B'][w, :nd]],
                                  S=[round(float(x), 1) for x in hist['S'][w, :nd]],
                                  head_level=[r4(x) for x in HL[m10]], thorax_level=[r4(x) for x in THL[m10]],
                                  upright=r4(A['RM'][w, m10, 2, 2]),
                                  eye_in_hz=[[round(float(a), 1), round(float(b), 1)] for a, b in ei],
                                  asym=r4(A['asym10'][w, 1:nd + 1]),
                                  note=('every 10 ms decision t (ms): the command decided at t (1 forward, -1 backward, '
                                        '0 stand) and its speed fraction, F/B/S (Hz, 100 ms boxcar), and the bin '
                                        't - 0.5 ms: head/thorax centre (level frame, mm), upright index, expected '
                                        'T4/T5 input (Hz, left, right; mean over the 10 ms before t), our heading '
                                        'hold asym at t'))))
    return runs, spikes


def summarise(runs):
    """Monitoring only (the pre-registered analysis is summarize_l2.py, run locally on the per-run records)."""
    out = {}
    t = None
    for arm in ('A', 'B'):
        for wiring in ('real', 'scrambled'):
            X = [r for r in runs if r['arm'] == arm and r['wiring'] == wiring]
            if not X:
                continue
            st, st15, back, fin, ft = 0, 0, 0, 0, []
            for r in X:
                t = np.asarray(r['d10']['t_ms'], float)
                bs = MW.bouts(r['d10']['mode'], t, 200.0)
                wb = MW.first_bout(bs, (MW.FWD, MW.BACK))
                st += wb is not None
                st15 += (wb is not None and wb['start_ms'] <= 1500.0)
                back += MW.first_bout(bs, (MW.BACK,)) is not None
                fin += r['finished']
                if r['finished']:
                    ft.append(r['finish_ms'] / 1000.0)
            E = [e for r in X for e in r['enemies'] if e.get('triggered')]
            C = [c for r in X for c in r['coins']]
            out[f'{arm}_{wiring}'] = dict(
                runs=len(X), walk_started=st, walk_started_by_1500=st15, back_bout=back, finished=fin,
                finish_s=L.msd(ft), enemies_triggered=len(E), dodged=sum(e['dodged'] for e in E),
                hits=sum(e['hit'] for e in E), coins_placed=sum(c['placed_ms'] >= 0 for c in C),
                coins_touched=sum(c['touched'] for c in C),
                mn9_fired_coins=sum(1 for c in C if c['touched'] and c['mn9_l_spikes_sugar_on'] > 0),
                jumps=sum(len(r['jumps']) for r in X),
                gf_spikes=sum(len(r['gf_spikes']) for r in X),
                gf_spikes_no_enemy=sum(1 for r in X for g_ in r['gf_spikes'] if g_['action'] == 'ignored_no_enemy'))
    return out


def compact_all(res, od, tag):
    """Every run, compact (verifier input): head/thorax centres (level frame) and upright every 1 ms; our drives and
    enemy angles every 1 ms; the mapping and eye input every 10 ms. One file per arm, wiring and kind (each < 45 MB)."""
    A, F, hist, rows = res['arrays'], res['frames'], res['hist'], res['rows']
    k_stop = res['meta']['k_stop']
    nd = len(np.arange(9, k_stop, 10))
    files = []
    for arm, wiring in sorted(set((r['arm'], r['wiring']) for r in rows)):
        ws = [i for i, r in enumerate(rows) if r['arm'] == arm and r['wiring'] == wiring]
        base = dict(walk_seeds=np.array([rows[i]['walk_seed'] for i in ws]),
                    wiring=np.array([rows[i]['wiring'] for i in ws]), world=np.array(ws))
        p1 = f'{od}/compact_{arm}_{wiring}_pos.npz'
        np.savez_compressed(p1, head_level=F.to_level(A['H'][ws].astype(np.float64)).astype(np.float32),
                            thorax_level=F.to_level(A['TH'][ws].astype(np.float64)).astype(np.float32),
                            upright=A['RM'][ws, :, 2, 2].astype(np.float32), **base)
        p2 = f'{od}/compact_{arm}_{wiring}_ctl.npz'
        ei = A['eye_in'][ws][:, :nd * 10].reshape(len(ws), nd, 10, 2).mean(2).astype(np.float32)
        np.savez_compressed(p2, drive=A['drive'][ws], theta=A['theta'][ws], shift_deg=A['shift'][ws][:, 9:k_stop:10],
                            t10=hist['t'][:nd], mode=hist['mode'][ws, :nd], frac=hist['frac'][ws, :nd].astype(np.float32),
                            F=hist['F'][ws, :nd].astype(np.float32), B=hist['B'][ws, :nd].astype(np.float32),
                            S=hist['S'][ws, :nd].astype(np.float32), eye_in_10ms=ei, asym10=A['asym10'][ws],
                            heading10=A['heading10'][ws], **base)
        for p in (p1, p2):
            sz = os.path.getsize(p)
            assert sz < 45 * 2 ** 20, f'{p} is {sz} bytes'
            files.append(os.path.basename(p))
    log(f'{tag}: compact arrays {files}')
    return files


# ================================================================================================ code checks (smoke)
def code_checks(res, runs, spikes, P):
    """Automatic code checks for the smoke test (never about behaviour): lockstep; the eyes feed the brain during the
    drift; the mapping's logged F/B/S equal a recount from the recorded spike times (only chunks simulated at each
    decision); the logged commands follow the rule; no NaN in the poses."""
    meta, hist = res['meta'], res['hist']
    MP = P['walking']['mapping']
    thr = MP['thresholds']
    dec_j = np.asarray(meta['dec_j'], np.int64)
    t = np.asarray(hist['t'], float)
    out = dict(lock_ok=bool(meta['lock']['ok']))
    ei = res['arrays']['eye_in']
    out['eye_input_during_first_drift_min_hz'] = float(ei[:, 500:1500].sum(2).mean(1).min())
    mism = 0
    for w, sp in enumerate(spikes):
        for gname, cells in (('F', MP['F_cells']), ('B', MP['B_cells']), ('S', MP['S_cells'])):
            st = np.array(sorted(x for c in cells for x in sp.get(c, [])), float)
            q = np.round(st / 0.1).astype(np.int64)
            jj = np.floor(q / 18).astype(np.int64)
            for i in range(len(t)):
                hi = int(round(t[i] / 0.1))
                lo = max(0, hi - 1000 + 1)
                cnt = int(((q >= lo) & (q <= hi) & (jj < dec_j[i])).sum())
                if abs(cnt / 0.1 - float(hist[gname][w, i])) > 1e-6:
                    mism += 1
    out['mapping_recount_mismatches'] = mism
    mode, frac = MW.decide(hist['F'].ravel(), hist['B'].ravel(), hist['S'].ravel(), thr)
    out['command_rule_mismatches'] = int((mode.reshape(hist['mode'].shape) != hist['mode']).sum())
    out['nan_in_poses'] = bool(np.isnan(res['arrays']['H']).any() or np.isnan(res['arrays']['TH']).any())
    out['ok'] = bool(out['lock_ok'] and out['eye_input_during_first_drift_min_hz'] > 0 and mism == 0
                     and out['command_rule_mismatches'] == 0 and not out['nan_in_poses'])
    return out


# ================================================================================================ stages
def write_per_run(runs, spikes, od, tag):
    """The per-run records, one file per arm and wiring (each well under the 50 MB fetch limit)."""
    for arm, wiring in sorted(set((r['arm'], r['wiring']) for r in runs)):
        ws = [i for i, r in enumerate(runs) if r['arm'] == arm and r['wiring'] == wiring]
        txt = json.dumps(dict(arm=arm, wiring=wiring, runs=[runs[i] for i in ws], spikes=[spikes[i] for i in ws]),
                         separators=(',', ':'), default=JV.jdef).replace(chr(64), '[at]')
        with open(f'{od}/per_run_{arm}_{wiring}.json', 'w') as f:
            f.write(txt)
        log(f'{tag}: per_run_{arm}_{wiring}.json {len(txt)} bytes')


def post(tag, res=None):
    """Everything after the loop: contacts, per-run records, summaries, compact arrays, recordings of the clip runs."""
    P = plan()
    if res is None:
        res = load_res(tag)
    cons = contacts(res, P)
    runs, spikes = per_run(res, cons, P)
    S = summarise(runs)
    od = f'{L2}/smoke' if tag == 'smoke' else L2
    os.makedirs(od, exist_ok=True)
    dump(dict(meta={k: v for k, v in res['meta'].items() if k not in ('dec_j', 'ef_bins')}, summary=S, created_utc=utc()),
         f'{od}/summary_raw.json')
    write_per_run(runs, spikes, od, tag)
    files = compact_all(res, od, tag)
    R.setdefault('stages', {})[tag] = dict(meta={k: v for k, v in res['meta'].items() if k not in ('dec_j', 'ef_bins')},
                                           summary=S, compact=files)
    save()
    log(f'{tag} summary', json.dumps(S)[:3000])
    checks = None
    if tag == 'smoke':
        checks = code_checks(res, runs, spikes, P)
        R['stages'][tag]['code_checks'] = checks
        save()
        log('smoke code checks', json.dumps(checks))
    seeds = [int(s) for s in (P['smoke']['export_seeds'] if tag == 'smoke' else P['clip_rule']['seeds'])]
    info = export_recordings(res, runs, spikes, seeds, od, tag)
    if tag == 'smoke':
        bad = [b for b, it in info.items() if not it['check']['ok']]
        assert not bad, f'recording checks failed: {bad}'
        assert checks['ok'], 'smoke code checks failed'
    return res, runs, spikes


def run_stage(tag):
    P = plan()
    rows = build_rows(P, tag)
    T_max = int(P['smoke']['T_ms'] if tag == 'smoke' else P['runs']['T_max_ms'])
    seeds = [int(s) for s in (P['smoke']['walk_seeds'] if tag == 'smoke' else P['clip_rule']['seeds'])]
    eye_worlds = [w for w, r in enumerate(rows) if r['walk_seed'] in seeds]
    res = run_level2(P, rows, T_max, tag, eye_worlds)
    save_arrays(res, tag)
    return post(tag, res)


def export_recordings(res, runs, spikes, seeds, od, tag):
    import export_l2 as EX2
    P = plan()
    eyes = JV.EyeCtx(P)
    d_local = np.load(f'{OUT}/eye_dirs_local_w2.npz')['d_local']
    info = {}
    for seed in seeds:
        w = [i for i, r in enumerate(res['rows']) if r['walk_seed'] == seed][0]
        t0 = time.time()
        files, chk = EX2.export_run(P, v2frozen(), w2frozen(), res, runs[w], spikes[w], w, eyes, d_local, od, log)
        info[f'seed{seed}'] = dict(world=w, files=files, check=chk, s=round(time.time() - t0, 1))
        R.setdefault('export', {})[f'{tag}_seed{seed}'] = info[f'seed{seed}']
        save()
        log('export', seed, json.dumps(info[f'seed{seed}'])[:1500])
    return info


def s_smoke():
    res, runs, spikes = run_stage('smoke')
    previews(res, runs, [int(s) for s in plan()['smoke']['export_seeds']], f'{L2}/smoke', 'smoke')


def s_main():
    run_stage('main')


def s_post():
    post('main')


def previews(res, runs, seeds, od, tag):
    import preview_l2 as PV2
    import vbody as VB
    P = plan()
    for seed in seeds:
        w = [i for i, r in enumerate(res['rows']) if r['walk_seed'] == seed][0]
        run = runs[w]
        mp4 = f"{od}/preview_seed{seed}_arm{run['arm']}_{run['wiring']}.mp4"
        t0 = time.time()
        pv = PV2.render(VB.make_world, res, run, w, P, mp4, log)
        R.setdefault('previews', {})[f'{tag}_seed{seed}'] = dict(pv, s=round(time.time() - t0, 1))
        save()


def s_previews():
    P = plan()
    res = load_res('main', need_recs=False)
    runs = []
    for arm in ('A', 'B'):
        for wiring in ('real', 'scrambled'):
            runs += json.load(open(f'{L2}/per_run_{arm}_{wiring}.json'))['runs']
    runs = sorted(runs, key=lambda r: r['world'])
    previews(res, runs, [int(s) for s in P['clip_rule']['seeds']], L2, 'main')


STAGES = dict(install=JV.s_install, specs=s_specs2, data=JV.s_data, graph=JV.s_graph, check=s_check,
              selftest=s_selftest, smoke=s_smoke, main=s_main, previews=s_previews, post=s_post)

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
    with open(f'{L2}/run_{a.run_id}.done', 'w') as f:
        f.write(json.dumps(dict(run_id=a.run_id, ok=not errors, failed=list(errors), total_s=round(time.time() - t_start, 1))))
