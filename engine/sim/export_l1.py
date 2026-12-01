"""Level run L1: export of one recorded run in the three.js replay's format (game/level/RECORDING_FORMAT.txt,
flylevel-recording v1), plus the per-frame brightness of the fly's eye columns ("what the fly sees" inset), and the
run's own copy of the level file (its coins sit on that run's walking line). Ours. Runs on the runtime (needs MuJoCo
for the thorax pose and torch for the optics); pure helpers are importable without them.
"""
import base64
import copy
import json
import math
import os

import numpy as np

AT = chr(64)
CHANNELS = ('LPLC2_L', 'LPLC2_R', 'LC4_L', 'LC4_R', 'GF_L', 'GF_R', 'MN9_L', 'MN9_R', 'DNp02_L', 'DNp02_R', 'DNp11_L',
            'DNp11_R', 'P9_L', 'P9_R', 'DNg100_L', 'DNg100_R')


def interp_q(qrec, t_ms, qadr):
    k0 = int(np.clip(math.floor(t_ms), 0, len(qrec) - 1))
    k1 = min(k0 + 1, len(qrec) - 1)
    a = float(np.clip(t_ms - k0, 0.0, 1.0))
    q = (1 - a) * np.asarray(qrec[k0], np.float64) + a * np.asarray(qrec[k1], np.float64)
    qq = q[qadr + 3:qadr + 7]
    nq = np.linalg.norm(qq)
    if nq > 0:
        q[qadr + 3:qadr + 7] = qq / nq
    return q


def enemy_at(game, w, e, t_ms):
    """Sphere centre (sim) and recording state (1 walking, 2 not in the scene) at continuous time t_ms."""
    k0 = int(game.e_k0[w, e])
    walk = float(game.t_arr[e] + game.t_after[e])
    if k0 < 0:
        return None, 2
    dt = min(max(t_ms - (k0 + 0.5), 0.0), walk)
    S = np.asarray(game.e_S0[w, e], np.float64) + np.asarray(game.e_V[w, e], np.float64) * dt / 1000.0
    st = 1 if (k0 <= t_ms < k0 + 0.5 + walk) else 2
    return S, st


def coin_state_at(game, w, c, t_ms):
    kt = int(game.c_k_touch[w, c])
    if kt < 0 or t_ms < kt + 0.6:
        return 0
    if t_ms < kt + 1 + float(game.sugar_ms):
        return 1
    return 2


def b64u8(a):
    return base64.b64encode(np.asarray(a, np.uint8).tobytes()).decode('ascii')


def eye_brightness(eyes, d_local, H, RM, sph, dev, chunk=128):
    """Brightness of every eye column (our optics, veyes.Optics) for frames with head-geom centre H [F, 3], thorax
    rotation RM [F, 3, 3] and dark spheres sph = list of (S [F, 3], r, active [F]). Returns uint8 [F, C]."""
    import torch
    import veyes as V
    opt = V.Optics(torch, d_local, dev, fwhm_deg=eyes.fwhm, sky=eyes.sky, ground=eyes.ground)
    F = len(H)
    out = np.zeros((F, eyes.C), np.uint8)
    for a in range(0, F, chunk):
        b = min(F, a + chunk)
        Rt = torch.as_tensor(RM[a:b], dtype=torch.float32, device=dev)
        Pt = torch.as_tensor(H[a:b], dtype=torch.float32, device=dev)
        Dw = opt.world_dirs(Rt)
        Lm, _ = opt.background(Dw)
        for S, r, act in sph:
            St = torch.as_tensor(S[a:b], dtype=torch.float32, device=dev)
            rt = torch.full((b - a,), float(r), dtype=torch.float32, device=dev)
            at = torch.as_tensor(np.asarray(act[a:b], bool), device=dev)
            Lm = Lm * (1.0 - opt.sphere_cov(Dw, Pt, St, rt, at))
        out[a:b] = np.clip(np.round(Lm.float().cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
    return out


def build(P, FV, res, run, spk, w, eyes, d_local, make_world, log=print):
    """One run -> (recording dict, level dict, info)."""
    import mujoco as mj
    game, frames, A, meta = res['game'], res['frames'], res['arrays'], res['meta']
    RC = P['recording']
    qadr = int(meta['qadr'])
    qrec = res['qrec'][w]
    k_stop = int(meta['k_stop'])
    t_last = float(k_stop - 1)
    if run['finished']:
        t_last = min(t_last, float(run['finish_ms']) + float(RC['after_finish_ms']))
    fps, efps = int(RC['fps']), int(RC['eye_fps'])
    assert fps % efps == 0
    nf = int(math.floor(t_last / 1000.0 * fps + 1e-9)) + 1
    tms = np.arange(nf) * 1000.0 / fps
    fly, world = make_world()
    m, d = world.compile()
    tb = int(meta['thorax_bid'])
    assert (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, tb) or '').endswith('c_thorax'), 'thorax body id'
    jn = []
    for j in range(m.njnt):
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            continue
        jn.append((int(m.jnt_qposadr[j]), (mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or '').split('/')[-1], int(m.jnt_bodyid[j])))
    jn.sort()
    adr = [a for a, _, _ in jn]
    names = [nm for _, nm, _ in jn]
    by_body = {}
    for a, nm, b in jn:
        by_body.setdefault(b, []).append(nm.split('-')[-1])
    orders = sorted(set(tuple(v) for v in by_body.values() if len(v) == 3))
    axis_order = list(orders[0]) if len(orders) == 1 else None
    root_err = 0.0
    fr = []
    E, C = game.E, game.C
    kb_all = np.clip(np.floor(tms).astype(int), 0, k_stop - 1)
    th = A['theta'][w]
    dr = A['drive'][w]
    for f, t in enumerate(tms):
        q = interp_q(qrec, t, qadr)
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        pos = np.array(d.xpos[tb], np.float64)
        quat = np.array(d.xquat[tb], np.float64)
        root_err = max(root_err, float(np.abs(pos - q[qadr:qadr + 3]).max()))
        pl = frames.to_level(pos)
        ql = frames.quat_to_level(quat)
        ens = []
        for e in range(E):
            S, st = enemy_at(game, w, e, t)
            if S is None:
                ens.append([0.0, 0.0, 0.0, 0.0, 2])
                continue
            Sl = frames.to_level(S)
            Vl = frames.vec_to_level(np.asarray(game.e_V[w, e], np.float64))
            ens.append([round(float(Sl[0]), 4), round(float(Sl[1]), 4), 0.0, round(math.atan2(Vl[1], Vl[0]), 4), int(st)])
        cs = [coin_state_at(game, w, c, t) for c in range(C)]
        kb = int(kb_all[f])
        loom = None
        tk = th[kb]
        if np.isfinite(tk).any():
            e = int(np.nanargmax(tk))
            prev = th[kb - 1, e] if kb > 0 else np.nan
            loom = [round(float(np.degrees(tk[e])), 3),
                    round(float(np.degrees(tk[e] - prev) * 1000.0) if np.isfinite(prev) else 0.0, 2)]
        fr.append(dict(t=round(t / 1000.0, 6), root=[round(float(x), 5) for x in pl] + [round(float(x), 6) for x in ql],
                       q=[round(float(q[a]), 5) for a in adr], enemies=ens, coins=cs, loom=loom,
                       drive=[round(float(x), 4) for x in dr[kb]]))
    # eye columns at eye_fps
    step = fps // efps
    ei = np.arange(0, nf, step)
    kbe = kb_all[ei]
    H = A['H'][w][kbe].astype(np.float64)
    RM = A['RM'][w][kbe].astype(np.float64)
    sph = []
    for e in range(E):
        S = np.zeros((len(ei), 3))
        act = np.zeros(len(ei), bool)
        for i, kb in enumerate(kbe):
            Se, st = enemy_at(game, w, e, kb + 0.5)
            if Se is not None and st == 1:
                S[i], act[i] = Se, True
        sph.append((S, float(game.R[e]), act))
    import job_v as JV
    lum = eye_brightness(eyes, d_local, H, RM, sph, JV.DEV)
    eye = dict(what='brightness of each eye column from our optics (veyes.Optics, test V2): uniform sky 1.0, flat '
                    'ground 0.5, the enemies as dark spheres 0.0; coins, blocks and scenery are not drawn. The brain '
                    'does not use these columns in this run (the shortcut drives its looming cells directly).',
               t0=0.0, dt=1.0 / efps, n=int(len(ei)), encoding='base64 of uint8 per column (0-255 = brightness 0-1), '
                                                             'column order = columns.side/az/el',
               columns=dict(side=[int(x) for x in eyes.col_side], az=[round(float(x), 2) for x in eyes.col_az],
                            el=[round(float(x), 2) for x in eyes.col_el], side_code='0 = left eye, 1 = right eye',
                            az_note='deg, az > 0 = right (eye-model convention)'),
               frames=[b64u8(lum[i]) for i in range(len(ei))])
    # spikes, events
    spike_times = {ch: [round(t / 1000.0, 5) for t in spk.get(ch, [])] for ch in CHANNELS}
    ev = []
    for e_ in run['events']:
        x = dict(e_)
        x['t'] = round(float(x.pop('k')) / 1000.0 + 0.0006, 5)
        if x['type'] == 'jump_start':
            x['t'] = round(float(x['t_ms']) / 1000.0, 5)
            x['note'] = 'our jump (kick + landing assist), started 3 ms after the escape neuron spike'
        if 'id' in x:
            x['id'] = (f"e{x['id'] + 1}" if x['type'].startswith('enemy') else f"c{x['id'] + 1}")
        ev.append(x)
    for en in run['enemies']:
        if en.get('gf_first_ms') is not None:
            ev.append(dict(t=round(en['gf_first_ms'] / 1000.0, 5), type='spike', channel='GF', enemy=en['id'],
                           note='first escape-neuron spike while this enemy walked'))
        if en.get('contact_ms') is not None:
            ev.append(dict(t=round(en['contact_ms'] / 1000.0, 5), type='hit', enemy=en['id'], geom=en['contact_geom'],
                           note='MuJoCo geom distance < 0 between the enemy sphere and the head/thorax meshes'))
    for jj in run['jumps']:
        if jj.get('landing_ms') is not None:
            ev.append(dict(t=round(jj['landing_ms'] / 1000.0, 5), type='landing', upright_50ms=jj['upright_landing_50']))
    ev.sort(key=lambda x: x['t'])
    L = P['labels']
    wiring = run['wiring']
    rec = dict(
        format='flylevel-recording', version=1, synthetic=False,
        label=L['corner'] + (' Scrambled wiring.' if wiring == 'scrambled' else ''),
        labels=dict(L['on_screen'], **({'Wiring': L['scrambled']} if wiring == 'scrambled' else {'Wiring': L['real']})),
        brain_label=(L['brain_real'] if wiring == 'real' else L['brain_scrambled']),
        provenance=dict(P['recording']['provenance'], run=dict(walk_seed=run['walk_seed'], wiring=wiring,
                                                               world=w, plan=P['title'])),
        level=f"level_run1_seed{run['walk_seed']}.json",
        units=dict(length='mm', time='s', angle='rad'),
        frame=('Level frame (= sim axes as the level files use them): x along the level (the fly walks +x), y = the '
               "fly's left (away from the side camera), z up; mm. It is MuJoCo's world rotated by "
               f"{-math.degrees(frames.phi):.4f} deg about z (test V2's walking direction becomes +x) and shifted "
               '(the thorax rest point becomes x = 12 mm, y = 0). root = c_thorax position + quaternion [w, x, y, z] '
               '(MuJoCo data.xpos / data.xquat of the thorax body, rotated into this frame).'),
        t0=0.0, dt=1.0 / fps, n_frames=nf,
        fly=dict(model='neuromechfly', manifest='models/neuromechfly/fly_manifest.json', root_segment='c_thorax',
                 axis_order=axis_order, joint_names=names,
                 note=('Joint angles (rad) of the 66 leg joints of FlyGym 2.1.0 make_locomotion_fly, in MuJoCo qpos '
                       'order; axis_order = the order of the three hinge joints of each 3-DOF joint in the model. '
                       'No wing, head or proboscis joints in this body; the tongue is not recorded.')),
        enemy_ids=[f'e{e + 1}' for e in range(E)],
        enemy_fields=['x', 'y', 'z', 'yaw', 'state (1 walking, 2 not in the scene: before its trigger and after it '
                                            'walked off)'],
        enemy_note=('x, y = centre of the 12 mm bounding sphere (= the base point of the Mushnub model); z = 0 = the '
                    'ground (the sphere centre is 6 mm up); yaw = heading of its walk (rad, 0 = facing +x).'),
        coin_ids=[f'c{c + 1}' for c in range(C)],
        coin_states='0 present, 1 touched (sugar cells on, 0.5 s), 2 collected; the coin is gone from the touch on',
        coin_positions_level_mm=[[float(game.cx[c]), (None if np.isnan(game.c_ylvl[w, c]) else round(float(game.c_ylvl[w, c]), 4)),
                                  float(game.cz[c])] for c in range(C)],
        neuron_channels=list(CHANNELS),
        neuron_info=P['recording']['neuron_info'],
        spike_times=spike_times,
        loom_fields=['angular size of the nearest walking enemy from the head (deg)', 'its growth rate (deg/s)'],
        drive_fields=['our drive into each LEFT LC4/LPLC2 cell (Hz)', 'into each RIGHT LC4/LPLC2 cell (Hz)',
                      'into each sugar cell (Hz, both sides)'],
        events=ev, eye=eye, frames=fr)
    lvl = copy.deepcopy(P['level_file'])
    lvl['id'] = f"level_run1_seed{run['walk_seed']}"
    lvl['run_note'] = (f"The level of run seed {run['walk_seed']} ({wiring} wiring): as level_run1.json, with the coins "
                       "where this run put them (on the fly's walking line, our coin rule) and the enemies' actual "
                       "paths (our aim at the trigger).")
    for c, cc in enumerate(lvl['coins']):
        if not np.isnan(game.c_ylvl[w, c]):
            cc['y'] = round(float(game.c_ylvl[w, c]) / 3.0, 5)
    for e, ee in enumerate(lvl['enemies']):
        en = run['enemies'][e]
        if en.get('triggered'):
            ee['run_path_mm'] = dict(start=[round(x, 3) for x in en['S0_level']], velocity_mm_s=[round(x, 3) for x in en['velocity_level']],
                                     aim_head=[round(x, 3) for x in en['aim_level']], trigger_s=en['trigger_ms'] / 1000.0,
                                     planned_contact_s=en['planned_contact_ms'] / 1000.0)
    info = dict(frames=nf, eye_frames=int(len(ei)), t_last_ms=t_last, root_vs_qpos_max_mm=root_err,
                axis_orders=[list(o) for o in orders])
    log(f'export build: seed {run["walk_seed"]}: {nf} frames, eye {len(ei)}, root vs qpos {root_err:.2e} mm')
    return rec, lvl, info


def dumps(obj):
    s = json.dumps(obj, separators=(',', ':'))
    assert AT not in s, 'no at-sign in saved text'
    return s


def write(rec, lvl, od, base, lvl_name, P, max_bytes=45 * 2 ** 20):
    """Writes rec (split into parts if needed), the level file; returns the file list."""
    os.makedirs(od, exist_ok=True)
    out = []
    s = dumps(rec)
    if len(s) <= max_bytes:
        p = f'{od}/{base}.json'
        open(p, 'w').write(s)
        out.append(os.path.basename(p))
    else:
        fr = rec['frames']
        head = dict(rec)
        head['frames'] = []
        nparts = int(math.ceil(len(s) / max_bytes)) + 1
        per = int(math.ceil(len(fr) / nparts))
        for i in range(nparts):
            part = dict(head) if i == 0 else dict(format='flylevel-recording-part', version=1, part=i + 1)
            part['frames'] = fr[i * per:(i + 1) * per]
            part['part'], part['parts'] = i + 1, nparts
            p = f'{od}/{base}_part{i + 1}.json'
            open(p, 'w').write(dumps(part))
            out.append(os.path.basename(p))
    p = f'{od}/{lvl_name}'
    open(p, 'w').write(json.dumps(lvl, indent=1).replace(AT, '[at]'))
    out.append(os.path.basename(p))
    return out
