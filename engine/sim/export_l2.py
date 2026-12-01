"""Level run L2: export of one recorded run in the three.js replay's format (game/level/RECORDING_FORMAT.txt,
flylevel-recording v1). OURS. Every level-run-1 field comes from level run 1's export_l1.build (imported unchanged);
this module then adds or replaces the fields that are new in run 2:
  - spike_times / neuron_channels: also DNg100 L/R, P9, the four MDN cells, the stop/brake candidates (BRK x6,
    Foxglove L/R, Bluebell L/R), besides run 1's GF, MN9, LPLC2, LC4, DNp02, DNp11;
  - sky_drift: the moving-sky stimulus in full (drift windows, band geometry, stripe pattern, speed, direction, the
    ground texture), so the replay can draw what our optics rendered; per frame "sky" = the stripe displacement (deg);
  - walk_command: the walking command every 10 ms (forward 1 / backward -1 / stand 0, speed fraction, stepping
    frequency) with F, B and S (Hz) and our thresholds; per frame "walk" = [command, speed fraction] in force;
  - eye: the eye-column brightness AS OUR OPTICS RENDERED IT FOR THE BRAIN in this run (60 fps), i.e. the input of the
    motion detector that feeds the brain's T4/T5 cells (run 1's eye block was a display-only recomputation);
  - labels, provenance, neuron_info, level file name (level_run2_seed<seed>.json); QA events (drift start/end,
    walking/standing bouts, escape-neuron spikes with no enemy, which our jump rule ignores).
Runs on the runtime (export_l1.build needs MuJoCo and torch); check_recording() is pure Python.
"""
import base64
import json
import math

import numpy as np

AT = chr(64)
CH2 = ('GF_L', 'GF_R', 'DNg100_L', 'DNg100_R', 'P9_L', 'P9_R', 'MDN_L1', 'MDN_L2', 'MDN_R1', 'MDN_R2',
       'BRK_L1', 'BRK_L2', 'BRK_L3', 'BRK_R1', 'BRK_R2', 'BRK_R3', 'Foxglove_L', 'Foxglove_R', 'Bluebell_L', 'Bluebell_R',
       'MN9_L', 'MN9_R', 'LPLC2_L', 'LPLC2_R', 'LC4_L', 'LC4_R', 'DNp02_L', 'DNp02_R', 'DNp11_L', 'DNp11_R')


def command_at(d10, t_ms):
    """(mode, frac) in force at time t_ms: the decision taken at the last multiple of 10 ms <= t (stand before 10 ms)."""
    i = int(math.floor(t_ms / 10.0 + 1e-9)) - 1
    if i < 0 or i >= len(d10['mode']):
        return 0, 0.0
    return int(d10['mode'][i]), float(d10['frac'][i])


def bout_events(d10, t_end_ms, min_ms=200.0):
    """Walking / standing bouts (>= 200 ms of the same command) from the 10 ms decisions, as QA events."""
    import mapping_w2 as MW
    t = np.asarray(d10['t_ms'], float)
    m = np.asarray(d10['mode'], int)
    keep = t <= t_end_ms
    out = []
    for b in MW.bouts(m[keep], t[keep], min_ms):
        nm = {1: 'walk_forward_bout', -1: 'walk_backward_bout', 0: 'stand_bout'}[b['mode']]
        out.append(dict(t=round(b['start_ms'] / 1000.0, 5), type=nm, end_s=round(b['end_ms'] / 1000.0, 5),
                        note='our mapping\'s command held >= 200 ms (from its own neurons\' spikes)'))
    return out


def ground_block(P, frames):
    import veyes_w2 as VW
    GT = P['optics']['ground_texture']
    kxy, ph, a, lw = VW.ground_waves(int(GT['seed']), int(GT['n_waves']), tuple(GT['lambda_mm']), float(GT['lum_sd']))
    c, s = math.cos(frames.phi), math.sin(frames.phi)
    k_l = np.stack([c * kxy[:, 0] + s * kxy[:, 1], -s * kxy[:, 0] + c * kxy[:, 1]], 1)
    ph_l = ph + np.dot(kxy, frames.o_sim) - np.dot(k_l, frames.o_lvl)
    return dict(what=('our textured ground (test W2): luminance = clip(0.5 + sum_i a_i A_i cos(kx_i x + ky_i y + phase_i), '
                      '0, 1) at the ground point (x, y) a column looks at; A_i = the attenuation of wave i by the '
                      "column's 5 deg acceptance projected on the ground (far ground near the horizon is uniform 0.5)"),
                seed=int(GT['seed']), n_waves=int(GT['n_waves']), lambda_mm=list(GT['lambda_mm']), lum_sd=float(GT['lum_sd']),
                waves_level=[[round(float(k_l[i, 0]), 6), round(float(k_l[i, 1]), 6), round(float(ph_l[i]), 6),
                              round(float(a[i]), 6)] for i in range(len(a))],
                waves_level_fields=['kx (rad/mm, level frame)', 'ky', 'phase (rad)', 'amplitude a_i'])


def export_run(P, FV, FW, res, run, spk, w, eyes, d_local, od, log=print):
    import export_l1 as EX
    import level_l2 as LL
    import vbody as VB
    rec, lvl, info = EX.build(P, FV, res, run, spk, w, eyes, d_local, VB.make_world, log)
    seed, arm, wiring = int(run['walk_seed']), run['arm'], run['wiring']
    frames = res['frames']
    RC = P['recording']
    fps, efps = int(RC['fps']), int(RC['eye_fps'])
    k_stop = int(res['meta']['k_stop'])
    nf = int(info['frames'])
    t_last = float(info['t_last_ms'])
    SD = P['stimulus']
    wins = [tuple(x) for x in run['drift_windows_ms']]
    # ---- names, labels, provenance
    lname = f'level_run2_seed{seed}.json'
    rec['level'] = lname
    lvl['id'] = f'level_run2_seed{seed}'
    lvl['run_note'] = (f'The level of run seed {seed} (arm {arm}, {wiring} wiring): as level_run2.json (= level run 1\'s '
                       'level), with the coins where this run put them (on the fly\'s walking line, our coin rule) and '
                       'the enemies\' actual paths (our aim at the trigger).')
    Lb = P['labels']
    rec['labels'] = dict(Lb['on_screen'], **{'Moving sky': Lb['moving_sky'][arm],
                                             'Wiring': (Lb['scrambled'] if wiring == 'scrambled' else Lb['real'])})
    rec['provenance']['run'] = dict(walk_seed=seed, arm=arm, wiring=wiring, world=int(w), plan=P['title'])
    # ---- spikes: run 1's channels plus the walking, backing-up and stop/brake cells
    rec['neuron_channels'] = list(CH2)
    rec['spike_times'] = {ch: [round(t / 1000.0, 5) for t in spk.get(ch, [])] for ch in CH2}
    rec['neuron_info'] = P['recording']['neuron_info']
    # ---- the sky drift (our input)
    sh_frames = LL.band_shift(np.arange(nf) * 1000.0 / fps, wins, float(SD['speed_deg_s']))
    for f, fr in enumerate(rec['frames']):
        fr['sky'] = round(float(sh_frames[f]), 4)
        mo, fra = command_at(run['d10'], f * 1000.0 / fps)
        fr['walk'] = [mo, round(fra, 4)]
    O = P['optics']
    az_sim = float(FW['az_track_deg'])
    rec['sky_drift'] = dict(
        what=SD['what'], ours=True,
        windows_s=[[round(a / 1000.0, 4), round(b / 1000.0, 4)] for a, b in wins if a <= t_last],
        speed_deg_s=float(SD['speed_deg_s']), arm=arm, arm_rule=SD['arms'][arm],
        direction='toward larger u: front-to-back across both eyes (u = 0 straight ahead, 180 straight behind)',
        shift_formula='shift(t) = sum over the windows of speed x (clip(t, on, off) - on); 0 before the first drift, held between drifts; per frame: frames[i].sky (deg)',
        band=dict(elevation_deg=list(O['band']['elevation_deg']), period_deg=float(O['band']['period_deg']),
                  dark_deg=float(O['band']['period_deg']) * float(O['band']['dark_fraction']),
                  dark_luminance=0.0, bright_luminance=1.0, sky_luminance=float(O['sky']),
                  coordinate=O['band']['coordinate'],
                  dark_where='(u - shift) mod period in [0, period / 2): dark',
                  az_track_deg_sim=round(az_sim, 6), az_track_deg_level=round(az_sim - math.degrees(frames.phi), 6),
                  az_note=('the band is mirror-symmetric about this azimuth (test W2\'s track axis, kept unchanged); in '
                           f'the level frame it points {az_sim - math.degrees(frames.phi):.2f} deg left of +x'),
                  blur=O['band']['blur'] + '; the band\'s top edge: ndtr((60 - el) / sigma); sigma = 5 deg FWHM / 2.3548',
                  at_infinity='the sky is at infinity: the fly\'s translation does not move it, its rotation does'),
        horizon='L = (1 - cg) L_sky + cg L_ground, cg = ndtr(-elevation / sigma)',
        ground=ground_block(P, frames),
        enemies='dark spheres (luminance 0) of radius 6 mm while they walk; coins, blocks, pipes and scenery are not drawn')
    # ---- the walking command every 10 ms (our mapping of its own neurons)
    d10 = run['d10']
    nd = sum(1 for t in d10['t_ms'] if t <= t_last + 10.0)
    MP = P['walking']['mapping']
    rec['walk_command'] = dict(
        what=('our mapping: every 10 ms, the rates over the last 100 ms of F = DNg100 L + R + P9 L + R, B = the four MDN, '
              'S = Bluebell L/R + Foxglove L/R + the six BRK (Hz) give the command for the next 10 ms; the walking program '
              '(ours) then steps forward or backward at speed fraction x 12 Hz, or stands'),
        rule=MP['rule'], thresholds=MP['thresholds'], F_cells=MP['F_cells'], B_cells=MP['B_cells'], S_cells=MP['S_cells'],
        t=[round(float(x) / 1000.0, 3) for x in d10['t_ms'][:nd]], mode=d10['mode'][:nd], frac=d10['frac'][:nd],
        step_hz=[round(float(m) * float(fr) * 12.0, 3) for m, fr in zip(d10['mode'][:nd], d10['frac'][:nd])],
        F=d10['F'][:nd], B=d10['B'][:nd], S=d10['S'][:nd],
        fields=dict(t='decision time (s); the command applies during [t, t + 0.01)', mode='1 forward, -1 backward, 0 stand',
                    frac='speed fraction (forward min(1, F / 40 Hz); backward min(1, B / 50 Hz))',
                    step_hz='signed stepping frequency of our walking program', F='Hz', B='Hz', S='Hz'),
        full_speed_mm_s=dict(forward=float(FW['speed_forward_full_mm_s']), backward=float(FW['speed_backward_full_mm_s'])))
    # ---- the eye columns the brain saw (from the loop itself)
    ew = list(res['meta']['eye_worlds'])
    assert w in ew, 'this world has no recorded eye frames'
    iw = ew.index(w)
    n_e = int(info['eye_frames'])
    step = fps // efps
    tms = np.arange(nf) * 1000.0 / fps
    kb_all = np.clip(np.floor(tms).astype(int), 0, k_stop - 1)
    kbe = kb_all[np.arange(0, nf, step)]
    ef_bins = np.asarray(res['meta']['ef_bins'], np.int64)[:n_e]
    assert len(kbe) == n_e and np.array_equal(kbe, ef_bins), 'eye frame bins differ from the recording frames'
    E = res['eyerec'][iw]
    rec['eye'] = dict(
        what=('brightness of each eye column as our optics rendered it for the BRAIN in this run (test W2\'s scene: '
              'sky 1.0 with the striped band, textured ground, each walking enemy a dark sphere; coins, blocks and '
              'scenery not drawn). These columns feed our motion detector (2x its calibrated gain), whose output drives '
              'the brain\'s T4/T5 cells: the brain\'s only visual input, which switches its walking neuron on.'),
        t0=0.0, dt=1.0 / efps, n=n_e, encoding='base64 of uint8 per column (0-255 = brightness 0-1), column order = columns.side/az/el',
        frame_bin_ms=[int(x) for x in ef_bins], frame_bin_note='each frame is the 1 ms optics bin k (pose at k + 0.5 ms)',
        columns=dict(side=[int(x) for x in eyes.col_side], az=[round(float(x), 2) for x in eyes.col_az],
                     el=[round(float(x), 2) for x in eyes.col_el], side_code='0 = left eye, 1 = right eye',
                     az_note='deg, az > 0 = right (eye-model convention)'),
        frames=[base64.b64encode(np.asarray(E[i], np.uint8).tobytes()).decode('ascii') for i in range(n_e)])
    # ---- QA events
    ev = list(rec['events'])
    for a, b in wins:
        if a <= t_last:
            ev.append(dict(t=round(a / 1000.0, 5), type='drift_start', note='sky stripes start moving (our input)'))
        if b <= t_last:
            ev.append(dict(t=round(b / 1000.0, 5), type='drift_end', note='sky stripes stop'))
    for g_ in run['gf_spikes']:
        if g_['no_enemy'] and g_['t_ms'] <= t_last:
            ev.append(dict(t=round(g_['t_ms'] / 1000.0, 5), type='gf_no_enemy', side=g_['side'],
                           note='escape-neuron spike with no enemy in the scene; our jump rule ignores it (no jump)'))
    ev += bout_events(d10, t_last)
    ev.sort(key=lambda x: x['t'])
    rec['events'] = ev
    rec['frame'] = rec['frame'] + ' Sky band axis: see sky_drift.band.'
    files = EX.write(rec, lvl, od, f'rec_seed{seed}_arm{arm}_{wiring}', lname, P)
    chk = check_recording(rec, eyes.C, P)
    log(f'export l2: seed {seed} arm {arm} {wiring}: {nf} frames, eye {n_e}, walk_command {nd}, files {files}, check {chk}')
    return files, chk


def check_recording(rec, n_cols, P):
    """Structural check against RECORDING_FORMAT.txt plus the run-2 fields (pure Python)."""
    bad = []
    fr = rec['frames']
    if rec.get('format') != 'flylevel-recording' or rec.get('version') != 1 or rec.get('synthetic') is not False:
        bad.append('header')
    if rec['n_frames'] != len(fr):
        bad.append('n_frames')
    nj = len(rec['fly']['joint_names'])
    for i in range(0, len(fr), max(1, len(fr) // 50)):
        f = fr[i]
        if len(f['root']) != 7 or len(f['q']) != nj or len(f['enemies']) != len(rec['enemy_ids']) or \
                len(f['coins']) != len(rec['coin_ids']) or 'sky' not in f or len(f['walk']) != 2:
            bad.append(f'frame {i}')
            break
    e = rec['eye']
    if e['n'] != len(e['frames']) or any(len(base64.b64decode(x)) != n_cols for x in e['frames'][:3] + e['frames'][-3:]):
        bad.append('eye')
    wc = rec['walk_command']
    if not (len(wc['t']) == len(wc['mode']) == len(wc['frac']) == len(wc['F']) == len(wc['B']) == len(wc['S'])):
        bad.append('walk_command')
    if set(rec['spike_times']) != set(CH2):
        bad.append('spike channels')
    if AT in json.dumps(rec['labels']) + json.dumps(rec['provenance']):
        bad.append('at-sign')
    return dict(ok=not bad, bad=bad, frames=len(fr), eye_frames=e['n'], decisions=len(wc['t']))
