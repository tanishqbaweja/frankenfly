"""Level run L3: export of one recorded run in the three.js replay's format (game/level/RECORDING_FORMAT.txt,
flylevel-recording v1), level run 2's export with run 3's changes. OURS. Every level-run-1 field comes from level run
1's export_l1.build (imported unchanged); level run 2's fields come from the same code as export_l2.py (its helpers are
imported unchanged); this module then adds or replaces what is new in run 3:
  - coins: per-frame state 0 present / 1 tasting (a mouthpart or tarsus touches it and our sugar input is on in this
    1 ms bin) / 2 used up (0.5 s of tasting input, our game rule); coin_touch events at the first TASTING contact and
    coin_sugar_off events at the end of a coin's input (used up, or its last input bin);
  - per frame "taste" = [our input into each mouthpart sugar cell (Hz), into each leg sugar cell (Hz)] in force, and
    "contact" = [mouthparts, tarsi, antennae, other parts] (1 = that part overlaps a coin in this 1 ms bin);
  - per frame "drive" = [0, 0, mouthpart sugar Hz, leg sugar Hz]: the first two (level run 1-2's danger-cell drive) are
    always 0 in this run;
  - per frame "walk" = the command APPLIED to our walking program and "walk_mapping" = our mapping of its own neurons
    (the same in arm E; in arm F the walking program is always on and the mapping is only logged);
  - run-level coin_contacts (every contact by body part and geom, with times), sugar_inputs (every input window),
    coin_rule, danger_cells (the no-shortcut statement and this run's zero-drive check), arm and walking_program.
Runs on the runtime (export_l1.build needs MuJoCo and torch); check_recording_l3() is pure Python.
Amendment A1 (2026-11-02, before any result): only the two contact-definition texts name the A1 overlap test.
"""
import base64
import json
import math

import numpy as np

import export_l2 as EX2
import level_l3 as L3

AT = chr(64)
PART_FIELDS = ['mouthparts (c_haustellum)', 'tarsi (any leg)', 'antennae', 'other body parts']


def export_run(P, FV, FW, res, run, spk, w, eyes, d_local, od, log=print):
    import export_l1 as EX
    import level_l2 as LL
    import vbody as VB
    rec, lvl, info = EX.build(P, FV, res, run, spk, w, eyes, d_local, VB.make_world, log)
    game = res['game']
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
    lname = f'level_run3_seed{seed}.json'
    rec['level'] = lname
    lvl['id'] = f'level_run3_seed{seed}'
    lvl['run_note'] = (f'The level of run seed {seed} (arm {arm}, {wiring} wiring): as level_run3.json (= level run 1\'s '
                       'level with the coins at the height of run 3), with the coins where this run put them (on the '
                       'fly\'s walking line, our coin rule) and the enemies\' actual paths (our aim at the trigger).')
    Lb = P['labels']
    rec['labels'] = dict(Lb['on_screen'], **{'Walking': Lb['walking'][arm], 'Moving sky': Lb['moving_sky'],
                                             'Wiring': (Lb['scrambled'] if wiring == 'scrambled' else Lb['real'])})
    rec['provenance']['run'] = dict(walk_seed=seed, arm=arm, wiring=wiring, world=int(w), plan=P['title'])
    rec['arm'] = arm
    rec['walking_program'] = P['arms'][arm]['walking']
    # ---- spikes: run 2's channels
    rec['neuron_channels'] = list(EX2.CH2)
    rec['spike_times'] = {ch: [round(t / 1000.0, 5) for t in spk.get(ch, [])] for ch in EX2.CH2}
    rec['neuron_info'] = P['recording']['neuron_info']
    # ---- per frame: sky, applied and mapping commands, coin states, taste inputs, contacts by part
    T = k_stop
    cpart = np.zeros((T, len(L3.PARTS)), bool)
    for c in range(game.C):
        for g_, iv in game.contact_log[w][c].items():
            pi = L3.PARTS.index(L3.part_of(g_))
            for a, b in iv:
                cpart[int(a):min(int(b) + 1, T), pi] = True
    drv = res['arrays']['drive'][w]
    d10 = run['d10']
    dmap = dict(t_ms=d10['t_ms'], mode=d10['map_mode'], frac=d10['map_frac'])
    sh_frames = LL.band_shift(np.arange(nf) * 1000.0 / fps, wins, float(SD['speed_deg_s']))
    for f, fr in enumerate(rec['frames']):
        t = f * 1000.0 / fps
        kb = int(min(max(math.floor(t), 0), T - 1))
        fr['sky'] = round(float(sh_frames[f]), 4)
        mo, fra = EX2.command_at(d10, t)
        fr['walk'] = [mo, round(fra, 4)]
        mo2, fra2 = EX2.command_at(dmap, t)
        fr['walk_mapping'] = [mo2, round(fra2, 4)]
        fr['coins'] = [L3.coin_state_at(game, w, c, t) for c in range(game.C)]
        fr['taste'] = [round(float(drv[kb, 2]), 3), round(float(drv[kb, 3]), 3)]
        fr['contact'] = [int(x) for x in cpart[kb]]
    rec['coin_states'] = ('0 present (no tasting input from it now; also before our code places it: see coin_placed), '
                          '1 tasting: a mouthpart or tarsus overlaps it and our sugar input is on in this 1 ms bin, '
                          '2 used up (0.5 s of tasting input, our game rule; no input after that)')
    rec['drive_fields'] = ['our drive into each LEFT LC4/LPLC2 (danger) cell: always 0 in this run (no shortcut)',
                           'into each RIGHT LC4/LPLC2 (danger) cell: always 0 in this run (no shortcut)',
                           'into each mouthpart sugar cell (LB3b + LB3c, both sides), Hz: on while a mouthpart touches '
                           'a coin that is not used up (from the next 1 ms bin)',
                           'into each leg sugar cell (LgLG4, all 43, test W2\'s set), Hz: on while a tarsus touches a '
                           'coin that is not used up (from the next 1 ms bin)']
    rec['taste_fields'] = ['our input into each mouthpart sugar cell (Hz)', 'our input into each leg sugar cell (Hz)']
    rec['contact_fields'] = list(PART_FIELDS)
    rec['contact_note'] = ('1 = that body part overlaps a coin in this 1 ms bin (MuJoCo geom distance < 0, or a vertex of '
                           'the part\'s mesh inside the coin: amendment A1; the coin is a sensor volume and never pushes '
                           'the fly). Only mouthparts and tarsi switch on sugar cells (our game rule); antennae and other '
                           'parts switch on nothing.')
    rec['walk_mapping_note'] = ('per frame "walk" = the command applied to our walking program; "walk_mapping" = our '
                                'mapping of its own walking neurons. Arm E: the same. Arm F: our walking program is '
                                'always on (forward, full speed), the mapping is only logged.')
    # ---- the sky drift (our input), as level run 2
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
        ground=EX2.ground_block(P, frames),
        enemies='dark spheres (luminance 0) of radius 6 mm while they walk; coins, blocks, pipes and scenery are not drawn')
    # ---- the walking command every 10 ms (applied) and our mapping
    nd = sum(1 for t in d10['t_ms'] if t <= t_last + 10.0)
    MP = P['walking']['mapping']
    rec['walk_command'] = dict(
        what=('every 10 ms, the command applied to our walking program for the next 10 ms (mode, frac, step_hz). Arm E: '
              'our mapping of its own neurons (the rates over the last 100 ms of F = DNg100 L + R + P9 L + R, B = the four '
              'MDN, S = Bluebell L/R + Foxglove L/R + the six BRK). Arm F: always forward at full speed (our walking program '
              'always on); our mapping is still computed (mapping_mode, mapping_frac) but not applied'),
        arm=arm, rule=MP['rule'], thresholds=MP['thresholds'], F_cells=MP['F_cells'], B_cells=MP['B_cells'],
        S_cells=MP['S_cells'],
        t=[round(float(x) / 1000.0, 3) for x in d10['t_ms'][:nd]], mode=d10['mode'][:nd], frac=d10['frac'][:nd],
        step_hz=[round(float(m) * float(fr) * 12.0, 3) for m, fr in zip(d10['mode'][:nd], d10['frac'][:nd])],
        mapping_mode=d10['map_mode'][:nd], mapping_frac=d10['map_frac'][:nd],
        F=d10['F'][:nd], B=d10['B'][:nd], S=d10['S'][:nd],
        fields=dict(t='decision time (s); the command applies during [t, t + 0.01)', mode='1 forward, -1 backward, 0 stand',
                    frac='speed fraction', step_hz='signed stepping frequency of our walking program',
                    mapping_mode='our mapping\'s command (= mode in arm E)', F='Hz', B='Hz', S='Hz'),
        full_speed_mm_s=dict(forward=float(FW['speed_forward_full_mm_s']), backward=float(FW['speed_backward_full_mm_s'])))
    # ---- the eye columns the brain saw (from the loop itself), as level run 2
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
              'the brain\'s T4/T5 cells: the brain\'s only visual input. In this run our code does not drive its danger '
              'cells (LC4/LPLC2) at all: whatever reaches them comes through its own wiring from this input.'),
        t0=0.0, dt=1.0 / efps, n=n_e, encoding='base64 of uint8 per column (0-255 = brightness 0-1), column order = columns.side/az/el',
        frame_bin_ms=[int(x) for x in ef_bins], frame_bin_note='each frame is the 1 ms optics bin k (pose at k + 0.5 ms)',
        columns=dict(side=[int(x) for x in eyes.col_side], az=[round(float(x), 2) for x in eyes.col_az],
                     el=[round(float(x), 2) for x in eyes.col_el], side_code='0 = left eye, 1 = right eye',
                     az_note='deg, az > 0 = right (eye-model convention)'),
        frames=[base64.b64encode(np.asarray(E[i], np.uint8).tobytes()).decode('ascii') for i in range(n_e)])
    # ---- coins: every contact by body part, every sugar-input window
    cc_out = []
    for c in run['coins']:
        cc_out.append(dict(
            id=c['id'], placed_s=(None if c['placed_ms'] is None else round(c['placed_ms'] / 1000.0, 4)),
            position_level_mm=rec['coin_positions_level_mm'][int(c['id'][1:]) - 1], radius_mm=c['radius_mm'],
            first_contact_s=(None if c['first_contact_ms'] is None else round(c['first_contact_ms'] / 1000.0, 4)),
            first_contact_geoms=c['first_contact_geoms'],
            first_taste_s=(None if c['first_taste_ms'] is None else round(c['first_taste_ms'] / 1000.0, 4)),
            first_taste_parts=c['first_taste_parts'],
            taste_ms=c['taste_ms'], used_up_s=(None if c['used_up_ms'] is None else round(c['used_up_ms'] / 1000.0, 4)),
            contacts_s={g_: [[round(a / 1000.0, 4), round(b / 1000.0, 4)] for a, b in iv] for g_, iv in c['contacts'].items()},
            contacts_by_part_s={p: [[round(a / 1000.0, 4), round(b / 1000.0, 4)] for a, b in iv]
                                for p, iv in c['contact_intervals_by_part'].items()},
            min_dist_mm=c['min_dist_mm']))
    rec['coin_contacts'] = dict(
        what=('every contact between a coin and the fly, by geom and by body part, as intervals [start, end) in s of the '
              '1 ms bins in which MuJoCo\'s geom distance was < 0 or a vertex of the geom\'s mesh lay inside the coin '
              '(amendment A1; pose sampled after 6 of each bin\'s 10 physics steps)'),
        coins=cc_out)
    rec['sugar_inputs'] = dict(
        what='every window of our sugar input: kind (mouth = LB3b + LB3c both sides; leg = the 43 LgLG4), coin, [start, end) s',
        windows=[dict(kind=x['kind'], coin=x['coin'], start_s=round(x['start_ms'] / 1000.0, 4), end_s=round(x['end_ms'] / 1000.0, 4))
                 for x in run['sugar_inputs'] if x['start_ms'] <= t_last])
    rec['coin_rule'] = P['level_game']['coin_rule_l3']['rule']
    rec['danger_cells'] = dict(statement=P['no_shortcut']['statement'], drive_sum_this_run=float(run['danger_drive_sum']))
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
    for x in run['sugar_inputs']:
        if x['start_ms'] <= t_last:
            ev.append(dict(t=round(x['start_ms'] / 1000.0, 5), type='sugar_on', kind=x['kind'], id=x['coin'],
                           note='our sugar input on (a ' + ('mouthpart' if x['kind'] == 'mouth' else 'tarsus') + ' touches the coin)'))
            ev.append(dict(t=round(x['end_ms'] / 1000.0, 5), type='sugar_off', kind=x['kind'], id=x['coin']))
    for c in run['coins']:
        if c['tasted'] and not c['used_up'] and c['inputs']:
            ev.append(dict(t=round(max(b for _, a, b in c['inputs']) / 1000.0, 5), type='coin_sugar_off', id=c['id'],
                           used_up=False, note='the last input from this coin ended (not used up)'))
    ev += EX2.bout_events(d10, t_last)
    ev.sort(key=lambda x: x['t'])
    rec['events'] = ev
    rec['frame'] = rec['frame'] + ' Sky band axis: see sky_drift.band.'
    files = EX.write(rec, lvl, od, f'rec_seed{seed}_arm{arm}_{wiring}', lname, P)
    chk = check_recording_l3(rec, eyes.C, P)
    log(f'export l3: seed {seed} arm {arm} {wiring}: {nf} frames, eye {n_e}, walk_command {nd}, files {files}, check {chk}')
    return files, chk


def check_recording_l3(rec, n_cols, P):
    """Level run 2's structural check (export_l2.check_recording) plus run 3's fields (pure Python)."""
    c2 = EX2.check_recording(rec, n_cols, P)
    bad = list(c2['bad'])
    fr = rec['frames']
    for i in range(0, len(fr), max(1, len(fr) // 50)):
        f = fr[i]
        if len(f.get('taste', [])) != 2 or len(f.get('contact', [])) != 4 or len(f.get('walk_mapping', [])) != 2 or \
                len(f.get('drive', [])) != 4 or any(s not in (0, 1, 2) for s in f['coins']):
            bad.append(f'run-3 frame fields {i}')
            break
    if any(abs(float(f['drive'][0])) > 0 or abs(float(f['drive'][1])) > 0 for f in fr):
        bad.append('danger drive not zero')
    for k in ('coin_contacts', 'sugar_inputs', 'coin_rule', 'danger_cells', 'arm', 'walking_program'):
        if k not in rec:
            bad.append(k)
    if 'mapping_mode' not in rec['walk_command']:
        bad.append('walk_command mapping')
    if AT in json.dumps(dict(a=rec.get('coin_contacts'), b=rec.get('sugar_inputs'), c=rec.get('coin_rule'),
                             d=rec.get('danger_cells'), e=rec['labels'])):
        bad.append('at-sign')
    return dict(ok=not bad, bad=bad, frames=len(fr), eye_frames=rec['eye']['n'], decisions=len(rec['walk_command']['t']))
