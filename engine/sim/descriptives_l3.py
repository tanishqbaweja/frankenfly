"""Level run L3: DESCRIPTIVE checks (written 2026-11-02 while the main loop was running, after the smoke test and BEFORE
any main result was downloaded or seen; tested only on the smoke records; not part of the pre-registered analysis,
which is summarize_l3.py, and not in run_plan.json's md5 lists). Light, local, numpy only; never runs a simulation. Ours.

Reads <src>/per_run_<arm>_<wiring>.json and <src>/compact_<arm>_<wiring>_ctl.npz. Writes <dst>. Every count uses
[0, run end] (the flagpole time, or the loop's end) unless it says otherwise.

  1. coin_detect      geom-bins of coin overlap by body part and by which test found them (amendment A1: both / MuJoCo
                      distance only / mesh vertex only)
  2. jump_rule        an independent rebuild of the jump rule from the online GF log (level run 2's rule: first GF spike
                      per walking enemy, 250 ms lock, 3 ms latency; no enemy = ignored), compared with the logged actions
  3. enemies          per triggered enemy: the first danger-cell (LPLC2 / LC4) spike on the enemy's side in its walk and
                      the enemy's angular size then; every GF spike in its walk relative to the contact reference (the
                      actual head/thorax contact, else the planned contact = trigger + 1000 ms); enemy-side danger-cell
                      spikes in the 300 ms before that reference; per arm and wiring: any GF in the walk, any GF before
                      the reference, the timing of the first GF
  4. coin_stop        arm E: for every tasted coin, the 10 ms decisions inside our sugar input (mouth input on; leg input
                      only): how many were STAND, and of those how many had S > 50 Hz (our stop clause) vs S <= 50 with
                      F = 0 (its walking neurons silent); F and S during the input
  5. gf_no_enemy      escape-neuron spikes with no enemy walking: side, walking or standing, during the drift
  6. eye_input        expected T4/T5 input (L + R, Hz) in 10 ms decisions commanded FORWARD vs STAND
  7. spikes           total read-out spikes per channel family, per arm and wiring

    py -I descriptives_l3.py <src folder> <out json>
"""
import json
import math
import os
import sys

import numpy as np

AT = chr(64)
STAND, FWD, BACK = 0, 1, -1
WALK_MS = 2000.0          # an enemy walks 1000 ms to the planned contact and 1000 ms on
LOCK_MS, LAT_MS = 250.0, 3.0


def desc(x):
    x = np.asarray([float(v) for v in x if v is not None], float)
    if len(x) == 0:
        return dict(n=0)
    return dict(n=int(len(x)), median=round(float(np.median(x)), 2), q25=round(float(np.percentile(x, 25)), 2),
                q75=round(float(np.percentile(x, 75)), 2), min=round(float(x.min()), 2), max=round(float(x.max()), 2))


def load(src, arm, wiring):
    p = os.path.join(src, f'per_run_{arm}_{wiring}.json')
    if not os.path.exists(p):
        return None, None
    J = json.load(open(p))
    Z = np.load(os.path.join(src, f'compact_{arm}_{wiring}_ctl.npz'))
    return J, Z


def walk_windows(r):
    return [(e['id'], float(e['trigger_ms']), float(e['trigger_ms']) + WALK_MS) for e in r['enemies'] if e['triggered']]


def jump_rule(r):
    wins = walk_windows(r)
    last_onset = -1e18
    answered = set()
    mism, rebuilt = [], []
    for g in r['gf_log']:
        k = float(g['k'])
        walking = [(eid, a) for eid, a, b in wins if a <= k < b]
        cur = max(walking, key=lambda x: x[1])[0] if walking else None
        t = float(g['t_ms'])
        if cur is None:
            act = 'ignored_no_enemy'
        elif t < last_onset + LOCK_MS:
            act = 'ignored_during_jump'
        elif cur in answered:
            act = 'ignored_same_enemy'
        else:
            act = 'jump'
            answered.add(cur)
            last_onset = t + LAT_MS
            rebuilt.append(round(t + LAT_MS, 2))
        if act != g['action']:
            mism.append(dict(t_ms=t, logged=g['action'], rebuilt=act))
    logged = [round(float(j['onset_ms']), 2) for j in r['jumps']]
    return dict(calls=len(r['gf_log']), mismatches=mism, jumps_logged=len(logged), jumps_rebuilt=len(rebuilt),
                onsets_equal=bool(len(logged) == len(rebuilt) and all(abs(a - b) < 0.011 for a, b in zip(logged, rebuilt))),
                no_enemy_jumps=sum(1 for j in r['jumps'] if j.get('no_enemy')))


def enemy_rows(r, sp, Z, zi):
    rows = []
    th = Z['theta'][zi]                       # [T, E] rad, NaN when the enemy is not walking
    for ei, e in enumerate(r['enemies']):
        if not e['triggered']:
            continue
        k0 = float(e['trigger_ms'])
        ref = float(e['contact_ms']) if e['hit'] else float(e['planned_contact_ms'])
        side = e['side']
        loom = sorted(x for nm in (f'LPLC2_{side}', f'LC4_{side}') for x in sp.get(nm, []) if k0 <= x < k0 + WALK_MS)
        gfs = sorted(x for nm in ('GF_L', 'GF_R') for x in sp.get(nm, []) if k0 <= x < k0 + WALK_MS)

        def theta_at(t):
            kk = int(min(max(math.floor(t - 0.5), 0), th.shape[0] - 1))
            v = th[kk, ei]
            return None if not np.isfinite(v) else round(float(np.degrees(v)), 1)

        row = dict(seed=r['walk_seed'], id=e['id'], side=side, hit=bool(e['hit']), jumped=bool(e['jumped']),
                   trigger_ms=k0, reference_ms=round(ref, 2), reference='contact' if e['hit'] else 'planned contact',
                   first_danger_spike_after_trigger_ms=(round(loom[0] - k0, 1) if loom else None),
                   first_danger_spike_before_reference_ms=(round(ref - loom[0], 1) if loom else None),
                   theta_at_first_danger_spike_deg=(theta_at(loom[0]) if loom else None),
                   danger_spikes_in_walk=len(loom),
                   danger_spikes_300ms_before_reference=sum(1 for x in loom if ref - 300.0 <= x < ref),
                   gf_spikes_in_walk=len(gfs),
                   gf_minus_reference_ms=[round(x - ref, 1) for x in gfs],
                   first_gf_before_reference_ms=(round(ref - gfs[0], 1) if gfs else None),
                   theta_at_first_gf_deg=(theta_at(gfs[0]) if gfs else None),
                   theta_at_contact_deg=(round(float(e['theta_at_contact_deg']), 1) if e.get('theta_at_contact_deg') is not None else None))
        rows.append(row)
    return rows


def coin_stop(r):
    d = r['d10']
    t = np.asarray(d['t_ms'], float)
    mode = np.asarray(d['mode'], int)
    F = np.asarray(d['F'], float)
    S = np.asarray(d['S'], float)
    out = []
    for c in r['coins']:
        if not c['tasted']:
            continue
        mouth = [(a, b) for k, a, b in c['inputs'] if k == 'mouth']
        leg = [(a, b) for k, a, b in c['inputs'] if k == 'leg']

        def sel(ivs):
            # decision t applies to [t, t + 10): count it when our input was on at t - 1 (the bin before the decision,
            # whose spikes the mapping can already have seen) ... simply: t inside an input interval
            m = np.zeros(len(t), bool)
            for a, b in ivs:
                m |= (t >= a) & (t < b)
            return m
        mm = sel(mouth)
        ml = sel(leg) & ~mm
        row = dict(seed=r['walk_seed'], id=c['id'], first_taste_parts=c['first_taste_parts'])
        for nm, m in (('mouth_on', mm), ('leg_only', ml)):
            st = m & (mode == STAND)
            row[nm] = dict(decisions=int(m.sum()), stand=int(st.sum()), stand_S_above_50=int((st & (S > 50)).sum()),
                           stand_F0_S_le_50=int((st & (S <= 50) & (F == 0)).sum()),
                           F_median=(round(float(np.median(F[m])), 1) if m.any() else None),
                           S_median=(round(float(np.median(S[m])), 1) if m.any() else None))
        out.append(row)
    return out


def main(src, outp):
    res = dict(what='Level run L3 DESCRIPTIVE checks (descriptives_l3.py; not part of the pre-registered analysis)',
               src=os.path.abspath(src).replace(os.sep, '/').split('/recordings/')[-1])
    res['coin_detect'], res['jump_rule'], res['enemies'], res['coin_stop'] = {}, {}, {}, {}
    res['gf_no_enemy'], res['eye_input'], res['spikes'] = {}, {}, {}
    for arm in ('E', 'F'):
        for wiring in ('real', 'scrambled'):
            J, Z = load(src, arm, wiring)
            if J is None:
                continue
            key = f'{arm}_{wiring}'
            zw = list(np.asarray(Z['world']).tolist())
            cd = {p: dict(both=0, mj=0, vertex=0) for p in ('mouth', 'leg', 'antenna', 'other')}
            jr = dict(calls=0, mismatches=0, jumps_logged=0, jumps_rebuilt=0, onsets_equal_runs=0, runs=0, no_enemy_jumps=0)
            erows, crows, ne = [], [], []
            ein = dict(forward=[], stand=[])
            sp_tot = {}
            for r, sp in zip(J['runs'], J['spikes']):
                end = float(r['end_ms'])
                for p, v in (r.get('coin_detect') or {}).items():
                    for kd, n in v.items():
                        cd[p][kd] += int(n)
                j = jump_rule(r)
                jr['runs'] += 1
                jr['calls'] += j['calls']
                jr['mismatches'] += len(j['mismatches'])
                jr['jumps_logged'] += j['jumps_logged']
                jr['jumps_rebuilt'] += j['jumps_rebuilt']
                jr['onsets_equal_runs'] += int(j['onsets_equal'])
                jr['no_enemy_jumps'] += j['no_enemy_jumps']
                erows += enemy_rows(r, sp, Z, zw.index(r['world']))
                if arm == 'E':
                    crows += coin_stop(r)
                d = r['d10']
                t = np.asarray(d['t_ms'], float)
                mode = np.asarray(d['mode'], int)
                for g in r['gf_spikes']:
                    if g['no_enemy'] and g['t_ms'] <= end:
                        i = int(np.searchsorted(t, g['t_ms'], side='right')) - 1
                        drift = any(a <= g['t_ms'] < b for a, b in r['drift_windows_ms'])
                        ne.append(dict(seed=r['walk_seed'], t_ms=g['t_ms'], side=g['side'],
                                       walking=bool(i >= 0 and mode[i] != STAND), drift=bool(drift)))
                eye = np.asarray(d['eye_in_hz'], float).sum(1) if len(d['eye_in_hz']) else np.zeros(0)
                keep = t <= end
                if len(eye):
                    ein['forward'] += eye[keep & (mode == FWD)].tolist()
                    ein['stand'] += eye[keep & (mode == STAND) & (t > 100)].tolist()
                for ch, n in r['n_spikes'].items():
                    fam = ch.rsplit('_', 1)[0]
                    sp_tot[fam] = sp_tot.get(fam, 0) + int(n)
            res['coin_detect'][key] = cd
            res['jump_rule'][key] = jr
            hits = [x for x in erows if x['hit']]
            clears = [x for x in erows if not x['hit']]
            res['enemies'][key] = dict(
                triggered=len(erows), hits=len(hits), clears=len(clears),
                any_gf_in_walk=sum(1 for x in erows if x['gf_spikes_in_walk'] > 0),
                any_gf_before_reference=sum(1 for x in erows if x['first_gf_before_reference_ms'] is not None
                                            and x['first_gf_before_reference_ms'] > 0),
                hits_with_gf_before_contact=sum(1 for x in hits if x['first_gf_before_reference_ms'] is not None
                                                and x['first_gf_before_reference_ms'] > 0),
                first_gf_before_reference_ms=desc([x['first_gf_before_reference_ms'] for x in erows]),
                theta_at_first_gf_deg=desc([x['theta_at_first_gf_deg'] for x in erows]),
                theta_at_contact_deg_hits=desc([x['theta_at_contact_deg'] for x in hits]),
                danger_spikes_in_walk=desc([x['danger_spikes_in_walk'] for x in erows]),
                danger_spikes_300ms_before_reference=desc([x['danger_spikes_300ms_before_reference'] for x in erows]),
                first_danger_spike_before_reference_ms=desc([x['first_danger_spike_before_reference_ms'] for x in erows]),
                theta_at_first_danger_spike_deg=desc([x['theta_at_first_danger_spike_deg'] for x in erows]),
                by_side={sd: dict(n=sum(1 for x in erows if x['side'] == sd),
                                  any_gf_before_reference=sum(1 for x in erows if x['side'] == sd
                                                              and x['first_gf_before_reference_ms'] is not None
                                                              and x['first_gf_before_reference_ms'] > 0),
                                  danger_spikes_in_walk=desc([x['danger_spikes_in_walk'] for x in erows if x['side'] == sd]))
                         for sd in ('L', 'R')},
                rows=erows)
            if arm == 'E':
                tot = {}
                for nm in ('mouth_on', 'leg_only'):
                    tot[nm] = {k: sum(x[nm][k] for x in crows) for k in ('decisions', 'stand', 'stand_S_above_50', 'stand_F0_S_le_50')}
                    tot[nm]['F_median_of_coins'] = desc([x[nm]['F_median'] for x in crows])
                    tot[nm]['S_median_of_coins'] = desc([x[nm]['S_median'] for x in crows])
                res['coin_stop'][key] = dict(totals=tot, rows=crows)
            res['gf_no_enemy'][key] = dict(spikes=len(ne), right=sum(1 for x in ne if x['side'] == 'R'),
                                           while_walking=sum(1 for x in ne if x['walking']),
                                           during_drift=sum(1 for x in ne if x['drift']), rows=ne)
            res['eye_input'][key] = dict(forward_hz=desc(ein['forward']), stand_hz=desc(ein['stand']))
            res['spikes'][key] = dict(sorted(sp_tot.items()))
    txt = json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    assert AT not in txt
    os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True)
    open(outp, 'w', encoding='utf-8').write(txt)
    print('wrote', outp)
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
