"""Level run L3: local finalize step (light; no analysis of its own; ours). Written after the plan's scripts and before
any result existed. It
  1. runs summarize_l3.main (the pre-registered analysis) on ../out -> ../summary.json;
  2. copies the four clip runs' recordings, level files and previews from ../out to run3/ (md5-checked copies);
  3. checks every recording against RECORDING_FORMAT.txt's structure plus run 3's fields (export_l3.check_recording_l3)
     and that each saved text file outside scripts/ has no at-sign;
  4. recomputes the mapping (F/B/S and the command) of every run from its recorded spike times, with the loop's chunk
     timing, and compares with the logged values (rounded to 0.1 Hz); checks the applied command (arm E = mapping, arm
     F = forward 1.0);
  5. recomputes, from the per-run contact logs, every coin's input bins (tasting contacts shifted by one bin, until the
     coin is used up) and compares them with the logged input windows; checks every run's danger-cell drive sum is 0;
  6. writes ../results.json (verdict, key numbers, checks, the md5 of every file).

    py -I finalize_l3.py
"""
import glob
import hashlib
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
OUTD = os.path.join(BASE, 'out')
sys.path.insert(0, HERE)
AT = chr(64)


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def mapping_recheck(P, path):
    """Recount F/B/S from the spike times with the loop's brain lag; compare with the logged 10 ms values; the applied
    command."""
    import level_l2 as LL
    import mapping_w2 as MW
    MP = P['walking']['mapping']
    J = json.load(open(path))
    T = int(P['runs']['T_max_ms'])
    nch = int(math.floor(T / 1.8 + 1e-9))
    last = np.asarray(LL.SparseChunks(T, 1.8, nch).last)
    out = dict(runs=0, decisions=0, rate_mismatch=0, command_mismatch=0, applied_mismatch=0)
    for r, sp in zip(J['runs'], J['spikes']):
        d = r['d10']
        t = np.asarray(d['t_ms'], float)
        dec_j = np.searchsorted(last, t - 1.0, side='right')          # chunks with last bin <= k = t - 1
        rates = {}
        for g, cells in (('F', MP['F_cells']), ('B', MP['B_cells']), ('S', MP['S_cells'])):
            st = np.array(sorted(x for c in cells for x in sp.get(c, [])), float)
            q = np.round(st / 0.1).astype(np.int64)
            jj = q // 18
            hi = np.round(t / 0.1).astype(np.int64)
            cnt = np.array([int(((q >= h - 999) & (q <= h) & (jj < dj)).sum()) for h, dj in zip(hi, dec_j)])
            rates[g] = cnt / 0.1
            out['rate_mismatch'] += int((np.abs(rates[g] - np.asarray(d[g], float)) > 0.051).sum())
        mode, frac = MW.decide(rates['F'], rates['B'], rates['S'], MP['thresholds'])
        out['command_mismatch'] += int((mode != np.asarray(d['map_mode'])).sum())
        am = np.asarray(d['mode'])
        if r['arm'] == 'F':
            out['applied_mismatch'] += int((am != 1).sum() + (np.abs(np.asarray(d['frac'], float) - 1.0) > 1e-9).sum())
        else:
            out['applied_mismatch'] += int((am != np.asarray(d['map_mode'])).sum())
        out['runs'] += 1
        out['decisions'] += len(t)
    return out


def coin_input_recheck(path):
    """From each coin's per-geom contact log: the bins with a mouthpart / tarsus contact, shifted by one bin and cut at
    the used-up bin and at the loop's last bin, must equal the logged input windows; the clock must equal the input
    bins; every run's danger drive is 0."""
    import summarize_l3 as SU
    J = json.load(open(path))
    out = dict(runs=0, coins_checked=0, input_bin_mismatch=0, clock_mismatch=0, danger_drive_nonzero_runs=0,
               contact_bins_mouth=0, contact_bins_leg=0, contact_bins_antenna=0, contact_bins_other=0)
    for r in J['runs']:
        out['runs'] += 1
        if r['danger_drive_sum'] != 0.0:
            out['danger_drive_nonzero_runs'] += 1
        T = int(r['d10']['t_ms'][-1]) if r['d10']['t_ms'] else 0
        for c in r['coins']:
            if not c['placed']:
                continue
            out['coins_checked'] += 1
            ku = c['used_up_ms']
            exp = {'mouth': set(), 'leg': set()}
            for g_, iv in c['contacts'].items():
                p = SU.part_of(g_)
                for a, b in iv:
                    out[f'contact_bins_{p}'] += b - a
                    if p in exp:
                        for k in range(a, b):
                            if (ku is None or k + 1 < ku) and k + 1 < T:
                                exp[p].add(k + 1)
            got = {'mouth': set(), 'leg': set()}
            for kind, a, b in c['inputs']:
                got[kind].update(range(a, b))
            for kind in ('mouth', 'leg'):
                out['input_bin_mismatch'] += len(exp[kind] ^ got[kind])
            if len(got['mouth'] | got['leg']) != c['taste_ms']:
                out['clock_mismatch'] += 1
    return out


def main():
    import export_l3 as EX3
    import summarize_l3 as SU
    P = json.load(open(os.path.join(BASE, 'run_plan.json')))
    S = SU.main(OUTD, BASE)
    res = dict(what='Level run L3 results (finalize_l3.py): the verdict and pointers; the numbers are in summary.json',
               verdict=S.get('verdict'))
    copied = {}
    for seed in P['clip_rule']['seeds']:
        for p in glob.glob(os.path.join(OUTD, f'rec_seed{seed}_*.json')) + \
                glob.glob(os.path.join(OUTD, f'level_run3_seed{seed}.json')) + \
                glob.glob(os.path.join(OUTD, f'preview_seed{seed}_*.mp4')):
            dst = os.path.join(BASE, os.path.basename(p))
            shutil.copyfile(p, dst)
            assert md5(dst) == md5(p)
            copied[os.path.basename(p)] = dict(md5=md5(dst), bytes=os.path.getsize(dst))
    res['clip_files'] = copied
    chk = {}
    for p in sorted(glob.glob(os.path.join(BASE, 'rec_seed*.json'))):
        rec = json.load(open(p))
        chk[os.path.basename(p)] = EX3.check_recording_l3(rec, len(rec['eye']['columns']['side']), P)
    res['recording_checks'] = chk
    rm, ci = {}, {}
    for p in sorted(glob.glob(os.path.join(OUTD, 'per_run_*.json'))):
        rm[os.path.basename(p)] = mapping_recheck(P, p)
        ci[os.path.basename(p)] = coin_input_recheck(p)
    res['mapping_recheck'] = rm
    res['coin_input_recheck'] = ci
    bad_at = []
    for p in glob.glob(os.path.join(BASE, '**', '*'), recursive=True):
        if os.path.isfile(p) and p.endswith(('.json', '.txt')) and os.sep + 'scripts' + os.sep not in p:
            if AT in open(p, encoding='utf-8', errors='replace').read():
                bad_at.append(os.path.relpath(p, BASE))
    res['text_files_with_at_sign'] = bad_at
    res['md5'] = {os.path.relpath(p, BASE).replace(os.sep, '/'): md5(p)
                  for p in sorted(glob.glob(os.path.join(BASE, '**', '*'), recursive=True))
                  if os.path.isfile(p) and '__pycache__' not in p and os.path.basename(p) != 'results.json'}
    txt = json.dumps(res, indent=1, default=str)
    assert AT not in txt
    open(os.path.join(BASE, 'results.json'), 'w', encoding='utf-8').write(txt)
    print('results.json written; verdict', (res['verdict'] or {}).get('verdict'), (res['verdict'] or {}).get('failed'),
          'mapping recheck', rm, 'coin input recheck', ci, 'at-sign files', bad_at)


if __name__ == '__main__':
    main()
