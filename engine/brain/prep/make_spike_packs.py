"""Extra spike packs for the BR-D/E/F/H takes, built from data the project already has (small; runs locally).

    py -I tool/prep/make_spike_packs.py <project root>

Writes tool/assets/spikes_<name>.brp (BRP1, the same layout as the activity packs: ptr u4 [166701], t f4 ms, CSR in
graph-row order) and tool/assets/EXTRA_PACKS.json (sources, md5s, honesty notes). Nothing here is simulated:

  rec88201     game/recordings/run2/rec_seed88201_armB_real.json spike_times: the recorded run's own read-out
               channels (GF, DNg100, stop cells, MN9) on their cells. Its LC4/LPLC2 channels are population sums
               (which cell fired was not recorded): each population spike is drawn on ONE cell of its population,
               picked by a seeded hash (cell choice illustrative, count and timing real).
  rec89001     game/recordings/run3/rec_seed89001_armE_real.json (round three, real wiring), the same way, plus our
               coin input: in each recorded sugar_on window (kind mouth / leg) every mouthpart sugar cell (LB3b + LB3c,
               34) or leg sugar cell (LgLG4, 43) gets input spikes at our rule's 200 Hz. The run's own random input
               draws were not saved, so these are re-drawn (seeded Poisson, same rate and windows).
  w2w16        research/tests/brain_walk_W2/out/per_episode_w2.json, world 16 (scene S2_scenery, the episode the
               V-16 clip clip_scenery_start shows): its recorded channels (DNg100, GF, ...) on their cells.
  testNq2t0    research/tests/vnc_rhythm_N/out/n_spk_q2_real.npz, replicate 0 (stripes, real wiring; the trial the
               kit's G15 lanes plot): DNg100, all 381 leg motor neurons and the 36 rhythm-circuit cells, every spike.
"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brp  # noqa: E402

TOOL = os.path.dirname(HERE)
ASSETS = os.path.join(TOOL, 'assets')
N = 166700
DATA = json.load(open(os.path.join(ASSETS, 'data.json'), encoding='utf-8'))
G = DATA['groups']
ONE = {'GF_L': 'GF_L', 'GF_R': 'GF_R', 'DNg100_L': 'DNg100_L', 'DNg100_R': 'DNg100_R', 'MN9_L': 'MN9_L', 'MN9_R': 'MN9_R',
       'Foxglove_L': 'Foxglove_L', 'Foxglove_R': 'Foxglove_R', 'Bluebell_L': 'Bluebell_L', 'Bluebell_R': 'Bluebell_R',
       'P9_L': 'P9_L', 'P9_R': 'P9_R'}
POP = {'LPLC2_L': 'LPLC2_L', 'LPLC2_R': 'LPLC2_R', 'LC4_L': 'LC4_L', 'LC4_R': 'LC4_R'}


def h32(*xs):
    h = hashlib.md5(('|'.join(str(x) for x in xs)).encode()).digest()
    return int.from_bytes(h[:4], 'little')


def pack(name, per_row, meta):
    """per_row: {row: [ms, ...]} -> CSR pack"""
    cnt = np.zeros(N, np.int64)
    for r, v in per_row.items():
        cnt[r] = len(v)
    ptr = np.zeros(N + 1, np.uint32)
    ptr[1:] = np.cumsum(cnt)
    t = np.zeros(int(ptr[-1]), np.float32)
    for r, v in per_row.items():
        t[ptr[r]:ptr[r + 1]] = np.sort(np.asarray(v, np.float64)).astype(np.float32)
    path = os.path.join(ASSETS, 'spikes_%s.brp' % name)
    end = float(t.max()) if len(t) else 0.0
    brp.write(path, {'ptr': ptr, 't': t}, {'run': name, 'sim_end_ms': end, 'meta': meta})
    m = hashlib.md5(open(path, 'rb').read()).hexdigest()
    print('%-10s %7d spikes in %4d neurons -> %s (%d B, md5 %s)' % (name, len(t), int((cnt > 0).sum()), os.path.basename(path),
                                                                      os.path.getsize(path), m))
    return {'file': os.path.basename(path), 'md5': m, 'bytes': os.path.getsize(path), 'spikes': int(len(t)),
            'neurons': int((cnt > 0).sum()), 'meta': meta}


def from_recording(path, tag):
    rec = json.load(open(path, encoding='utf-8'))
    st = rec['spike_times']
    per = {}
    notes = []
    for ch, g in ONE.items():
        if ch in st and st[ch]:
            per.setdefault(G[g]['idx'][0], []).extend(1000.0 * x for x in st[ch])
    for ch, g in POP.items():
        cells = G[g]['idx']
        for j, x in enumerate(st.get(ch, [])):
            r = cells[h32(tag, ch, j) % len(cells)]
            per.setdefault(r, []).append(1000.0 * x)
        if st.get(ch):
            notes.append('%s: %d population spikes, each drawn on one of its %d cells (seeded hash; which cell is illustrative)'
                         % (ch, len(st[ch]), len(cells)))
    return rec, per, notes


out = {}
# ---------------------------------------------------------------------------------------------------- rec88201
rec, per, notes = from_recording(os.path.join(ROOT, 'game/recordings/run2/rec_seed88201_armB_real.json'), 'rec88201')
out['rec88201'] = pack('rec88201', per, {'label': 'level run 2, seed 88201 (arm B, real wiring): the recording\'s own spike_times',
                                         'source': 'game/recordings/run2/rec_seed88201_armB_real.json', 'notes': notes})
# ---------------------------------------------------------------------------------------------------- rec89001
rec, per, notes = from_recording(os.path.join(ROOT, 'game/recordings/run3/rec_seed89001_armE_real.json'), 'rec89001')
rng = np.random.default_rng(89001)
wins = {'mouth': [], 'leg': []}
open_ = {}
for e in sorted([e for e in rec['events'] if e.get('type') in ('sugar_on', 'sugar_off')], key=lambda e: e['t']):
    k = e['kind']
    if e['type'] == 'sugar_on':
        open_[k] = e['t']
    elif k in open_:
        wins[k].append((open_.pop(k), e['t']))
cells = {'mouth': G['mouth_sugar_L']['idx'] + G['mouth_sugar_R']['idx'], 'leg': G['leg_sugar_L']['idx'] + G['leg_sugar_R']['idx']}
for k, ws in wins.items():
    for (a, b) in ws:
        a1 = a + 0.001          # "from the next 1 ms bin"
        for r in cells[k]:
            n = rng.poisson(200.0 * max(0.0, b - a1))
            per.setdefault(r, []).extend((1000.0 * rng.uniform(a1, b, n)).tolist())
notes.append('our coin input re-drawn: 200 Hz Poisson into each mouthpart (34) / leg (43) sugar cell inside the recorded '
             'sugar_on windows (mouth %d windows, leg %d windows); the run\'s own random draws were not saved' %
             (len(wins['mouth']), len(wins['leg'])))
out['rec89001'] = pack('rec89001', per, {'label': 'level run 3 (round three), seed 89001 (arm E, real wiring): the recording\'s '
                                                  'own spike_times + our sugar input re-drawn in its recorded windows',
                                         'source': 'game/recordings/run3/rec_seed89001_armE_real.json', 'notes': notes,
                                         'sugar_windows_s': {k: [[round(a, 4), round(b, 4)] for a, b in v] for k, v in wins.items()}})
# ---------------------------------------------------------------------------------------------------- W2 world 16
pe = json.load(open(os.path.join(ROOT, 'research/tests/brain_walk_W2/out/per_episode_w2.json'), encoding='utf-8'))
ep = [e for e in pe['episodes'] if e['world'] == 16][0]
assert ep['scene'] == 'S2_scenery' and ep['walk_seed'] == 89001
per = {}
for ch, v in ep['spikes'].items():
    if ch in ONE and v:
        per.setdefault(G[ONE[ch]]['idx'][0], []).extend(v)
out['w2w16'] = pack('w2w16', per, {'label': 'test W2, world 16 (S2 moving scenery, walk seed 89001, brain A): the episode the '
                                            'V-16 clip clip_scenery_start shows; its recorded read-out spikes (ms)',
                                   'source': 'research/tests/brain_walk_W2/out/per_episode_w2.json (world 16)',
                                   'notes': ['clip time = sim time (the clip is real time); DNg100 L first spike 768.2 ms, '
                                             'R 772.2 ms; the walking program starts at 770 ms']})
# ---------------------------------------------------------------------------------------------------- test N q2 t0
res = json.load(open(os.path.join(ROOT, 'research/tests/vnc_rhythm_N/out/n_results.json'), encoding='utf-8'))
recd = res['check']['recorded']
z = np.load(os.path.join(ROOT, 'research/tests/vnc_rhythm_N/out/n_spk_q2_real.npz'))
m = z['trial'] == 0
per = {}
for c, s in zip(z['cell'][m], z['step'][m]):
    per.setdefault(int(recd[int(c)]['idx']), []).append(0.1 * float(s))
legs = {}
for c in recd:
    if c['kind'] == 'MN':
        legs.setdefault(c['leg'], []).append(c['idx'])
out['testNq2t0'] = pack('testNq2t0', per, {'label': 'test N, Q2 (moving stripes 0.5-1.5 s, real wiring), replicate 0: DNg100, the '
                                                    '381 leg motor neurons and 36 rhythm-circuit cells, every spike',
                                           'source': 'research/tests/vnc_rhythm_N/out/n_spk_q2_real.npz (trial 0) + '
                                                     'out/n_results.json check.recorded (cell -> graph row)',
                                           'legs_rows': {k: len(v) for k, v in legs.items()}})
json.dump(out, open(os.path.join(ASSETS, 'EXTRA_PACKS.json'), 'w', encoding='utf-8'), indent=1)
print('wrote EXTRA_PACKS.json')
