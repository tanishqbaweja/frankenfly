"""Pick the neurons the brain renderer draws as real skeleton fibres (light, runs locally in a second).

    py -I tool/prep/select_neurons.py <project root> <out selection.json>

Reads (read-only) research/visuals/activity: map/groups.json, map/neurons_positions.npz, the runs' spike files,
paths_best_*.json and map/subgraph_escape.json. Writes the selection: every neuron's graph row, bodyId and why it is in.

Sets (a neuron can be in several):
  fired   every neuron NOT driven by our inputs that fires in run a, b, d or the closed-loop re-run of 88001
  groups  every named group in groups.json except the 13,579 T4/T5 motion cells (their column 1385 is kept)
  paths   every neuron on a best input path (runs a, d, closed loop 88001)
  escape  the escape-circuit subgraph used for BR-I (378 neurons)
  t4t5    1,200 of the T4/T5 cells that fire in run a (seeded draw), so the optic lobes carry travelling pulses
  texture 6,000 of the remaining neurons (seeded, uniform over the whole map), for the map's real fibre texture
"""
import json
import os
import sys

import numpy as np

ROOT = sys.argv[1]
OUT = sys.argv[2]
ACT = os.path.join(ROOT, 'research/visuals/activity')
rng = np.random.default_rng(20261104)

pos = np.load(os.path.join(ACT, 'map/neurons_positions.npz'))
body = pos['bodyId']
N = len(body)
G = json.load(open(os.path.join(ACT, 'map/groups.json'), encoding='utf-8'))['groups']

why = {}


def add(rows, tag):
    for r in rows:
        why.setdefault(int(r), set()).add(tag)


runs = ['runs/spikes_a_real_88001.npz', 'runs/spikes_b_scrambled_same_input.npz', 'runs/spikes_d_eyes_off_after_stripes.npz',
        'runs/closed_loop_reruns/spikes_closedloop_88001.npz']
role = None
fired_a = None
for i, r in enumerate(runs):
    s = np.load(os.path.join(ACT, r))
    assert np.array_equal(s['bodyId'], body)
    n = np.diff(s['ptr'])
    role = s['input_role']
    add(np.nonzero((n > 0) & (role == 0))[0], 'fired')
    if i == 0:
        fired_a = n > 0

for k, g in G.items():
    if k.startswith('T4T5_') and k != 'T4T5_column1385_R':
        continue
    add(g['idx'], 'groups')

for f in ['runs/paths_best_a_real_88001.json', 'runs/paths_best_d_eyes_off_after_stripes.json',
          'runs/closed_loop_reruns/paths_best_closedloop_88001.json']:
    P = json.load(open(os.path.join(ACT, f), encoding='utf-8'))
    for p in P['paths']:
        add([st['idx'] for st in p['steps']], 'paths')

sg = json.load(open(os.path.join(ACT, 'map/subgraph_escape.json'), encoding='utf-8'))
nodes = sg.get('nodes') or sg.get('neurons') or []
rows = []
for nd in nodes:
    if isinstance(nd, dict):
        if 'idx' in nd:
            rows.append(nd['idx'])
        elif 'bodyId' in nd:
            rows.append(int(np.searchsorted(body, nd['bodyId'])))
add(rows, 'escape')

t4 = np.nonzero((role == 1) & fired_a)[0]
add(rng.choice(t4, size=min(1200, len(t4)), replace=False), 't4t5')

rest = np.setdiff1d(np.arange(N), np.array(sorted(why.keys())))
rest = rest[role[rest] != 1]                       # T4/T5 texture comes from the t4t5 draw above
add(rng.choice(rest, size=6000, replace=False), 'texture')

rows = sorted(why.keys())
sel = {'what': 'neurons drawn as real skeleton fibres by the brain renderer (graph rows = activity npz order)',
       'counts': {}, 'neurons': []}
for t in ['fired', 'groups', 'paths', 'escape', 't4t5', 'texture']:
    sel['counts'][t] = sum(1 for r in rows if t in why[r])
sel['counts']['total'] = len(rows)
for r in rows:
    sel['neurons'].append([r, int(body[r]), ','.join(sorted(why[r]))])
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(sel, open(OUT, 'w', encoding='utf-8'), separators=(',', ':'))
print(json.dumps(sel['counts']))
print('escape nodes read:', len(nodes), 'keys of subgraph:', list(sg.keys())[:10])
