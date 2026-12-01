"""MaleCNS v1.0 whole-CNS leaky integrate-and-fire experiments on top of sim.py (our PyTorch port of Shiu et al. 2024).

Written 2026-11-01 for the escape-circuit test, part 1 (looming-detector shortcut + taste). Runs on a Colab runtime
(T4 or CPU). Importable by later jobs (part 2: eyes-only input) with the same frozen settings:

    import mcns_lib as L
    g, N = L.get_graph('/content/mcns', '/content/cache')   # download + build once, cached afterwards
    P = json.load(open('populations.json'))                   # named populations (graph indices per side)
    run = L.Runner(g, batch=32)                               # one weight matrix, `batch` independent trials
    run.set_scale(F['frozen']['weight_scale'])                # the ONE global weight scale (frozen_settings.json)
    res = run.run_protocol(inputs, rate_fn, T_ms=1500, seed=1, rec_idx=..., snap_ms=[...])
    S = L.window_summary(res, k0, k1, exclude=inputs, groups={...})

Model (sim.SHIU constants, unchanged): dt 0.1 ms, event delivery, float32 state. Weight of a connection = signed synapse
count x 0.275 mV x scale. The Poisson kick into driven neurons stays Shiu's 0.275 mV x 250 = 68.75 mV at every scale
(the scale multiplies only the synaptic weights).
Signs (Shiu's rule + histamine): the presynaptic neuron's transmitter (consensus_nt if it names a transmitter, else the
body's predicted_nt): GABA, glutamate and histamine -> inhibitory (-1); everything else, including unknown -> +1.
Graph: every connection (no synapse threshold) among the bodies that have a superclass; autapses removed.
"""
import hashlib
import json
import math
import os
import subprocess
import time

import numpy as np

BASE_URL = 'https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/'
F_W = 'connectome-weights-male-cns-v1.0-minconf-0.5.feather'
F_A = 'body-annotations-male-cns-v1.0-minconf-0.5.feather'
F_NT = 'body-neurotransmitters-male-cns-v1.0.feather'
FILES = (F_W, F_A, F_NT)
# FlyWire annotations (Schlegel et al.): the pinned commit used by bench_job.py / fly-brain-zero-shot, and main
FW_ANNOT_PINNED = ('https://github.com/flyconnectome/flywire_annotations/raw/8587524c1748ce5ef2080822a2fc890fc03bf597/'
                   'supplemental_files/Supplemental_file1_neuron_annotations.tsv')
FW_ANNOT_MAIN = ('https://github.com/flyconnectome/flywire_annotations/raw/main/'
                 'supplemental_files/Supplemental_file1_neuron_annotations.tsv')
KNOWN_NT = ('acetylcholine', 'gaba', 'glutamate', 'histamine', 'dopamine', 'serotonin', 'octopamine', 'tyramine')
INHIBITORY_NT = ('gaba', 'glutamate', 'histamine')

# Shiu et al. 2024, figures.ipynb (FlyWire v630 root ids): labellar GRNs (sugar right / left, bitter, water) and MN9
SHIU_SUGAR_R = [720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345, 720575940617000768,
                720575940630797113, 720575940632889389, 720575940621754367, 720575940621502051, 720575940640649691,
                720575940639332736, 720575940616885538, 720575940639198653, 720575940620900446, 720575940617937543,
                720575940632425919, 720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
                720575940611875570]
SHIU_SUGAR_L = [720575940620589838, 720575940631147148, 720575940608305161, 720575940629388135, 720575940630968335,
                720575940606801282, 720575940617398502, 720575940616167218, 720575940620296641, 720575940627961104]
SHIU_BITTER = [720575940621778381, 720575940602353632, 720575940617094208, 720575940619197093, 720575940626287336,
               720575940618600651, 720575940627692048, 720575940630195909, 720575940646212996, 720575940610483162,
               720575940645743412, 720575940627578156, 720575940622298631, 720575940621008895, 720575940629146711,
               720575940610259370, 720575940610481370, 720575940619028208, 720575940614281266, 720575940613061118,
               720575940604027168]
SHIU_WATER = [720575940612950568, 720575940631898285, 720575940606002609, 720575940612579053, 720575940622902535,
              720575940616177458, 720575940660292225, 720575940622486922, 720575940613786774, 720575940629852866,
              720575940625861168, 720575940613996959, 720575940617857694, 720575940644965399, 720575940625203504,
              720575940630553415, 720575940635172191, 720575940634796536]
SHIU_MN9 = [720575940660219265, 720575940645521262]

ANNOT_COLS = ['type', 'flywireType', 'instance', 'somaSide', 'rootSide', 'superclass', 'class', 'subclass', 'group',
              'synonyms', 'hemibrainType', 'mancType', 'entryNerve', 'exitNerve', 'receptorType', 'status',
              'statusLabel']

# Named populations by MaleCNS `type` (exact match). P9 = DNp09 and oDN1 = DNg97 are claims from cloned repos
# (neomorrison circuits.py; Dewey build_circuit.py); the job records the dataset's own evidence (synonyms etc.).
POP_TYPES = {
    'GF': ['DNp01'], 'DNp02': ['DNp02'], 'DNp04': ['DNp04'], 'DNp06': ['DNp06'], 'DNp11': ['DNp11'],
    'LC4': ['LC4'], 'LPLC2': ['LPLC2'], 'LPLC1': ['LPLC1'], 'LC6': ['LC6'], 'LC16': ['LC16'],
    'LC10a': ['LC10a'], 'LC11': ['LC11'], 'LC9': ['LC9'],
    'DNa02': ['DNa02'], 'DNa01': ['DNa01'], 'MDN': ['MDN'], 'DNg100': ['DNg100'], 'P9': ['DNp09'], 'DNg97': ['DNg97'],
    'MN9': ['MN9'],
}
CENSUS_PATTERNS = ['MDN', 'DNp50', 'BPN', 'BDN', 'P9', 'DNp09', 'DNg100', 'DNg97', 'oDN', 'Giant', 'GF', 'DNp01',
                   'MN9', 'CB0701', 'LB1', 'LB2', 'LB3', 'LB4', 'GRN', 'sugar', 'Sugar', 'bitter', 'Bitter', 'water',
                   'LC4', 'LPLC2', 'LC10a', 'LC11', 'LC9']


# ------------------------------------------------------------------------------------------------ small utilities
def md5(path, block=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(block), b''):
            h.update(c)
    return h.hexdigest()


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def jdefault(o):
    if hasattr(o, 'item'):
        return o.item()
    if hasattr(o, 'tolist'):
        return o.tolist()
    return str(o)


def dump_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=jdefault)
    os.replace(tmp, path)


def clean_str(x):
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    s = str(x)
    return None if s in ('', 'nan', 'None', '<NA>', 'NaN') else s


def msd(x):
    """n, mean, sd (ddof 1), median, min, max of a 1-D sample; NaNs dropped."""
    x = np.asarray(x, float).ravel()
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return dict(n=0, mean=None, sd=None, median=None, min=None, max=None)
    return dict(n=int(len(x)), mean=round(float(x.mean()), 4), sd=round(float(x.std(ddof=1)), 4) if len(x) > 1 else 0.0,
                median=round(float(np.median(x)), 4), min=round(float(x.min()), 4), max=round(float(x.max()), 4))


def frac(k, n):
    """Fraction with a 95% Wilson interval."""
    if n == 0:
        return dict(k=0, n=0, p=None, lo=None, hi=None)
    p, z = k / n, 1.959964
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return dict(k=int(k), n=int(n), p=round(p, 4), lo=round(max(0.0, c - h), 4), hi=round(min(1.0, c + h), 4))


# ------------------------------------------------------------------------------------------------ data and graph
def download(mdir, log=print):
    os.makedirs(mdir, exist_ok=True)
    info = {}
    for f in FILES:
        p = f'{mdir}/{f}'
        if not os.path.exists(p):
            t0 = time.time()
            subprocess.run(['curl', '-fsSL', '--retry', '3', '-o', p + '.part', BASE_URL + f], check=True)
            os.replace(p + '.part', p)
            log(f'downloaded {f} in {time.time() - t0:.1f} s')
        info[f] = dict(url=BASE_URL + f, bytes=os.path.getsize(p), md5=md5(p))
    return info


def side_rule(soma, root):
    """L/R from somaSide; sensory neurons (no soma in the CNS) from rootSide; M midline; U unknown."""
    if soma in ('L', 'R'):
        return soma
    if root in ('L', 'R'):
        return root
    if soma == 'M' or root == 'M':
        return 'M'
    return 'U'


def graph_hash(bodies, pre, post, cnt):
    h = hashlib.sha256()
    for a, dt in ((bodies, '<i8'), (pre, '<i4'), (post, '<i4'), (cnt, '<i4')):
        h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
    return h.hexdigest()


def build_graph(mdir, cache, log=print):
    """Every connection among bodies with a superclass; signed by the presynaptic transmitter. Cached in `cache`."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.feather as feather
    import pyarrow.ipc as ipc
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    A = feather.read_table(f'{mdir}/{F_A}').to_pandas()
    meta = dict(annot_rows=int(len(A)))
    A = A.drop_duplicates('bodyId')
    keep = A['superclass'].notna() & (A['superclass'].astype(str) != '')
    bodies = np.sort(A.loc[keep, 'bodyId'].to_numpy(np.int64))
    assert len(np.unique(bodies)) == len(bodies)
    n = len(bodies)
    vs = pa.array(bodies)
    pre_l, post_l, w_l, rows, nb = [], [], [], 0, 0
    with pa.memory_map(f'{mdir}/{F_W}') as src:
        rd = ipc.open_file(src)
        nb = rd.num_record_batches
        for k in range(nb):
            rb = rd.get_batch(k)
            rows += rb.num_rows
            m = pc.and_(pc.is_in(rb.column('body_pre'), value_set=vs), pc.is_in(rb.column('body_post'), value_set=vs))
            f = rb.filter(m)
            pre_l.append(f.column('body_pre').to_numpy())
            post_l.append(f.column('body_post').to_numpy())
            w_l.append(f.column('weight').to_numpy())
            del rb, f, m
    bp, bq = np.concatenate(pre_l), np.concatenate(post_l)
    wt = np.concatenate(w_l).astype(np.int64)
    del pre_l, post_l, w_l
    pre, post = np.searchsorted(bodies, bp), np.searchsorted(bodies, bq)
    del bp, bq
    auto = pre == post
    meta.update(weights_rows=int(rows), weights_batches=int(nb), rows_within_neurons=int(len(pre)),
                autapse_connections_removed=int(auto.sum()), autapse_synapses_removed=int(wt[auto].sum()))
    pre, post, wt = pre[~auto], post[~auto], wt[~auto]
    key = pre.astype(np.int64) * n + post
    meta['duplicate_pre_post_pairs'] = int(len(key) - len(np.unique(key)))
    del key
    T = feather.read_table(f'{mdir}/{F_NT}').to_pandas().drop_duplicates('body').set_index('body')
    cons = np.array([(x or '').lower() for x in T['consensus_nt'].reindex(bodies).map(clean_str)], dtype=object)
    pred = np.array([(x or '').lower() for x in T['predicted_nt'].reindex(bodies).map(clean_str)], dtype=object)
    use_c = np.isin(cons, KNOWN_NT)
    use_p = ~use_c & np.isin(pred, KNOWN_NT)
    nt = np.where(use_c, cons, np.where(use_p, pred, 'unknown')).astype(str)
    nt_src = np.where(use_c, 'consensus_nt', np.where(use_p, 'predicted_nt', 'none')).astype(str)
    sign = np.where(np.isin(nt, INHIBITORY_NT), -1, 1).astype(np.int64)
    cnt = wt * sign[pre]
    Ai = A.set_index('bodyId').reindex(bodies)
    import pandas as pd  # noqa: F811
    N = pd.DataFrame({'idx': np.arange(n, dtype=np.int64), 'bodyId': bodies})
    for c in ANNOT_COLS:
        N[c] = Ai[c].map(clean_str).to_numpy() if c in Ai.columns else None
    N['nt'], N['nt_source'], N['sign'] = nt, nt_src, sign.astype(np.int8)
    N['side'] = [side_rule(s, r) for s, r in zip(N['somaSide'], N['rootSide'])]
    pre32, post32, cnt32 = pre.astype(np.int32), post.astype(np.int32), cnt.astype(np.int32)
    gh = graph_hash(bodies, pre32, post32, cnt32)
    ntc = {k: int(v) for k, v in zip(*np.unique(nt, return_counts=True))}
    meta.update(neurons=int(n), connections=int(len(pre)), synapses=int(wt.sum()),
                connections_ge5=int((wt >= 5).sum()), max_count=int(wt.max()),
                inhibitory_neurons=int((sign < 0).sum()), inhibitory_neuron_frac=round(float((sign < 0).mean()), 4),
                inhibitory_synapse_frac=round(float(wt[cnt < 0].sum() / wt.sum()), 4),
                nt_counts=ntc, nt_source_counts={k: int(v) for k, v in zip(*np.unique(nt_src, return_counts=True))},
                superclass_counts=N['superclass'].value_counts().to_dict(),
                side_counts=N['side'].value_counts().to_dict(),
                somaSide_values=N['somaSide'].astype(str).value_counts().to_dict(),
                sign_rule='presynaptic transmitter: gaba, glutamate, histamine -> -1; acetylcholine, dopamine, serotonin, '
                          'octopamine, tyramine, unknown -> +1 (Shiu et al. 2024 rule, histamine made inhibitory)',
                nt_rule='consensus_nt if it names a transmitter, else the body predicted_nt, else unknown',
                threshold='none (every connection with >= 1 synapse at minconf 0.5)',
                graph_hash_sha256=gh, hash_rule='sha256 of bodies <i8, pre <i4, post <i4, signed count <i4 bytes',
                build_s=round(time.time() - t0, 1))
    np.savez(f'{cache}/graph.npz', bodies=bodies, pre=pre32, post=post32, cnt=cnt32)
    N.to_parquet(f'{cache}/neurons.parquet', index=False)
    dump_json(meta, f'{cache}/graph_meta.json')
    log(f'graph built: {n} neurons, {len(pre)} connections, {int(wt.sum())} synapses, hash {gh[:16]}')
    return load_graph(cache)


def load_graph(cache):
    import pandas as pd
    z = np.load(f'{cache}/graph.npz')
    meta = json.load(open(f'{cache}/graph_meta.json'))
    g = dict(ids=z['bodies'], pre=z['pre'], post=z['post'], cnt=z['cnt'], n=int(len(z['bodies'])),
             hash=meta['graph_hash_sha256'], meta=meta, label='real')
    N = pd.read_parquet(f'{cache}/neurons.parquet')
    return g, N


def get_graph(mdir, cache, log=print):
    if os.path.exists(f'{cache}/graph.npz') and os.path.exists(f'{cache}/graph_meta.json'):
        return load_graph(cache)
    download(mdir, log)
    return build_graph(mdir, cache, log)


def shuffled(g, seed=0):
    """Shiu's control as in bench_job val783_control: post targets permuted (np.random.default_rng(seed)); pre, sign
    and count stay with each connection."""
    post = np.random.default_rng(seed).permutation(g['post'])
    return dict(g, post=post, hash=graph_hash(g['ids'], g['pre'], post, g['cnt']), label=f'shuffled_seed{seed}')


# ------------------------------------------------------------------------------------------------ populations
def _ids(N, sel):
    d = {}
    for s in ('L', 'R', 'M', 'U'):
        m = sel & (N['side'] == s).to_numpy()
        if m.any():
            d[s] = dict(n=int(m.sum()), idx=[int(i) for i in N['idx'].to_numpy()[m]],
                        bodyIds=[int(b) for b in N['bodyId'].to_numpy()[m]])
    return d


def _vc(series, top=12):
    return {str(k): int(v) for k, v in series.astype(str).value_counts().head(top).items()}


def populations(N):
    out = {}
    ty = N['type'].astype(str)
    fw = N['flywireType'].astype(str)
    for name, types in POP_TYPES.items():
        sel = ty.isin(types).to_numpy()
        fwsel = fw.isin(types).to_numpy()
        d = dict(types=types, selected_by='MaleCNS type (exact)', n=int(sel.sum()), by_side=_ids(N, sel),
                 flywireType_of_selected=_vc(N.loc[sel, 'flywireType']),
                 instances=sorted(set(N.loc[sel, 'instance'].astype(str)))[:20],
                 nt_of_selected=_vc(N.loc[sel, 'nt']),
                 superclass_of_selected=_vc(N.loc[sel, 'superclass']),
                 crosscheck_flywireType_equal_n=int(fwsel.sum()),
                 crosscheck_flywireType_equal_but_other_type=_vc(N.loc[fwsel & ~sel, 'type']))
        for c in ('synonyms', 'hemibrainType', 'mancType'):
            v = N.loc[sel, c].dropna()
            if len(v):
                d[c] = _vc(v)
        out[name] = d
    dn = (N['superclass'].astype(str) == 'descending_neuron').to_numpy()
    out['DN_all'] = dict(types=['superclass descending_neuron'], selected_by='MaleCNS superclass', n=int(dn.sum()),
                         by_side=_ids(N, dn))
    return out


def census(N, patterns=CENSUS_PATTERNS, cols=('type', 'flywireType', 'instance', 'synonyms', 'hemibrainType',
                                              'mancType')):
    """For each pattern (substring), the (type, flywireType, mancType, hemibrainType, synonyms) combinations where any
    of `cols` contains it, with counts: evidence for type choices."""
    out = {}
    keycols = ['type', 'flywireType', 'mancType', 'hemibrainType', 'synonyms', 'superclass']
    for p in patterns:
        m = np.zeros(len(N), bool)
        for c in cols:
            m |= N[c].astype(str).str.contains(p, regex=False).to_numpy() & N[c].notna().to_numpy()
        if not m.any():
            out[p] = []
            continue
        sub = N.loc[m, keycols].astype(str)
        combos = sub.value_counts().head(25)
        out[p] = [dict(zip(keycols, k), n=int(v)) for k, v in combos.items()]
    return out


def read_flywire_annot(path):
    """All columns as strings: 18-digit root ids must not pass through float64."""
    import pandas as pd
    return pd.read_csv(path, sep='\t', dtype=str, low_memory=False)


def taste_map(N, a, label):
    """Shiu's FlyWire id lists -> FlyWire annotation rows -> FlyWire cell types -> MaleCNS neurons whose flywireType is
    one of those types. a: FlyWire annotation DataFrame (string columns, read_flywire_annot)."""
    import pandas as pd
    cols = list(a.columns)
    idcols = [c for c in ('root_630', 'root_id') if c in cols]
    fw = N['flywireType'].astype(str)
    out = dict(annotation=label, columns=cols, id_columns_tried=idcols)
    lists = dict(sugar_R=SHIU_SUGAR_R, sugar_L=SHIU_SUGAR_L, bitter=SHIU_BITTER, water=SHIU_WATER, mn9=SHIU_MN9)
    for name, ids in lists.items():
        rows, found_in = [], {}
        left = set(str(i) for i in ids)
        for c in idcols:
            sub = a[a[c].isin(list(left))].drop_duplicates(c)
            for _, r in sub.iterrows():
                found_in[str(r[c])] = c
                rows.append(r)
            left -= set(str(x) for x in sub[c])
        d = dict(n_ids=len(ids), found=len(rows), found_via={c: sum(1 for v in found_in.values() if v == c) for c in idcols},
                 missing_ids=sorted(left))
        if rows:
            sub = pd.DataFrame(rows)
            for c in ('super_class', 'cell_class', 'cell_sub_class', 'cell_type', 'hemibrain_type', 'side', 'nerve',
                      'flow', 'top_nt'):
                if c in sub.columns:
                    d[c] = _vc(sub[c], 20)
            types = sorted(set(sub['cell_type'].dropna().astype(str))) if 'cell_type' in sub.columns else []
            d['ids_without_cell_type'] = int(sub['cell_type'].isna().sum()) if 'cell_type' in sub.columns else len(rows)
            d['flywire_types'] = types
            d['type_of_each_id'] = {str(r.get('root_id')) + ('/630:' + str(r.get('root_630')) if 'root_630' in sub.columns
                                                              else ''): clean_str(r.get('cell_type'))
                                    for _, r in sub.iterrows()}
            sel = fw.isin(types).to_numpy() if types else np.zeros(len(N), bool)
            d['malecns'] = dict(n=int(sel.sum()), by_side=_ids(N, sel), types=_vc(N.loc[sel, 'type'], 30),
                                per_flywire_type={t: int((fw == t).sum()) for t in types},
                                flywire_types_without_malecns_match=[t for t in types if not (fw == t).any()])
        out[name] = d
    s = set(out['sugar_R'].get('flywire_types', [])) | set(out['sugar_L'].get('flywire_types', []))
    out['type_overlaps'] = dict(sugar_water=sorted(s & set(out['water'].get('flywire_types', []))),
                                sugar_bitter=sorted(s & set(out['bitter'].get('flywire_types', []))),
                                bitter_water=sorted(set(out['bitter'].get('flywire_types', [])) &
                                                    set(out['water'].get('flywire_types', []))))
    return out


def connectivity(g, N, groups):
    """groups: name -> list of graph indices. Direct signed synapse sums between groups (rows: pre, cols: post), plus
    each group's total excitatory / inhibitory input synapses."""
    n = g['n']
    names = list(groups)
    lab = np.full(n, -1, np.int64)
    for k, nm in enumerate(names):
        lab[np.asarray(groups[nm], np.int64)] = k
    pre, post, cnt = g['pre'].astype(np.int64), g['post'].astype(np.int64), g['cnt'].astype(np.int64)
    a, b = lab[pre], lab[post]
    m = (a >= 0) & (b >= 0)
    M = np.zeros((len(names), len(names)), np.int64)
    np.add.at(M, (a[m], b[m]), cnt[m])
    exc_in = np.bincount(post, weights=np.clip(cnt, 0, None), minlength=n)
    inh_in = np.bincount(post, weights=np.clip(-cnt, 0, None), minlength=n)
    tot = {nm: dict(exc_in=int(exc_in[groups[nm]].sum()), inh_in=int(inh_in[groups[nm]].sum())) for nm in names}
    mat = {names[i]: {names[j]: int(M[i, j]) for j in range(len(names)) if M[i, j] != 0} for i in range(len(names))}
    return dict(matrix_pre_to_post=mat, input_totals=tot)


def top_inputs(g, N, targets, k=15):
    """Top presynaptic types (signed synapse sums) onto the neurons `targets`."""
    t = np.zeros(g['n'], bool)
    t[np.asarray(targets, np.int64)] = True
    m = t[g['post']]
    pre, cnt = g['pre'][m], g['cnt'][m].astype(np.int64)
    ty = N['type'].astype(str).to_numpy()[pre]
    import pandas as pd
    s = pd.Series(cnt).groupby(ty).sum().sort_values(key=np.abs, ascending=False).head(k)
    return {str(a): int(b) for a, b in s.items()}


# ------------------------------------------------------------------------------------------------ stimuli
def loom_rate_fn(r_max, a_ms=40.0, tc_ms=1000.0):
    """theta(t) = 2 atan(a / (tc - t)) (a = r/v), capped at 180 deg at collision; rate = r_max * thetadot / max(thetadot)
    = r_max * a^2 / ((tc - t)^2 + a^2) before collision, 0 after. Returns rate_fn(t0, t1) = exact mean over [t0, t1)."""
    def f(t0, t1):
        if t0 >= tc_ms:
            return 0.0
        t1c = min(t1, tc_ms)
        integral = a_ms * (math.atan((tc_ms - t0) / a_ms) - math.atan((tc_ms - t1c) / a_ms))
        return r_max * integral / (t1 - t0)
    return f


def loom_mean_rate(r_max, T_ms, a_ms=40.0, tc_ms=1000.0):
    """Mean of the loom rate over [0, T_ms) (T_ms >= tc_ms): r_max * a * atan(tc / a) / T."""
    return r_max * a_ms * math.atan(tc_ms / a_ms) / T_ms


def theta_deg(t_ms, a_ms=40.0, tc_ms=1000.0):
    return 180.0 if t_ms >= tc_ms else math.degrees(2 * math.atan(a_ms / (tc_ms - t_ms)))


def step_rate_fn(rates, t_off_ms):
    """rates (scalar or [M]) while t0 < t_off_ms, then 0."""
    z = 0.0 if np.isscalar(rates) else np.zeros_like(np.asarray(rates, float))
    return lambda t0, t1: (rates if t0 < t_off_ms else z)


# ------------------------------------------------------------------------------------------------ simulation
class Runner:
    """sim.Brain with `batch` trials, plus a global weight scale applied in place (no rebuild, no recompile)."""

    def __init__(self, g, batch, device=None, seed=0, **kw):
        import torch
        import sim
        self.torch = torch
        dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.b = sim.Brain(g['n'], g['pre'], g['post'], g['cnt'], batch=batch, device=dev, seed=seed, **kw)
        self.val0 = self.b.val.clone()
        self.scale = 1.0
        self.B, self.n, self.label, self.graph_hash = int(batch), int(g['n']), g.get('label', '?'), g.get('hash')

    def set_scale(self, s):
        s = float(s)
        if s != self.scale:
            self.b.val.copy_(self.val0 * s)
            self.scale = s

    def close(self):
        torch = self.torch
        del self.b, self.val0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run_protocol(self, inputs, rate_fn, T_ms, seed, rec_idx=(), snap_ms=(), seg_ms=9.0, v_rec=True):
        """One protocol for all `batch` trials. inputs: driven neuron indices (Poisson, refractory 0, as Shiu's poi()).
        rate_fn(t0_ms, t1_ms) -> rates for the chunk [t0, t1): scalar, [M] or [B, M] (or None = keep the last).
        Chunks are D steps (1.8 ms at dt 0.1). Returns spike bits of rec_idx per chunk [nch, B, nr] (int32, bit k =
        step k), their membrane potential at each chunk end [nch, B, nr], cumulative spike-count snapshots [B, N] at the
        chunk boundaries nearest to snap_ms (key = chunk index; 0 and nch always), and population totals every seg_ms."""
        torch = self.torch
        b = self.b
        b.reset()
        b.gen.manual_seed(int(seed))
        inputs = np.asarray(inputs, np.int64)
        b.set_inputs(inputs, 0.0)
        D, dt = b.D, b.dt
        cms = D * dt
        nch = int(round(T_ms / cms))
        snap_k = sorted(set([0] + [int(round(t / cms)) for t in snap_ms]))
        ridx = torch.as_tensor(np.asarray(rec_idx, np.int64), device=b.dev) if len(rec_idx) else None
        iidx = torch.as_tensor(inputs, device=b.dev)
        seg = max(1, int(round(seg_ms / cms)))
        bits_l, v_l, tc_all, tc_in, snaps = [], [], [], [], {}
        if b.dev.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in range(nch):
            if k in snap_k:
                snaps[k] = b.cnt.clone()
            r = rate_fn(k * cms, (k + 1) * cms)
            if r is not None:
                b.set_rates(r)
            b._poisson()
            b.v, b.g, b.since, b.cnt, bits = b.update(b.v, b.g, b.since, b.cnt, b.rfc, b.In, b.kbits)
            b._deliver(bits)
            b.steps += D
            if ridx is not None:
                bits_l.append(bits[:, ridx])
                if v_rec:
                    v_l.append(b.v[:, ridx].clone())
            if (k + 1) % seg == 0:
                tc_all.append(b.cnt.sum(1, dtype=torch.int64))
                tc_in.append(b.cnt[:, iidx].sum(1, dtype=torch.int64))
        snaps[nch] = b.cnt.clone()
        if b.dev.type == 'cuda':
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        return dict(nch=nch, chunk_ms=cms, D=D, dt=dt, T_ms=nch * cms, wall_s=wall, B=self.B, seed=int(seed),
                    inputs=inputs, snaps=snaps, seg=seg, seg_ms=seg * cms,
                    bits=torch.stack(bits_l) if bits_l else None, v=torch.stack(v_l) if v_l else None,
                    tc_all=torch.stack(tc_all) if tc_all else None, tc_in=torch.stack(tc_in) if tc_in else None,
                    spikes_total=int(b.cnt.sum()), syn_events=int(b.syn_events), scale=self.scale,
                    graph=self.label, graph_hash=self.graph_hash)


def spikes(res):
    """Recorded spikes as a numpy bool array [steps, B, nr]."""
    torch = __import__('torch')
    bits = res['bits']
    k = torch.arange(res['D'], dtype=torch.int32, device=bits.device).view(1, -1, 1, 1)
    s = ((bits.unsqueeze(1) >> k) & 1).bool().reshape(-1, bits.shape[1], bits.shape[2])
    return s.cpu().numpy()


def window_counts(res, k0, k1):
    """[B, N] spike counts between chunk boundaries k0 < k1 (both snapshots)."""
    return res['snaps'][k1] - res['snaps'][k0]


def window_summary(res, k0, k1, exclude=(), groups=None, sc_codes=None, sc_names=None):
    """Per-trial numbers for the window [k0, k1) (chunk indices): non-input spikes, active non-input neurons, population
    rate (Hz per non-input neuron), per-group spike sums, and (sc_codes: superclass code per neuron) Hz per superclass."""
    torch = __import__('torch')
    c = window_counts(res, k0, k1)
    B, n = c.shape
    keep = torch.ones(n, dtype=torch.bool, device=c.device)
    if len(exclude):
        keep[torch.as_tensor(np.asarray(exclude, np.int64), device=c.device)] = False
    dur = (k1 - k0) * res['chunk_ms'] / 1000.0
    ck = c[:, keep]
    nk = int(keep.sum())
    out = dict(dur_s=dur, spikes_noninput=ck.sum(1).cpu().numpy(), active_noninput=(ck > 0).sum(1).cpu().numpy(),
               union_active_noninput=int((ck > 0).any(0).sum()), n_noninput=nk)
    out['pop_rate_hz'] = out['spikes_noninput'] / (nk * dur)
    del ck
    if groups:
        out['groups'] = {}
        for nm, idx in groups.items():
            if len(idx):
                out['groups'][nm] = c[:, torch.as_tensor(np.asarray(idx, np.int64), device=c.device)].cpu().numpy()
    if sc_codes is not None:
        codes = torch.as_tensor(sc_codes, device=c.device)
        kk = keep.to(torch.int32)
        S = torch.zeros(B, len(sc_names), dtype=torch.float64, device=c.device)
        S.index_add_(1, codes, (c * kk).to(torch.float64))
        cnt_n = torch.bincount(codes[keep], minlength=len(sc_names)).clamp(min=1).to(torch.float64)
        hz = (S.mean(0) / cnt_n / dur).cpu().numpy()
        out['superclass_hz'] = {sc_names[i]: round(float(hz[i]), 4) for i in range(len(sc_names))}
    return out


def mean_rates(res, k0=0, k1=None):
    """Trial-mean rate (Hz) of every neuron over [k0, k1)."""
    k1 = res['nch'] if k1 is None else k1
    c = window_counts(res, k0, k1).float().mean(0)
    return (c / ((k1 - k0) * res['chunk_ms'] / 1000.0)).cpu().numpy()
