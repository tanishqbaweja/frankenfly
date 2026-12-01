"""Reference timing of the original Brian2 model (philshiu/Drosophila_brain_model), run ON THE CPU RUNTIME with the
repo as the working directory, using the repo's own model.py functions on the FlyWire v783 files (README "Version 783").
    python brian_ref.py breakdown N   # one trial in this process: build time, first 1 s (includes code generation), next 1 s
    python brian_ref.py run_exp N     # the documented entry point run_exp(), N trials of 1 s on all cores
Stimulus: the right labellar sugar GRNs (20 of 21 ids present in v783) of example.ipynb at 200 Hz (Eon's benchmark experiment). Prints RESULT {json}."""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from brian2 import Hz, Network, ms, prefs  # noqa: E402

import model  # noqa: E402  (the repo's model.py)

SUGAR = [720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345, 720575940617000768,
         720575940630797113, 720575940632889389, 720575940621754367, 720575940621502051, 720575940640649691,
         720575940639332736, 720575940616885538, 720575940639198653, 720575940620900446, 720575940617937543,
         720575940632425919, 720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
         720575940611875570]
mode, nrun = sys.argv[1], int(sys.argv[2])
comp, con = './Completeness_783.csv', './Connectivity_783.parquet'
annot = pd.read_csv('/content/annot.tsv', sep='\t', usecols=['root_id', 'cell_type'], low_memory=False)
mn9 = [int(x) for x in annot.loc[annot['cell_type'] == 'CB0701', 'root_id']]
params = dict(model.default_params)
params['r_poi'] = 200 * Hz
ids = pd.read_csv(comp, index_col=0).index.to_numpy(np.int64)
flyid2i = {int(f): i for i, f in enumerate(ids)}
SUGAR = [f for f in SUGAR if f in flyid2i]  # 20 of the 21 v630 ids exist in v783 (as in the simulator runs)

if mode == 'breakdown':
    t0 = time.time()
    neu, syn, mon = model.create_model(comp, con, params)
    t_build = time.time() - t0
    pois, neu = model.poi(neu, [flyid2i[f] for f in SUGAR], [], params)
    net = Network(neu, syn, mon, *pois)
    t0 = time.time()
    net.run(1000 * ms)
    t1 = time.time() - t0
    n1 = mon.num_spikes
    t0 = time.time()
    net.run(1000 * ms)
    t2 = time.time() - t0
    i = np.asarray(mon.i[:])
    cnt = np.bincount(i, minlength=len(ids))
    print('RESULT ' + json.dumps(dict(
        codegen_target=str(prefs.codegen.target), build_s=round(t_build, 1), run_first_1s_s=round(t1, 1),
        run_second_1s_s=round(t2, 1), spikes_first_s=int(n1), spikes_total=int(mon.num_spikes),
        mn9_ids=mn9, mn9_rate_hz_2s=[float(cnt[flyid2i[m]] / 2.0) for m in mn9 if m in flyid2i])))
elif mode == 'run_exp':
    params['n_run'] = nrun
    res = '/content/out/brian2_res'
    os.makedirs(res, exist_ok=True)  # run_exp() does not create its output folder
    t0 = time.time()
    model.run_exp(exp_name='sugar200_v783', neu_exc=SUGAR, path_res=res, path_comp=comp, path_con=con, params=params,
                  n_proc=-1, force_overwrite=True)
    wall = time.time() - t0
    df = pd.read_parquet(f'{res}/sugar200_v783.parquet')
    r = np.zeros(len(ids))
    for f, c in df.groupby('flywire_id').size().items():
        r[flyid2i[int(f)]] = c / nrun
    np.save('/content/out/brian2_rates783_sugar200.npy', r)
    print('RESULT ' + json.dumps(dict(
        run_exp_wall_s=round(wall, 1), n_run=nrun, n_proc=os.cpu_count(), spikes=int(len(df)),
        n_active=int((r > 0).sum()), mn9_rate_hz=[float(r[flyid2i[m]]) for m in mn9 if m in flyid2i])))
