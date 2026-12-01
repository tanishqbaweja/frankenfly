# Right-sized CUDA-graph caps (the first graph run used caps 4096/131072, far above the observed maxima 53/11304).
import os, sys, time, json
os.environ.setdefault('MODE', 'gpu')
os.environ['STAGES'] = 'none'
sys.path.insert(0, '/content')
import numpy as np, torch
import bench_job as bj
import sim
nt = bj.net('783'); s = bj.sets783()
sug, photo, dna = s['sugar'], s['photo'], s['dna02']
L, Rr = s['photo_left'], s['photo_right']
out = {}
for tag, inputs, rate, KS, CAPE in [('sugar200_B1_KS256_CAPE16k', sug, 200, 256, 1 << 14),
                                    ('photo50_B1_KS2048_CAPE32k', photo, 50, 2048, 1 << 15)]:
    b = bj.build(nt, batch=1)
    b.set_inputs(inputs, rate)
    b.capture(G=6, KS=KS, CAPE=CAPE)
    sim.sync('cuda'); t0 = time.perf_counter(); b.run_graph(2000.0); sim.sync('cuda'); w = time.perf_counter() - t0
    sim_s = b.sim_ms() / 1000
    out[tag] = dict(s_per_sim_s=round(w / sim_s, 4), realtime_x=round(sim_s / w, 2), overflow=b.overflow(),
                    spikes_per_s=round(float(b.cnt.sum()) / sim_s, 1))
    print(tag, out[tag], flush=True)
    del b
b = bj.build(nt, batch=1)
b.set_inputs(L + Rr, 20.0)
b.capture(G=6, KS=2048, CAPE=1 << 15)
x = np.zeros(1); times = []; rng = np.random.default_rng(0)
sim.sync('cuda'); t0 = time.perf_counter()
for _ in range(62):
    td = time.perf_counter()
    rl, rr = 20 + 60 * np.clip(-x, 0, 1), 20 + 60 * np.clip(x, 0, 1)
    b.set_rates(np.concatenate([np.repeat(rl[:, None], len(L), 1), np.repeat(rr[:, None], len(Rr), 1)], 1))
    c0 = b.cnt[:, dna].clone()
    b.run_graph(32.4)
    dc = (b.cnt[:, dna] - c0).cpu().numpy()
    x = np.clip(x + 0.1 * (dc[:, 0] - dc[:, -1]) + rng.normal(0, 0.1, 1), -1, 1)
    times.append(time.perf_counter() - td)
wall = time.perf_counter() - t0; sim_s = b.sim_ms() / 1000
out['game_B1_31Hz_tuned'] = dict(s_per_sim_s=round(wall / sim_s, 4), realtime_x=round(sim_s / wall, 2),
                                 ms_per_decision_median=round(1000 * float(np.median(times)), 2),
                                 ms_per_decision_p95=round(1000 * float(np.percentile(times, 95)), 2), overflow=b.overflow())
print('game tuned', out['game_B1_31Hz_tuned'], flush=True)
R = json.load(open('/content/out/gpu_results.json'))
R['graph_tuned'] = out
json.dump(R, open('/content/out/gpu_results.json', 'w'), indent=1, default=str)
print('saved')
