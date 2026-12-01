"""Local, light: compare per-neuron rates (v783, sugar GRNs 200 Hz, dt 0.1 ms) of the original Brian2 model (CPU runtime,
run_exp, few trials) with this simulator (T4: 30 trials; CPU: 8 trials). py -I compare_brian.py"""
import os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
f = {k: os.path.join(H, v) for k, v in dict(brian='brian2_rates783_sugar200.npy', gpu='gpu_rates783_sugar200_dt0.1.npy',
                                             cpu='cpu_rates783_sugar200_dt0.1.npy').items()}
r = {k: np.load(p) for k, p in f.items() if os.path.exists(p)}
print({k: (v.shape, int((v > 0).sum()), round(float(v.sum()), 1)) for k, v in r.items()})
def cmp(a, b):
    u = (a > 0) | (b > 0)
    x, y = a[u], b[u]
    return dict(n_union=int(u.sum()), pearson=round(float(np.corrcoef(x, y)[0, 1]), 4),
                slope=round(float((x * y).sum() / (y * y).sum()), 4), sum_a=round(float(a.sum()), 1), sum_b=round(float(b.sum()), 1))
for a, b in [('gpu', 'brian'), ('cpu', 'brian'), ('cpu', 'gpu')]:
    if a in r and b in r:
        print(a, 'vs', b, cmp(r[a], r[b]))
