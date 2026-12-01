"""Reference side of the live-engine check: run the simulator of the recorded runs (engine/sim/sim.py through
mcns_lib.Runner, weight scale 0.6, CPU, eager PyTorch) with the Poisson kicks drawn from the live engine's own hash
(web/js/live/engine.js u01), and write every neuron's spike count per 28-chunk window (50.4 ms).

tools/validate_live.mjs runs the same protocols in the browser engine and compares the two, neuron by neuron.

Usage: py -I tools/validate_live_ref.py <feather dir> <cache dir> <out.json> [protocols json]
"""
import json
import os
import pathlib
import sys
import time

os.environ["SIM_COMPILE"] = "0"  # eager PyTorch: no C++ compile step on a Windows CPU
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "sim"))
import mcns_lib as L  # noqa: E402
import torch  # noqa: E402

# the protocols, shared with tools/validate_live.mjs (keep in sync)
PROTOCOLS = [
    dict(name="sugar_mouth_200Hz", electrode="sugar_mouth", hz=200, seed=1, windows=10),
    dict(name="danger_L_8Hz", electrode="danger_L", hz=8, seed=2, windows=10),
    dict(name="bitter_200Hz", electrode="bitter", hz=200, seed=3, windows=4),   # the model runs away: check that too
]
WINDOW_CHUNKS = 28
U32 = np.uint32


def pcg(x):
    s = (x * U32(747796405) + U32(2891336453)).astype(U32)
    w = (((s >> ((s >> U32(28)) + U32(4))) ^ s) * U32(277803737)).astype(U32)
    return ((w >> U32(22)) ^ w).astype(U32)


def u01(i, step, seed):
    """engine.js: f32(pcg(pcg((i * 2654435761) ^ seed) ^ step) >> 8) / 2^24, for neuron array i at one step."""
    a = pcg((i.astype(U32) * U32(2654435761)).astype(U32) ^ U32(seed))
    return (pcg(a ^ U32(step)) >> U32(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)


def main(fdir, cache, out, protocols=None):
    global PROTOCOLS
    if protocols:
        PROTOCOLS = json.loads(protocols)
    np.seterr(over="ignore")
    meta = json.loads((ROOT / "web" / "data" / "live" / "live.json").read_text())
    g, _ = L.get_graph(fdir, cache)
    assert g["hash"] == meta["graph_hash"]
    run = L.Runner(g, batch=1, device="cpu", seed=0)
    run.set_scale(meta["constants"]["weight_scale"])
    b = run.b
    D = b.D
    res = {"graph_hash": g["hash"], "window_ms": WINDOW_CHUNKS * D * 0.1, "protocols": {}}
    for p in PROTOCOLS:
        t0 = time.time()
        inp = np.asarray(meta["electrodes"][p["electrode"]]["idx"], np.int64)
        b.reset()
        b.set_inputs(inp, 0.0)
        prob = np.float32(p["hz"] * (0.1 * 1e-3))           # engine.js: Float32Array(hz * dt)
        iu = inp.astype(U32)
        kshift = np.arange(D, dtype=np.int64)
        prev = b.cnt.clone()
        windows = []
        for c in range(p["windows"] * WINDOW_CHUNKS):
            u = np.stack([u01(iu, c * D + k, p["seed"]) for k in range(D)])    # [D, M]
            kb = ((u < prob).astype(np.int64) << kshift[:, None]).sum(0).astype(np.int32)
            b.kbits[0, torch.from_numpy(inp)] = torch.from_numpy(kb)
            b.v, b.g, b.since, b.cnt, bits = b.update(b.v, b.g, b.since, b.cnt, b.rfc, b.In, b.kbits)
            b._deliver(bits)
            if (c + 1) % WINDOW_CHUNKS == 0:
                d = (b.cnt - prev)[0].numpy()
                prev = b.cnt.clone()
                nz = np.nonzero(d)[0]
                windows.append({int(i): int(d[i]) for i in nz})
        res["protocols"][p["name"]] = dict(p, windows=windows, wall_s=round(time.time() - t0, 1))
        tot = sum(sum(w.values()) for w in windows)
        print(f"{p['name']}: {tot} spikes in {p['windows']} windows, {time.time() - t0:.1f} s", flush=True)
    pathlib.Path(out).write_text(json.dumps(res))


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    main(*sys.argv[1:])
