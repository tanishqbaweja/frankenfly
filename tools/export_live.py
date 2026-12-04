"""Export the whole MaleCNS v1.0 connectome for the Operating Table, the live in-browser simulation.

It rebuilds the exact graph the recorded runs used (engine/sim/mcns_lib.build_graph: every connection among the bodies
that have a superclass, autapses removed, signed by the presynaptic transmitter). It checks the graph's SHA-256 against
the runs' frozen_settings.json and checks that the brain jar's 166,700 somata are in the same order. Then it writes
web/data/live/:

  live.json  model constants, the file list (bytes, sha256) and the named groups (electrodes, read-outs, cells to silence)
  deg.bin    out-degree of every neuron, in graph order (LEB128 varints)
  col.bin    each neuron's out-targets, ascending, delta-coded per row (the first one absolute) (LEB128 varints)
  wgt.bin    the signed synapse count of each of those connections, same order (zigzag LEB128 varints)

  stripes.bin  the "moving stripes" electrode: the rate our eye model gave each of its 13,579 T4/T5 motion cells in
               every 1.8 ms chunk of the 1 s of moving sky stripes in a recorded run (run 2 arm A, fly 88001, real
               wiring, 0.5 to 1.5 s), one byte per cell and chunk, square-root coded: hz = (byte / 255)^2 * 150

Usage (one Python 3.11 with numpy, pandas, pyarrow):
  py -I tools/export_live.py <feather dir> <cache dir> <run inputs dir> <prior brain assets dir> <recorded inputs npz>
    feather dir         the three MaleCNS v1.0 flat-connectome feathers (mcns_lib.FILES; downloaded if missing)
    cache dir           where mcns_lib caches graph.npz + neurons.parquet
    run inputs dir      a level run's inputs/ (frozen_settings.json, populations.json) from the recorded runs
    prior assets dir    the brain renderer's assets/ (somata.brp with each soma's bodyId)
    recorded inputs npz the recorded per-chunk input rates of run 2 arm A fly 88001 (inputs_a_real_88001.npz)
"""
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "sim"))
sys.path.insert(0, str(ROOT / "engine" / "brain" / "prep"))
import mcns_lib as L  # noqa: E402  (initial simulation phase: the MaleCNS graph builder the runs used)
import brp  # noqa: E402  (initial simulation phase: the BRP1 reader)

OUT = ROOT / "web" / "data" / "live"
GROUPS_JSON = ROOT / "web" / "data" / "brain" / "groups.json"


def morton(p):
    """3D Morton (Z-order) code of non-negative 16-bit integer coordinates p[:, 0..2]."""
    def spread(x):
        x = x & 0xFFFF
        r = np.zeros_like(x)
        for i in range(16):
            r |= ((x >> i) & 1) << (3 * i)
        return r
    return spread(p[:, 0]) | (spread(p[:, 1]) << 1) | (spread(p[:, 2]) << 2)


def varint(v):
    """LEB128 varints of non-negative ints (uint32 range), vectorised."""
    v = np.asarray(v, np.uint64)
    assert v.max(initial=0) < (1 << 32)
    nb = np.ones(len(v), np.int64)
    for s in (7, 14, 21, 28):
        nb += (v >= (1 << s))
    off = np.cumsum(nb) - nb
    out = np.zeros(int(nb.sum()), np.uint8)
    for j in range(5):
        m = nb > j
        b = ((v[m] >> np.uint64(7 * j)) & np.uint64(0x7F)).astype(np.uint8)
        b |= np.where(nb[m] > j + 1, 0x80, 0).astype(np.uint8)
        out[off[m] + j] = b
    return out


def unvarint(buf, n):
    """Reference decoder (used to self-check the encoder on the real data)."""
    out = np.zeros(n, np.uint64)
    i = 0
    for k in range(n):
        x, s = 0, 0
        while True:
            b = int(buf[i]); i += 1
            x |= (b & 0x7F) << s
            if b < 0x80:
                break
            s += 7
        out[k] = x
    return out, i


def zigzag(w):
    w = np.asarray(w, np.int64)
    return ((w << 1) ^ (w >> 63)).astype(np.uint64)


def sha(b):
    return hashlib.sha256(b).hexdigest()


STRIPES_MAX_HZ = 150.0


def export_types(N, n, files):
    """Every MaleCNS cell type, for the "any cell type" electrode and read-out: types.bin (uint16 per neuron, type
    number + 1, 0 = no type) and types.json (names, cell counts, each type's most common superclass)."""
    ty = N.sort_values("idx")["type"].astype(str).to_numpy()
    sc = N.sort_values("idx")["superclass"].astype(str).to_numpy()
    ok = ~np.isin(ty, ["None", "nan", ""])
    names, inv, counts = np.unique(ty[ok], return_inverse=True, return_counts=True)
    order = np.argsort(-counts, kind="stable")                  # biggest types first
    rank = np.empty(len(names), np.int64)
    rank[order] = np.arange(len(names))
    code = np.zeros(n, np.uint16)
    code[np.nonzero(ok)[0]] = (rank[inv] + 1).astype(np.uint16)
    assert len(names) < 65535
    sup = []
    for k in order:
        s = sc[ok][inv == k]
        v, c = np.unique(s, return_counts=True)
        sup.append(str(v[np.argmax(c)]))
    raw = code.tobytes()
    (OUT / "types.bin").write_bytes(raw)
    files["types.bin"] = dict(bytes=len(raw), sha256=sha(raw))
    tj = dict(names=[str(names[k]) for k in order], counts=[int(counts[k]) for k in order], superclass=sup,
              typed_neurons=int(ok.sum()), coding="types.bin: uint16 per neuron = 1 + index into names; 0 = no type")
    (OUT / "types.json").write_text(json.dumps(tj, separators=(",", ":")))
    print(f"  types: {len(names)} types over {int(ok.sum())} neurons", flush=True)
    return len(names)


def export_stripes(npz, n, files):
    """The recorded eye-model input for the 1 s of moving stripes -> stripes.bin + its meta."""
    z = np.load(npz)
    t, ne = z["chunk_start_ms"], int(z["n_eye"])
    idx, R = z["input_idx"][:ne].astype(np.int64), z["rates_hz"][:, :ne]
    k0, k1 = int(np.argmin(np.abs(t - 500.0))), int(np.argmin(np.abs(t - 1500.0)))
    assert abs(t[k0] - 500.0) < 1.0 and abs(t[k1] - 1500.0) < 1.0 and len(np.unique(idx)) == ne and idx.max() < n
    r = np.clip(R[k0:k1], 0, STRIPES_MAX_HZ)
    q = np.round(np.sqrt(r / STRIPES_MAX_HZ) * 255).astype(np.uint8)       # [frames, cells]
    back = (q.astype(np.float64) / 255) ** 2 * STRIPES_MAX_HZ
    err = float(np.abs(back - r).max())
    raw = q.tobytes()
    pad = (-len(raw)) % 4                                                     # whole uint32 words on the GPU
    raw += b"\0" * pad
    (OUT / "stripes.bin").write_bytes(raw)
    files["stripes.bin"] = dict(bytes=len(raw), sha256=sha(raw))
    print(f"  stripes.bin: {len(raw) / 1048576:.1f} MB ({k1 - k0} chunks x {ne} cells, max coding error {err:.2f} Hz)",
          flush=True)
    return dict(label="Moving stripes", idx=[int(i) for i in idx], frames=int(k1 - k0), frame_ms=1.8,
                max_hz=STRIPES_MAX_HZ, coding="hz = (byte / 255)^2 * max_hz, byte [frame * cells + cell]",
                max_coding_error_hz=round(err, 3), mean_driven_cells=round(float((r > 0).sum(1).mean()), 1),
                note=("The input our eye model gave the 13,579 T4/T5 motion cells, chunk by chunk, during the 1 s of "
                      "moving sky stripes in a recorded run (run 2 arm A, fly 88001, real wiring, 0.5 to 1.5 s). That "
                      "fly started walking about 0.23 s in, so the later part also carries its own motion."))


def main(fdir, cache, run_inputs, assets, inputs_npz):
    t0 = time.time()
    fdir, cache, run_inputs, assets = map(pathlib.Path, (fdir, cache, run_inputs, assets))
    frozen = json.loads((run_inputs / "frozen_settings.json").read_text())
    F = frozen.get("frozen", frozen)
    pops_raw = (run_inputs / "populations.json").read_bytes()
    pops = json.loads(pops_raw)

    g, N = L.get_graph(str(fdir), str(cache))
    n, pre, post, cnt = g["n"], g["pre"].astype(np.int64), g["post"].astype(np.int64), g["cnt"].astype(np.int64)
    print(f"graph: {n} neurons, {len(pre)} connections, hash {g['hash'][:16]}", flush=True)
    assert g["hash"] == F["graph_hash"], f"graph hash {g['hash']} differs from the runs' {F['graph_hash']}"
    assert hashlib.md5(pops_raw).hexdigest() == F["populations_md5"], "populations.json is not the runs' file"

    # the brain jar draws somata in graph order: check against the renderer's per-soma bodyIds
    som, _ = brp.read(assets / "somata.brp")
    assert len(som["body"]) == n and np.array_equal(som["body"].astype(np.int64), g["ids"]), "somata order differs"

    # Targets are written in a locality order (cell type, then soma position on a 3D Morton curve): connected neurons get
    # nearby numbers, so the per-row gaps shrink and the download drops by about 11 MB. perm[k] = the graph index of
    # target number k; the browser maps every decoded target back through perm.bin, so the engine sees graph indices.
    pos = som["pos"].astype(np.int64).reshape(-1, 3)
    ty = N.sort_values("idx")["type"].astype(str).to_numpy()
    perm = np.lexsort((morton(pos), ty)).astype(np.int64)
    rank = np.empty(n, np.int64)
    rank[perm] = np.arange(n)
    tnew = rank[post]

    # CSR by presynaptic neuron (graph order), targets ascending in the locality order within each row
    order = np.lexsort((tnew, pre))
    pre_s, post_s, t_s, w_s = pre[order], post[order], tnew[order], cnt[order]
    deg = np.bincount(pre_s, minlength=n).astype(np.int64)
    start = np.cumsum(deg) - deg
    d = t_s.copy()
    d[1:] -= t_s[:-1]
    rows = deg > 0
    d[start[rows]] = t_s[start[rows]]                          # each row's first target is absolute
    assert (d[np.setdiff1d(np.arange(len(d)), start[rows])] > 0).all(), "duplicate connections in a row"
    # self-check, whole stream: undo the deltas row by row, map back through perm, compare with the graph
    csum = np.cumsum(d)
    back = csum - np.repeat(np.concatenate([[0], csum])[start], deg)      # sum of d over [row start, e]
    assert np.array_equal(perm[back], post_s), "the target stream does not decode back to the graph"

    b_deg, b_col, b_wgt = varint(deg), varint(d), varint(zigzag(w_s))
    # self-check: decode the first rows and a late slice exactly
    dd, _ = unvarint(b_deg, n)
    assert np.array_equal(dd.astype(np.int64), deg)
    k = 200_000
    cc, _ = unvarint(b_col, k)
    assert np.array_equal(cc.astype(np.int64), d[:k])

    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, b in (("deg.bin", b_deg), ("col.bin", b_col), ("wgt.bin", b_wgt), ("perm.bin", perm.astype("<u4"))):
        raw = b.tobytes()
        (OUT / name).write_bytes(raw)
        files[name] = dict(bytes=len(raw), sha256=sha(raw))
        print(f"  {name}: {len(raw) / 1048576:.1f} MB", flush=True)

    # named groups, in graph indices
    G = json.loads(GROUPS_JSON.read_text())["groups"]
    taste = pops["taste"]

    def idx(*names):
        out = []
        for nm in names:
            out += G[nm]["idx"]
        return sorted(set(int(i) for i in out))

    electrodes = {
        "sugar_mouth": dict(label="Sugar cells, mouthparts", idx=idx("mouth_sugar_L", "mouth_sugar_R"), hz=200,
                            note="LB3b + LB3c labellar sugar cells, both sides: the cells our coin rule switched on (200 Hz)"),
        "sugar_leg": dict(label="Sugar cells, legs", idx=idx("leg_sugar_L", "leg_sugar_R"), hz=200,
                          note="LgLG4 leg sugar cells, both sides"),
        "bitter": dict(label="Bitter cells, mouthparts", idx=sorted(int(i) for i in taste["bitter"]["idx"]), hz=200,
                       note="labellar bitter cells (Shiu et al. 2024's set, mapped to MaleCNS: LB1a-d)"),
        "danger_L": dict(label="Danger cells, left eye", idx=idx("LC4_L", "LPLC2_L"), hz=8,
                         note="LC4 + LPLC2 looming-detector cells, left optic lobe: the cells our shortcut drove"),
        "danger_R": dict(label="Danger cells, right eye", idx=idx("LC4_R", "LPLC2_R"), hz=8,
                         note="LC4 + LPLC2 looming-detector cells, right optic lobe"),
    }
    readouts = {k: dict(label=G[k]["note"], idx=G[k]["idx"], family=G[k]["family"])
                for k in ("GF_L", "GF_R", "MN9_L", "DNg100_L", "DNg100_R", "Foxglove_L", "Foxglove_R",
                          "Bluebell_L", "Bluebell_R", "MDN_L", "MDN_R", "P9_L", "P9_R")}
    silence = {
        "GF": dict(label="Escape neurons (giant fibres)", idx=idx("GF_L", "GF_R")),
        "DNg100": dict(label="Forward-walking neurons (DNg100)", idx=idx("DNg100_L", "DNg100_R")),
        "stop": dict(label="Stop-signal candidates (Foxglove, Bluebell)",
                     idx=idx("Foxglove_L", "Foxglove_R", "Bluebell_L", "Bluebell_R")),
        "MN9": dict(label="Tongue motor neurons (MN9)", idx=idx("MN9_L", "MN9_R")),
        "danger": dict(label="All danger cells (LC4 + LPLC2)", idx=idx("LC4_L", "LC4_R", "LPLC2_L", "LPLC2_R")),
    }
    inhib = np.unique(pre_s[w_s < 0])
    stripes = export_stripes(inputs_npz, n, files)
    n_types = export_types(N, n, files)
    meta = dict(
        credit="MaleCNS v1.0, Berg et al., Cell 2026 (CC BY 4.0)",
        model="Shiu et al. 2024 leaky integrate-and-fire, as engine/sim/sim.py (the simulator of the recorded runs)",
        n=int(n), nnz=int(len(pre)), synapses=int(np.abs(cnt).sum()), graph_hash=g["hash"],
        max_abs_count=int(np.abs(cnt).max()), max_out_degree=int(deg.max()), inhibitory_neurons=int(len(inhib)),
        constants=dict(dt_ms=0.1, v0_mV=-52.0, v_reset_mV=-52.0, v_th_mV=-45.0, t_mbr_ms=20.0, tau_ms=5.0,
                       t_rfc_ms=2.2, t_dly_ms=1.8, w_syn_mV=0.275, weight_scale=float(F["weight_scale"]),
                       f_poi=250.0, kick_mV=68.75, delay_steps=18, refractory_steps=22),
        files=files, electrodes=electrodes, readouts=readouts, silence=silence, stripes=stripes, n_types=n_types,
        encoding=dict(varint="LEB128, little-endian base-128", deg="out-degree per neuron, graph order",
                      col="targets per row as numbers in the locality order (ascending; first absolute, then "
                          "differences); perm.bin (uint32 per number) gives each number's graph index",
                      wgt="signed synapse count, zigzag ((w << 1) ^ (w >> 31))"),
        built_s=round(time.time() - t0, 1))
    (OUT / "live.json").write_text(json.dumps(meta, indent=1))
    print(f"live.json written ({meta['nnz']} connections, max |count| {meta['max_abs_count']}, "
          f"max out-degree {meta['max_out_degree']}) in {meta['built_s']} s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    main(*sys.argv[1:])
