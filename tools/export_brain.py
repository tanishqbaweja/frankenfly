"""Build the brain jar's packs (web/data/brain/) from the initial simulation phase's MaleCNS packs.

Inputs (the initial simulation phase's brain renderer assets, built from the public MaleCNS v1.0 release; Berg et al., Cell 2026,
CC BY 4.0): somata.brp, shells.brp, meshes_key_readouts.brp, data.json.

Outputs:
  somata.brp    all 166,700 neurons: pos (uint16 x3, 0.02 um steps, EM frame), family, region
  shells.brp    neuropil shells (brain, optic lobes, nerve cord, neck), decimated, smooth normals
  readouts.brp  the read-out neurons' surfaces (GF L/R, MN9 L, DNg100 L/R, two stop-signal candidates), decimated;
                per vertex: neuron index and path distance from the soma along its skeleton (for spike fronts)
  groups.json   named populations (soma rows), their colours and centroids, the escape subgraph for the scramble view

Usage:  py -I tools/export_brain.py <initial simulation assets dir>
"""
import json
import pathlib
import sys

import numpy as np
from scipy.spatial import cKDTree
import fast_simplification

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "data" / "brain"
sys.path.insert(0, str(ROOT / "engine" / "brain" / "prep"))
import brp  # noqa: E402  (initial simulation phase: the BRP1 writer/reader)

SHELL_FACES = {"CB": 26000, "OL_L": 11000, "OL_R": 11000, "VNC": 18000, "CV": 3000}
READOUT_FACES = {"DNg100_L": 16000, "DNg100_R": 16000, "Foxglove_R": 9000, "Bluebell_R": 9000, "MN9_L": 9000,
                 "GF_L": 16000, "GF_R": 16000}
KEEP_GROUPS = ["LC4_L", "LC4_R", "LPLC2_L", "LPLC2_R", "GF_L", "GF_R", "DNg100_L", "DNg100_R", "P9_L", "P9_R",
               "MN9_L", "MN9_R", "Foxglove_L", "Foxglove_R", "Bluebell_L", "Bluebell_R", "BRK_L", "BRK_R", "MDN_L",
               "MDN_R", "mouth_sugar_L", "mouth_sugar_R", "leg_sugar_L", "leg_sugar_R", "legMN_L1", "legMN_L2",
               "legMN_L3", "legMN_R1", "legMN_R2", "legMN_R3", "T4T5_column1385_R"]


def smooth_normals(pos, idx):
    n = np.zeros_like(pos, dtype=np.float64)
    a, b, c = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    fn = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(n, idx[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return np.clip(np.round(n * 127), -127, 127).astype(np.int8)


def decimate(pos, idx, faces):
    ratio = 1.0 - min(1.0, faces / max(1, len(idx)))
    if ratio <= 0:
        return pos.astype(np.float32), idx.astype(np.uint32)
    p2, i2 = fast_simplification.simplify(pos.astype(np.float32), idx.astype(np.int64), target_reduction=ratio)
    return p2.astype(np.float32), i2.astype(np.uint32)


def main(src):
    src = pathlib.Path(src)
    OUT.mkdir(parents=True, exist_ok=True)

    # somata
    a, m = brp.read(src / "somata.brp")
    brp.write(OUT / "somata.brp", {"pos": a["pos"].astype(np.uint16), "family": a["family"].astype(np.uint8),
                                   "region": a["region"].astype(np.uint8)},
              {"pos_step_um": m["pos_step_um"], "families": m["families"], "regions": m["regions"],
               "credit": "MaleCNS v1.0, Berg et al., Cell 2026 (CC BY 4.0)"})

    # shells
    s, sm = brp.read(src / "shells.brp")
    arrays, parts = {}, []
    for part in [p["name"] for p in sm["parts"]]:
        p2, i2 = decimate(s[part + "_pos"], s[part + "_idx"], SHELL_FACES.get(part, 8000))
        arrays[part + "_pos"] = p2
        arrays[part + "_nrm"] = smooth_normals(p2, i2)
        arrays[part + "_idx"] = i2
        parts.append({"name": part, "faces": int(len(i2)), "verts": int(len(p2))})
    brp.write(OUT / "shells.brp", arrays, {"parts": parts, "units": "um (EM frame)"})

    # read-out neurons
    r, rm = brp.read(src / "meshes_key_readouts.brp")
    vo, io, so = r["vert_off"], r["idx_off"], r["skel_off"]
    P, N, I, NID, D, neurons = [], [], [], [], [], []
    base = 0
    for k, info in enumerate(rm["neurons"]):
        pos = r["pos"][vo[k]:vo[k + 1]]
        idx = r["idx"][io[k]:io[k + 1]].reshape(-1, 3) - vo[k]
        p2, i2 = decimate(pos, idx, READOUT_FACES.get(info["label"], 10000))
        sk = r["skel_pos"][so[k]:so[k + 1]]
        sd = r["skel_dist"][so[k]:so[k + 1]]
        _, near = cKDTree(sk).query(p2)
        dist = sd[near].astype(np.float32)
        soma = sk[int(np.argmin(sd))]
        P.append(p2); N.append(smooth_normals(p2, i2)); I.append(i2 + base)
        NID.append(np.full(len(p2), k, np.uint8)); D.append(dist)
        neurons.append({"label": info["label"], "type": info["type"], "group": info["group"], "bodyId": info["bodyId"],
                        "row": info["row"], "verts": [base, base + len(p2)], "faces": int(len(i2)),
                        "soma": [round(float(x), 2) for x in soma], "max_dist": round(float(dist.max()), 1)})
        base += len(p2)
    brp.write(OUT / "readouts.brp", {"pos": np.concatenate(P), "nrm": np.concatenate(N), "idx": np.concatenate(I),
                                     "neuron": np.concatenate(NID), "dist": np.concatenate(D)},
              {"neurons": neurons, "units": "um (EM frame); dist = path length from the soma along the skeleton"})

    # groups (+ centroids) and the escape subgraph for the scramble explainer
    d = json.loads((src / "data.json").read_text(encoding="utf-8"))
    pos_um = a["pos"].astype(np.float32) * m["pos_step_um"]
    groups = {}
    for g in KEEP_GROUPS:
        if g not in d["groups"]:
            continue
        G = d["groups"][g]
        idx = np.array(G["idx"], dtype=np.int64)
        groups[g] = {"idx": [int(x) for x in idx], "family": G["family"], "colour": G["colour"], "note": G["note"],
                     "centroid": [round(float(x), 2) for x in pos_um[idx].mean(0)]}
    sub = d.get("subgraph_escape_drawable", {})
    keep = {k: sub.get(k) for k in ("what", "n_neurons", "n_links", "min_synapses", "seed", "neurons", "links",
                                     "shuffled_links_clean") if k in sub}
    out = {"credit": "MaleCNS v1.0, Berg et al., Cell 2026 (CC BY 4.0)", "groups": groups,
           "lplc2_gf_links": d.get("lplc2_gf_links"), "escape_subgraph": keep}
    (OUT / "groups.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    sizes = {f.name: f.stat().st_size for f in OUT.iterdir()}
    print("brain packs:", {k: f"{v / 1e6:.2f} MB" for k, v in sizes.items()})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1])
