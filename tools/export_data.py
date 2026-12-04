"""Build web/data/ (setups.json, runs/<id>/{rec,level,neuro}.json) and engine/RESULTS.md from engine/runs/.

Every scoreboard number is RECOMPUTED here from the per-run records in each summary.json, then checked against the
summary's own aggregate (per_arm / aggregate). Any mismatch stops the export. tools/validate_data.mjs repeats the
recomputation independently in JavaScript.

Usage:  py -I tools/export_data.py            (from the repo root)
"""
import gzip
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS = ROOT / "engine" / "runs"
OUT = ROOT / "web" / "data"

# The four wire setups we really simulated (level runs 1-3) x two brains = 8 runs.
SETUPS = [
    {"id": "walk-plugged_senses-plugged", "walk": "plugged", "senses": "plugged", "run": "run1", "arm": None,
     "source": "Level run 1 (16 + 16 flies)",
     "rec": {"real": ("rec_seed99001_real", "level_run1_seed99001"), "scrambled": ("rec_seed99101_scrambled", "level_run1_seed99101")}},
    {"id": "walk-cut_senses-plugged", "walk": "cut", "senses": "plugged", "run": "run2", "arm": "A",
     "source": "Level run 2, arm A (16 + 16 flies)",
     "rec": {"real": ("rec_seed88001_armA_real", "level_run2_seed88001"), "scrambled": ("rec_seed88101_armA_scrambled", "level_run2_seed88101")}},
    {"id": "walk-plugged_senses-cut", "walk": "plugged", "senses": "cut", "run": "run3", "arm": "F",
     "source": "Level run 3, arm F (16 + 16 flies)",
     "rec": {"real": ("rec_seed89201_armF_real", "level_run3_seed89201"), "scrambled": ("rec_seed89301_armF_scrambled", "level_run3_seed89301")}},
    {"id": "walk-cut_senses-cut", "walk": "cut", "senses": "cut", "run": "run3", "arm": "E",
     "source": "Level run 3, arm E (16 + 16 flies)",
     "rec": {"real": ("rec_seed89001_armE_real", "level_run3_seed89001"), "scrambled": ("rec_seed89101_armE_scrambled", "level_run3_seed89101")}},
]

# URL parameters for the arena per level run (the initial simulation phase's documented settings for each run's replay pass).
ARENA_PARAMS = {
    "run1": "jumpcam=causal&pullfit=1&dodgepop=1&blockrow=auto&closetau=0&eatfrom=contact&tonguelook=v4&intro=0",
    "run2": "sky=auto&skyperiod=240&walkchip=auto&raster=auto&labelset=auto&earlyjumps=auto&pullstart=entry&causal=1"
            "&coinfit=1&tonguelook=v5&intro=0&rowjumpgap=1&rowjumppad=0.6&gfrepeat=line&coincode=free&popname=auto"
            "&walkclock=video&walkback=0.2",
    "run3": "sky=auto&skyperiod=240&walkchip=auto&raster=auto&labelset=auto&earlyjumps=auto&pullstart=entry&causal=1"
            "&coinfit=1&tonguelook=v5&intro=0&rowjumpgap=1&rowjumppad=0.6&gfrepeat=line&coincode=free&popname=auto"
            "&walkclock=video&run3=auto",
}

WIRES = {
    "walk": {
        "name": "WALK",
        "plugged": "Our walking program drives its legs the whole time. Its own walking neurons are recorded but not used.",
        "cut": "Its own walking neurons (DNg100) decide when to walk or stand, read through our mapping every 10 ms. Our "
               "program still moves the legs.",
    },
    "senses": {
        "name": "SENSES",
        "strands": ["DANGER", "SUGAR"],
        "plugged": "Our code spots every enemy and switches on its danger cells for it, and any body part touching a coin "
                   "switches on its mouthpart sugar cells.",
        "cut": "No shortcut. Only our eye model reaches its danger cells, through its own wiring. Only its mouthparts or "
               "the tips of its legs on a coin switch on its sugar cells.",
    },
}

BRAINS = {
    "real": {"name": "Real wiring", "text": "The MaleCNS v1.0 wiring map: 166,700 neurons, every connection as mapped."},
    "scrambled": {"name": "Scrambled wiring",
                  "text": "The same neurons, each with the same number of connections in and out, but every connection "
                          "rewired to a random partner. A weak control: this brain goes nearly silent."},
}


def load_gz(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def kn(k, n):
    return {"k": int(k), "n": int(n)}


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


class Mismatch(Exception):
    pass


def check(label, got, want):
    if got != want:
        raise Mismatch(f"{label}: recomputed {got} but the summary says {want}")


def runs_of(summary, arm, wiring):
    return [r for r in summary["runs"] if r.get("wiring") == wiring and (arm is None or r.get("arm") == arm)]


def agg_kn(d):
    return kn(d["k"], d["n"])


# ---------- recomputation per level run ----------

def rows_run1(summ):
    out = {}
    for w in ("real", "scrambled"):
        rs = runs_of(summ, None, w)
        A = summ["aggregate"][w]
        enemies = [e for r in rs for e in r["enemies"] if e.get("triggered")]
        coins = [c for r in rs for c in r["coins"] if c.get("eaten")]  # "eaten" in the summary means touched
        fin = kn(sum(1 for r in rs if r["finished"]), len(rs))
        check(f"run1 {w} finished", fin, agg_kn(A["finished"]))
        esc = kn(sum(1 for e in enemies if e.get("gf_lead_ms") is not None and e["gf_lead_ms"] > 0), len(enemies))
        check(f"run1 {w} gf_before_contact", esc, agg_kn(A["gf_before_contact"]))
        dod = kn(sum(1 for e in enemies if e.get("dodged")), len(enemies))
        check(f"run1 {w} dodged", dod, agg_kn(A["dodged"]))
        mn9 = kn(sum(1 for c in coins if (c.get("mn9_l_spikes") or 0) > 0), len(coins))
        check(f"run1 {w} coins_with_mn9", mn9, agg_kn(A["coins_with_mn9"]))
        out[w] = {
            "walk_started": None,
            "flag": fin, "flag_median_s": med([r.get("time_to_finish_s") for r in rs]),
            "coin_stop": None,
            "tongue": mn9,
            "escape": esc,
            "cleared": dod, "cleared_luck": None,
            "hits": kn(sum(1 for e in enemies if e.get("hit")), len(enemies)),
        }
    return out


def rows_run2(summ, arm):
    out = {}
    for w in ("real", "scrambled"):
        rs = runs_of(summ, arm, w)
        A = summ["per_arm"][f"{arm}_{w}"]
        started = kn(sum(1 for r in rs if r.get("walk_start_ms") is not None), len(rs))
        check(f"run2 {arm} {w} walk_started", started, agg_kn(A["walk_started"]))
        fin = kn(sum(1 for r in rs if r.get("finished")), len(rs))
        check(f"run2 {arm} {w} flagpole", fin, agg_kn(A["flagpole"]))
        touched = [c for r in rs for c in r["coins"] if c.get("touched")]
        stop = kn(sum(1 for c in touched if c.get("stopped")), len(touched))
        check(f"run2 {arm} {w} coins stopped", stop, agg_kn(A["coins_all"]["stopped"]))
        mn9 = kn(sum(1 for c in touched if (c.get("mn9_l_spikes_sugar_on") or 0) > 0), len(touched))
        check(f"run2 {arm} {w} coins mn9", mn9, agg_kn(A["coins_all"]["mn9_fired"]))
        enemies = [e for r in rs for e in r["enemies"] if e.get("triggered")]
        esc = kn(sum(1 for e in enemies if e.get("gf_before_contact")), len(enemies))
        check(f"run2 {arm} {w} gf_before_contact", esc, agg_kn(A["enemies"]["gf_before_contact"]))
        dod = kn(sum(1 for e in enemies if e.get("dodged")), len(enemies))
        check(f"run2 {arm} {w} dodged", dod, agg_kn(A["enemies"]["dodged"]))
        out[w] = {
            "walk_started": started, "walk_start_after_drift_ms": med([r.get("walk_start_ms") - 500 if r.get("walk_start_ms") is not None else None for r in rs]),
            "flag": fin, "flag_median_s": med([(r["finish_ms"] / 1000) if r.get("finished") else None for r in rs]),
            "coin_stop": stop if touched else None,
            "tongue": mn9 if touched else None,
            "escape": esc if enemies else None,
            "cleared": dod if enemies else None, "cleared_luck": None,
            "hits": kn(sum(1 for e in enemies if e.get("hit")), len(enemies)) if enemies else None,
        }
    return out


def rows_run3(summ, arm):
    out = {}
    for w in ("real", "scrambled"):
        rs = runs_of(summ, arm, w)
        A = summ["per_arm"][f"{arm}_{w}"]
        started = kn(sum(1 for r in rs if r.get("walk_start_ms") is not None), len(rs))
        check(f"run3 {arm} {w} walk_started", started, agg_kn(A["walk_started"]))
        mstarted = kn(sum(1 for r in rs if r.get("mapping_walk_start_ms") is not None), len(rs))
        check(f"run3 {arm} {w} mapping_walk_started", mstarted, agg_kn(A["mapping_walk_started"]))
        fin = kn(sum(1 for r in rs if r.get("finished")), len(rs))
        check(f"run3 {arm} {w} flagpole", fin, agg_kn(A["flagpole"]))
        tasted = [c for r in rs for c in r["coins"] if c.get("tasted")]
        mouth = [c for c in tasted if c.get("mouthpart_coin")]
        stop = kn(sum(1 for c in tasted if c.get("stopped")), len(tasted))
        mn9 = kn(sum(1 for c in mouth if c.get("mn9_fired")), len(mouth))
        check(f"run3 {arm} {w} mn9_fired_mouthpart", mn9, agg_kn(A["coins"]["mn9_fired_mouthpart"]))
        enemies = [e for r in rs for e in r["enemies"] if e.get("triggered") and e.get("in_run") and e.get("reached")]
        warned = kn(sum(1 for e in enemies if e.get("cls") == "warned"), len(enemies))
        check(f"run3 {arm} {w} warned", warned, agg_kn(A["enemies"]["warned"]))
        clears_warned = sum(1 for e in enemies if e.get("clear") and e.get("cls") == "warned")
        clears_luck = sum(1 for e in enemies if e.get("clear") and e.get("cls") != "warned")
        check(f"run3 {arm} {w} clears", clears_warned + clears_luck, A["enemies"]["clears"])
        hits = sum(1 for e in enemies if e.get("hit"))
        check(f"run3 {arm} {w} hits", hits, A["enemies"]["hits"])
        walk_cut = arm == "E"
        if walk_cut and tasted:
            check(f"run3 {arm} {w} coins stopped", stop, agg_kn(A["coins"]["stopped"]))
        out[w] = {
            "walk_started": started if walk_cut else None,
            "walk_start_after_drift_ms": med([r.get("walk_start_ms") - 500 if r.get("walk_start_ms") is not None else None for r in rs]) if walk_cut else None,
            "mapping_walk_started": mstarted,
            "flag": fin, "flag_median_s": med([(r["finish_ms"] / 1000) if r.get("finished") else None for r in rs]),
            "coin_stop": (stop if tasted else None) if walk_cut else None,
            "coin_stop_mouth": kn(sum(1 for c in mouth if c.get("stopped")), len(mouth)) if (walk_cut and mouth) else None,
            "tongue": mn9 if mouth else None,
            "escape": warned if enemies else None,
            "cleared": kn(clears_warned, len(enemies)) if enemies else None,
            "cleared_luck": kn(clears_luck, len(enemies)) if enemies else None,
            "hits": kn(hits, len(enemies)) if enemies else None,
        }
    return out


# ---------- scoreboard rows (labels, owners, notes) ----------

def scoreboard(setup, st):
    walk_cut = setup["walk"] == "cut"
    senses_cut = setup["senses"] == "cut"
    run = setup["run"]
    R, S = st["real"], st["scrambled"]
    never_walked = "Never started walking, so it never reached a coin or an enemy."
    rows = []

    def row(key, label, owner, real, scr, note, why_real=None, why_scr=None, extra=None):
        r = {"key": key, "label": label, "owner": owner, "real": real, "scrambled": scr, "note": note}
        if why_real:
            r["why_real"] = why_real
        if why_scr:
            r["why_scrambled"] = why_scr
        if extra:
            r.update(extra)
        rows.append(r)

    if walk_cut:
        row("walk_started", "Started walking on its own", "fly", R["walk_started"], S["walk_started"],
            "Its walking neuron DNg100 began firing after our moving sky stripes started; our mapping switched our "
            f"walking program on {R['walk_start_after_drift_ms']:g} ms after the stripes began (median, real wiring).")
    else:
        row("walk_started", "Started walking on its own", "ours", None, None, "WALK is plugged: our program walks it "
            "from the first step.", why_real="our program", why_scr="our program")

    row("flag", "Reached the flagpole", "both" if walk_cut else "ours", R["flag"], S["flag"],
        ("Our program moves the legs, but only when its own walking neurons say walk." if walk_cut else
         "Our walking program carries both brains to the flag."),
        extra={"median_s": {"real": R["flag_median_s"], "scrambled": S["flag_median_s"]}})

    if walk_cut:
        note = "Stood still within 1 s of the touch (stand bout of 200 ms or more), then walked on."
        if senses_cut:
            note += (f" Where its mouthparts reached the coin it stopped at {R['coin_stop_mouth']['k']}/"
                     f"{R['coin_stop_mouth']['n']}; where only its feet did, far less often.")
        row("coin_stop", "Stopped at the coins", "fly", R["coin_stop"], S["coin_stop"], note,
            why_scr=None if S["coin_stop"] else never_walked)
    else:
        row("coin_stop", "Stopped at the coins", "ours", None, None, "WALK is plugged: our program keeps walking "
            "through the coins.", why_real="our program", why_scr="our program")

    tongue_note = ("Its tongue motor neuron MN9 fired while our code had its sugar cells on. A touch by any body part "
                   "counted (our rule): usually an antenna." if not senses_cut else
                   "Counted at coins its mouthparts reached; only mouthparts and leg tips switch sugar cells on.")
    row("tongue", "Tongue neuron fired at the coins", "fly", R["tongue"], S["tongue"], tongue_note,
        why_scr=None if S["tongue"] else never_walked)

    if not senses_cut:
        esc_note = ("Our code spotted each enemy and switched on its danger cells; its wiring carried that to the "
                    "escape neuron (GF), and our jump followed its spike.")
        if run == "run2":
            esc_note += " One of these spikes came early, with no contact predicted within 400 ms: luck, not a warning."
    else:
        esc_note = ("No shortcut: only our eye model fed its danger cells. Counted inside the pre-registered warning "
                    "window." + (" One in-time spike is about what its background firing gives by chance." if run == "run3" and setup["arm"] == "E" else ""))
    row("escape", "Escape neuron fired in time to warn it" if senses_cut else "Escape neuron fired before contact",
        "fly", R["escape"], S["escape"], esc_note,
        why_scr=None if S["escape"] else never_walked)

    if not senses_cut:
        row("cleared", "Enemies cleared", "both", R["cleared"], S["cleared"],
            "Our jump, started by its escape-neuron spike, carried it over the enemy.",
            why_scr=None if S["cleared"] else never_walked)
    else:
        row("cleared", "Enemies cleared after a warning", "both", R["cleared"], S["cleared"],
            "Cleared after an in-time escape-neuron spike.", why_scr=None if S["cleared"] else never_walked)
        row("luck", "Enemies that missed it by luck", "luck", R["cleared_luck"], S["cleared_luck"],
            "A background escape-neuron spike came early, while the enemy was still small, and our jump happened to "
            "take it out of the way. Not a dodge.", why_scr=None if S["cleared_luck"] else never_walked)
    return rows


# ---------- per-run activity for the brain jar and timeline ----------

def windows(ts, vals, on):
    """Turn a sampled signal into [start, end) windows where on(v) holds."""
    out, a = [], None
    for t, v in zip(ts, vals):
        if on(v) and a is None:
            a = t
        elif not on(v) and a is not None:
            out.append([round(a, 4), round(t, 4)])
            a = None
    if a is not None:
        out.append([round(a, 4), round(ts[-1], 4)])
    return out


def neuro_of(rec, run):
    fr = rec["frames"]
    ts = [f["t"] for f in fr]
    t1 = ts[-1]
    ch = {k: [round(x, 5) for x in sorted(v) if x <= t1 + 1e-9] for k, v in rec.get("spike_times", {}).items()}
    inputs = {}
    drive = [f.get("drive") for f in fr]
    if drive and drive[0] is not None:
        inputs["danger_L"] = windows(ts, [d[0] if d else 0 for d in drive], lambda v: v > 0)
        inputs["danger_R"] = windows(ts, [d[1] if d else 0 for d in drive], lambda v: v > 0)
        if run != "run3":
            inputs["sugar_mouth"] = windows(ts, [d[2] if d and len(d) > 2 else 0 for d in drive], lambda v: v > 0)
    if run == "run3":
        si = rec.get("sugar_inputs", {}).get("windows", [])
        inputs["sugar_mouth"] = [[w["start_s"], w["end_s"]] for w in si if w["kind"] == "mouth"]
        inputs["sugar_leg"] = [[w["start_s"], w["end_s"]] for w in si if w["kind"] == "leg"]
    sky = rec.get("sky_drift")
    if sky:
        inputs["sky"] = [[a, min(b, t1)] for a, b in sky.get("windows_s", []) if a < t1]
    wc = rec.get("walk_command")
    walk = None
    if wc:
        walk = {"t": wc["t"], "mode": wc["mode"], "mapping_mode": wc.get("mapping_mode")}
        n = sum(1 for x in wc["t"] if x <= t1 + 0.01)
        walk = {k: (v[:n] if isinstance(v, list) else v) for k, v in walk.items()}
    keep = {"coin_placed", "coin_touch", "coin_contact", "coin_sugar_off", "enemy_start", "jump_start", "landing",
            "enemy_gone", "hit", "finish", "drift_start", "drift_end", "gf_no_enemy", "spike"}
    ev = []
    for e in rec.get("events", []):
        if e.get("type") in keep and e.get("t") is not None and e["t"] <= t1 + 1e-6:
            x = {"t": round(e["t"], 4), "type": e["type"]}
            for k in ("id", "enemy", "channel", "side", "parts"):
                if k in e:
                    x[k] = e[k]
            ev.append(x)
    ev.sort(key=lambda e: e["t"])
    return {"t0": ts[0], "t1": round(t1, 4), "channels": ch, "inputs": inputs, "walk_command": walk, "events": ev,
            "labels": rec.get("labels", {}), "neuron_info": rec.get("neuron_info", {})}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = {r: load_gz(RUNS / r / "summary.json.gz") for r in ("run1", "run2", "run3")}
    stats = {}
    for s in SETUPS:
        summ = summaries[s["run"]]
        if s["run"] == "run1":
            stats[s["id"]] = rows_run1(summ)
        elif s["run"] == "run2":
            stats[s["id"]] = rows_run2(summ, s["arm"])
        else:
            stats[s["id"]] = rows_run3(summ, s["arm"])

    setups_out = []
    total_bytes = 0
    for s in SETUPS:
        runs = {}
        for brain, (rec_name, level_name) in s["rec"].items():
            rid = f"{s['id']}_{brain}"
            d = OUT / "runs" / rid
            d.mkdir(parents=True, exist_ok=True)
            rec = load_gz(RUNS / s["run"] / f"{rec_name}.json.gz")
            level = load_gz(RUNS / s["run"] / f"{level_name}.json.gz")
            (d / "rec.json").write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
            (d / "level.json").write_text(json.dumps(level, separators=(",", ":")), encoding="utf-8")
            neuro = neuro_of(rec, s["run"])
            neuro["id"] = rid
            (d / "neuro.json").write_text(json.dumps(neuro, separators=(",", ":")), encoding="utf-8")
            total_bytes += sum((d / f).stat().st_size for f in ("rec.json", "level.json", "neuro.json"))
            seed = int(rec_name.split("seed")[1].split("_")[0])
            runs[brain] = {"id": rid, "seed": seed, "t1": neuro["t1"], "dir": f"runs/{rid}/",
                           "arena": ARENA_PARAMS[s["run"]], "source_file": f"engine/runs/{s['run']}/{rec_name}.json.gz"}
        setups_out.append({"id": s["id"], "walk": s["walk"], "senses": s["senses"], "source": s["source"],
                           "runs": runs, "rows": scoreboard(s, stats[s["id"]])})

    doc = {"version": 1, "brains": BRAINS, "wires": WIRES, "setups": setups_out,
           "credit": "MaleCNS v1.0, Berg et al., Cell 2026 (CC BY 4.0)"}
    (OUT / "setups.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    write_results_md(setups_out)
    print(f"setups.json + 8 runs written ({total_bytes / 1e6:.1f} MB of run files); all recomputed numbers match the summaries")


def fmt(v):
    return "n/a" if v is None else f"{v['k']}/{v['n']}"


def write_results_md(setups_out):
    L = ["# Results: the eight runs behind Frankenfly", "",
         "Generated by `tools/export_data.py`. Every k/n below is recomputed from the per-run records in",
         "`engine/runs/<run>/summary.json.gz` and checked against the summary's own aggregate (the export stops on any",
         "mismatch). The runs were pre-registered: each plan was written before its runs existed.", "",
         "Wording rules: see `.kiro/steering/science-honesty.md`. \"Scrambled\" = degree-preserving shuffle of every",
         "connection; a weak control, its brain goes nearly silent.", ""]
    for s in setups_out:
        L += [f"## WALK {s['walk']}, SENSES {s['senses']} ({s['source']})", "",
              "| Row | Owner | Real wiring | Scrambled wiring | Note |", "|---|---|---|---|---|"]
        for r in s["rows"]:
            real = fmt(r["real"]) if r["real"] else r.get("why_real", "n/a")
            scr = fmt(r["scrambled"]) if r["scrambled"] else r.get("why_scrambled", "n/a")
            L.append(f"| {r['label']} | {r['owner']} | {real} | {scr} | {r['note']} |")
        L.append("")
    (ROOT / "engine" / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Mismatch as e:
        print("EXPORT STOPPED:", e)
        sys.exit(1)
