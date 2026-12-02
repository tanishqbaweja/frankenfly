# Prior work (disclosure)

Frankenfly stands on an engine we built between **2026-11-01 and 2026-11-09**, for a YouTube video about putting a
fruit-fly connectome into a platformer level. That is inside the Kiroween 2026 submission period, which opened on
2026-10-30.

That engine came into this repository as one commit, `Prior work: import the fly-brain engine (built 2026-11-01..09)`.
It went in unchanged, apart from four things:
- **Removed:** the internal run reports and the replay's developer log. They hold machine paths and account names. The
  verified numbers they contain are restated in [`engine/RESULTS.md`](engine/RESULTS.md).
- **Renamed:** a third-party game name was replaced with "platformer" in three docstrings, in the recordings' free-text
  notes, and in the asset-licence record.
- **Trimmed:** the asset-licence record lost its list of assets that were never downloaded.
- **Compressed:** the recordings are gzipped.

## What the prior work is

| Path | What it is |
|---|---|
| `engine/sim/` | The science, in seven parts (below). The jobs ran on a Colab T4 with FlyGym 2.1.0 / MuJoCo-Warp. |
| `engine/runs/` | The eight recorded runs the app replays (gzipped), their level files, and the per-run result files. |
| `engine/brain/` | An offline three.js brain renderer for the MaleCNS map, plus its BRP pack tools. |
| `web/arena/` | The three.js replay of a recorded run. It draws the NeuroMechFly body, the level, the coin moments, the spike raster and the provenance labels. |
| `web/assets/`, `web/vendor/` | Third-party assets (CC0, CC-BY, Apache-2.0) and three.js 0.170.0 (MIT). Details are in [`CREDITS.md`](CREDITS.md). |

The seven parts of `engine/sim/`:
- **The brain model:** our PyTorch port of the Shiu et al. 2024 leaky integrate-and-fire model (`sim.py`).
- **The graph builder:** builds the MaleCNS v1.0 graph (`graph2.py`).
- **The reference check:** compares the port against Brian2 (`brian_ref.py`, `compare_brian.py`).
- **The level-run jobs:** brain and NeuroMechFly body in closed lockstep (`job_l1.py`, `job_l2.py`, `job_l3.py`).
- **The eye model:** `eyes2.py`.
- **The coin and contact rules:** `contact_*.py`, `geo_*.py`.
- **The exporters and analyses:** `export_*.py`, `finalize_*.py`, `descriptives_l3.py`.

## What was built for Kiroween

Everything in the git history after the prior-work commit. That covers:
- the Frankenfly app in `web/`, outside `web/arena/`: the lab, the switchboard, the scoreboard and the brain jar;
- the arena's embed bridge;
- four changes inside the arena's own code:
  - **The neutral level look** (`level.js`, behind `?neutral=1`, which the Lab always sets). The "?" blocks become
    plain crates and the pipes turn stone grey, so the level reads as a generic platformer.
  - **The embed bridge's hooks** (`main.js`): play, pause, seek and rate, the sim clock, and no drawing while the Lab
    page is not on screen.
  - **Load time** (`fly.js`, `main.js`). The arena reads the fly body that `tools/pack_fly_mesh.mjs` packs, decoded
    back into the original layout, and starts downloading it while the level builds. The drawing is unchanged.
  - **Labels on a phone** (`css/replay.css`). In a frame under 560 px wide the one-line labels and the run tag are
    hidden; the Lab page shows the same words under the replay, where they are readable. Wider frames are unchanged.
- the data exporters and checkers in `tools/`;
- the tests;
- the `.kiro` steering, specs and hooks.

## Added later from the same prior work

- `engine/sim/mcns_lib.py` is the MaleCNS graph builder the recorded runs used, unchanged (md5
  cb2602225c19bfa67d6f92fe59d1e1cd). It was copied in for the Operating table, so that `tools/export_live.py` rebuilds
  exactly the runs' graph and checks it against their hash.
- `web/data/live/stripes.bin` is new, but its numbers come from the prior work. It is a recorded run's input log
  (run 2 arm A, fly 88001: the eye model's rate for each T4/T5 cell in every 1.8 ms chunk), cut to the 1 s of moving
  stripes and coded into bytes by `tools/export_live.py`.
- Everything else the Operating table uses was built for Kiroween:
  - the WebGPU engine;
  - the connection pack and its exporter;
  - the reference check against `engine/sim/sim.py`;
  - the UI.
