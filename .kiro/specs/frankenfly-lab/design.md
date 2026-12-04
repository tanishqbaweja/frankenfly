# Design: the Frankenfly Lab

## Overview
The app is one static page (`web/index.html`) with five views: the Lab, the Operating table, the tour, Evidence and
How it works. This document began with the Lab (the first build). The Operating table's design is in the section "The
Operating table (R9)" below.

The Lab holds:
- the **arena**, an iframe running the original replay engine;
- the **brain jar**, its own three.js canvas;
- a **timeline** (canvas 2D);
- the **switchboard** (in `app.js`);
- the **scoreboard**.

The arena owns the clock; every other Lab view follows it.

```
setups.json ─► data.js ─► app state {brain, walk, senses, run, playing, speed}   (app.js)
                               │
          ┌────────────────────┼───────────────────────────┐
          ▼                    ▼                           ▼
 the switchboard        arena iframe (initial simulation phase)     scoreboard.js
 (app.js: controls,     + embed.js bridge             (k/n rows, owners,
  copy, end card)        REPLAY.control / REPLAY.now   sources)
          │                    │ sim clock t
          ▼                    ▼
 brainjar.js (our code's cables, plug/cut) ◄── neuro.json (spikes, inputs, events)
 timeline.js ◄───────────────────────────────┘ (raster + markers, seeks the arena)
```

## Components

### data.js
`loadSetups()` reads `data/setups.json`. `runFor({brain, walk, senses})` returns one of the 8 run entries, or `null`
(never fabricated). `loadNeuro(run)` reads `runs/<id>/neuro.json`.

### Arena bridge (`web/arena/js/embed.js`, imported by `arena/js/main.js` when `?embed=1`)
- **`REPLAY.control`:** `play()`, `pause()`, `toggle()`, `seekSim(t)`, `setSpeed(s)` and `restart()`.
- **`REPLAY.now`:** `{t (sim s), u (video s), paused, speed, t0, t1}`, updated every frame.
- **Messages:** it posts `{type: 'frankenfly:ready' | 'frankenfly:end'}` to the parent.
- **Changes to the engine:** the main loop's `u` advance goes through `embed.js` (speed, pause, seek). The engine's own
  overlays are turned off by URL parameters (`hud=0`, `inset=0`, `label=0`, `callouts=1` for the coin-moment labels)
  so the app's UI is not duplicated.
- **Seeking:** a sim time maps to video time through the engine's own warp (`videoOfSim`).

### clock.js (pure)
`followClock(get)` returns the latest arena `now` with a stale-guard. `simToTimeline(t, t0, t1, w)` maps sim time to
pixels and `timelineToSim(x, ...)` maps back. These are pure and property-tested.

### brainjar.js
- **Scene:** a slow orbiting camera (OrbitControls, damping, auto-rotate off under reduced motion). The coordinate
  system is EM µm, centred on the brain and scaled to 1 = 100 µm.
- **Shells** (`shells.brp`): the brain, the optic lobes and the nerve cord, as fresnel glass with a back-face rim. The
  nerve cord is shown dimmer.
- **Somata** (`somata.brp`): all 166,700 neurons as instanced points.
  - The base colour comes from the family (map grey-blue, inputs blue, go green, stop purple, jump red, tongue yellow).
  - An `activity` attribute is updated from `neuro.json` each frame and draws a flash and halo.
- **Read-out meshes** (`readouts.brp`): DNg100 L/R, the stop-signal candidates, GF, MN9.
  - Each is quadric-decimated to about 12k faces, with per-vertex path distance from the soma.
  - A spike sends a bright front from the soma outward (shader uniform per neuron: the last spike time) and leaves a
    tint that decays.
- **Cables** (in `brainjar.js`): tubes along Catmull-Rom curves from the jar's rim to their targets.
  - **Targets:** the danger cells (LC4/LPLC2, the optic-lobe/central-brain border), the mouthpart sugar cells (GNG)
    and the leg motor neurons (nerve cord).
  - **Look:** a hazard-stripe shader (amber/black).
  - **Driving:** while our code drives, pulses run along the cable.
  - **Cut:** the tube splits at a cut point; the outer piece retracts, and the stub dims to a dashed outline.
- **Activity kernel:** `a(t) = Σ exp(-(t - t_k)/τ)` over spikes in `(t - 5τ, t]`, with τ = 60 ms for read-outs and
  120 ms for populations. Population spikes (LPLC2/LC4 sums) are drawn on one seeded-random cell of the population;
  which cell is illustrative, and the UI says so.

### timeline.js
- **Canvas 2D raster.** Each row has an owner chip (FLY or OUR CODE).
- **Spikes** are ticks, binned when dense.
- **Input windows** are hatched bands: danger drive above 0, sugar input on, sky drift.
- **Markers:** coin touch, enemy contact (hit or cleared), jump start and flag. Clicking a marker seeks there.

### The switchboard (in app.js)
- Three toggles, built as real `<button aria-pressed>` elements styled as knife switches:
  - Brain: Real / Scrambled;
  - WALK: Plugged / Cut;
  - SENSES: Plugged / Cut.
- Each shows a one-sentence description from `setups.json`.
- **Reanimate** is the primary button. Its arc animation is skipped under reduced motion.

### scoreboard.js
Rows come from `setups.json` → `stats[setup][brain]`. Each row is `{key, label, owner, value: {k, n} | null, note,
source}` and is rendered as two columns (real, scrambled). The changed row flashes when a wire flips.

## Data models

### setups.json
```json
{ "version": 1,
  "brains": {"real": {...}, "scrambled": {...}},
  "wires": {"walk": {"plugged": "...", "cut": "..."}, "senses": {...}},
  "setups": [ {"id": "w1s1", "walk": "plugged", "senses": "plugged", "source": "level run 1",
               "runs": {"real": {"id": "r1-real-99001", "seed": 99001, ...}, "scrambled": {...}},
               "rows": [ {"key": "walk_started", "label": "...", "owner": "fly|ours",
                          "real": {"k": 16, "n": 16} | null, "scrambled": ..., "note": "...", "src": "..."} ] } ] }
```

### runs/<id>/neuro.json
```json
{ "id": "...", "t0": 0, "t1": 13.8,
  "channels": {"GF_L": [t...], "GF_R": [...], "MN9_L": [...], "DNg100_L": [...], ...},
  "inputs": {"danger": [[a,b],...], "sugar_mouth": [...], "sugar_leg": [...], "sky": [...]},
  "events": [{"t": 1.78, "type": "coin_touch", "id": "c1"}, ...],
  "labels": {"Walking": "...", ...} }
```

## Error handling
- **A missing or failed file:** a toast plus a retry button. The arena iframe reports errors through `REPLAY.error`.
- **WebGL2 unavailable:** a static fallback (see R1.4).
- **A slow GPU** (median frame time above 34 ms, under about 30 fps, over a 2-second window): the arena reloads with `look=v1` (no post passes), and the brain
  jar drops halos and lowers its pixel ratio.

## Testing strategy
`node --test` with fast-check covers the pure modules.

### Correctness properties
| | Property |
|---|---|
| P1 | `timelineToSim(simToTimeline(t))` gives back `t` to within 1e-9 for any t in [t0, t1] and any width above 0. The mapping is monotonic. |
| P2 | For any sorted spike array and any a ≤ b, `spikesIn(a, b)` returns exactly the elements in [a, b). |
| P3 | The activity kernel is at least 0, is at most the number of spikes in its window, and is never larger later in a gap with no spikes. |
| P4 | For any per-run list of outcomes, the recomputed aggregate k/n equals the summed outcomes. On the real summaries it equals `setups.json`. |
| P5 | The degree-preserving shuffle used in the scramble animation keeps every node's in-degree and out-degree for any graph and seed, and is deterministic per seed. |
| P6 | `formatKN` never prints a percent sign and always prints "k/n" with k ≤ n. |

### Other checks
- `tools/validate_data.mjs` checks the schema, the existence of every run, that spike arrays are sorted and within
  [t0, t1], and that the scoreboard numbers match the recomputation.
- `tools/qa_screens.mjs` takes Playwright screenshots of every view at 1920×1080, 1366×768 and 390×844, so they can be
  checked by eye before release.

## The Operating table (R9)

- **Data.** `tools/export_live.py` writes the pack and `live.json` (constants, electrodes, read-outs, groups to
  silence):
  - it rebuilds the graph with `engine/sim/mcns_lib.build_graph`;
  - it asserts the runs' graph hash and the somata order;
  - it writes CSR out-rows as LEB128 varints: degrees, delta-coded targets, zigzag signed counts.
- **Decoder** (`web/js/live/decode.worker.js`, a module worker). It fetches with progress and keeps the pack in Cache
  Storage under its SHA-256. It decodes into one uint32 per connection (`connections.js`): an 18-bit target and a
  14-bit signed count, about 102 MB.
- **Engine** (`web/js/live/engine.js`, WebGPU).
  - Every connection has the same delay, D = 18 steps. So a chunk of D steps needs only the previous chunk's spikes.
    That is sim.py's exact trick.
  - Per chunk, three dispatches in one compute pass:
    - `update`: one thread per neuron runs D steps in sim.py's order, consumes and zeroes its input slots, and
      appends a spike list;
    - `fix`: builds the indirect dispatch size;
    - `deliver`: one workgroup per firing neuron does atomic integer adds into the next chunk's slots.
  - Driven neurons have no refractory period (Shiu's `poi()`).
  - Random kicks come from a hash of (neuron, step, seed), which the reference check reproduces in numpy.
- **Pacing** (`table.js`). The brain time due is wall time × speed. The engine never runs more than 40 chunks ahead,
  and never has more than two submissions in flight. Activity is read back through two staging buffers, stamped with a
  chunk count.
- **Surgery** (`connections.js`, pure). The scramble is a Fisher-Yates swap of targets only. A snip zeroes the counts of
  the chosen connections. Disconnect is a per-neuron flag that `deliver` skips.

- **Locality.** The exporter renumbers neurons by cell type, then by soma position (a Morton code), so connected cells
  sit close together. That makes the delta-coded targets smaller: the download went from 50 to 39 MB. `perm.bin` maps
  each number back to the graph's own numbering, and the decoder applies it, so the engine sees the runs' graph exactly.
- **The silencing screen** (`screen.js`).
  - Candidates are a read-out's input cell types, ranked by net signed synapses onto it (property P10).
  - Screen it targets any watched cell type instead, under the inputs that are on: the same candidates and runs.
  - Each candidate runs once per seed with that type disconnected, and the screen ranks the drop in the read-out's
    rate.
- **Listen** (`audio.js`).
  - Each read-back window's spike count for one lane becomes that many clicks, spread at random over the window and
    scheduled ahead.
  - A limiter keeps a busy lane from clipping.
- **Failure paths.**
  - WebGPU error scopes guard the creation (the message names the reason, and the recording plays).
  - An uncaptured GPU error stops the loop with its reason.
  - The decoder retries a download that stalls for 15 s, up to three times.
- **One graphics card, shared.**
  - The table's jar draws only while it is on screen, and drops to 30 fps if the brain falls behind real time.
  - The Lab's replay and loop sleep while another view is shown.
- **Run controls.**
  - Restart runs the same set-up from rest, and a stripes playback starts over.
  - All off clears every input and all surgery.
  - The stripes' end is judged by the chunk read back, not the chunks queued ahead, so the prompt agrees with the
    clock.
- **Layout.**
  - The jar and its read-outs share one column. While the controls scroll, the column sticks inside a cell that ends
    with its grid row, so every cut is seen next to its control.
  - Below 1100 px the view is one column, with the read-outs right under the jar.

### Correctness properties (continued)
| # | Property |
|---|---|
| P7 | `decodePack` rebuilds exactly the rows, targets and signed counts that the exporter encoded; `pack` round-trips. |
| P8 | The scramble keeps every row's length and counts and every neuron's in-degree, and it is deterministic per seed. |
| P9 | `snip` zeroes exactly the connections from set A to set B, changes nothing else, and is idempotent. |
| P10 | The screen's `candidates` ranks cell types by their net signed synapse count onto the target cells (excitatory minus inhibitory), keeps only types with a positive total, returns at most `top` of them, and lists every cell of each type. |
| P11 | An end card's verdict speaks of the brain that played: every number it emphasises is that brain's for the setup, and every other number is the setup's for either brain (`tests/verdict.test.mjs`). |
| R9.5 | The engine reproduces `sim.py`: spike totals within 0.5%, and every neuron's counts identical while rounding has not yet diverged (`tools/validate_live.mjs`). |
