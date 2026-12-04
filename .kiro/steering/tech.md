---
inclusion: always
---

# Tech

## Runtime: a static site, no build step
- Vanilla ES modules, plus three.js 0.170.0 vendored in `web/vendor/three-0.170.0`.
  - Import map: `three` and `three/addons/`.
  - No bundler, no framework, no CDN at runtime. The whole app is the `web/` folder.
- **Hosting:** GitHub Pages, deployed by `.github/workflows/pages.yml` after `npm run check`. No server, login or
  cookies.
- **Browsers:**
  - The Lab and every page: WebGL2 in current Chrome, Edge, Firefox and Safari.
  - The Operating table: WebGPU. It was tested in Chrome and Firefox. Without WebGPU, or if the browser refuses the
    brain, the page says why and plays a recording.
- **Phones:** a stacked layout, a lighter arena look, and cards for wide tables.
- **Budgets, measured by `tools/perf_pass.mjs` on a 20 Mbps connection:**
  - the intro in under 1 s;
  - the brain jar in under 4 s;
  - a replay within 5 s of Reanimate;
  - the live brain at 1x real time on built-in graphics.

## Two WebGL views
- **Arena (`web/arena/`, initial simulation phase).**
  - The three.js replay of one recorded run, embedded as a same-origin iframe.
  - The parent drives it through `window.REPLAY.control` (play, pause, seek, speed) and puts it to sleep when the Lab
    is not on screen.
  - It reads the sim clock from `window.REPLAY.now`.
  - The fly body ships packed (meshoptimizer, `tools/pack_fly_mesh.mjs`) and is decoded back into its original layout.
- **Brain jar (`web/js/brainjar.js`).**
  - A three.js scene of the MaleCNS map: glass neuropil shells, all 166,700 soma positions, the read-out neurons'
    meshes and our code's cables.
  - In the Lab it is driven by the arena's sim clock, from the run's own recorded spike times.
  - On the Operating table it shows live spike counts.

## The live brain (`web/js/live/`, the Operating table)
- **The engine** (`engine.js`) is the model of `engine/sim/sim.py`: the same constants and weight scale, and the same
  step order.
  - One chunk is 18 steps of 0.1 ms. Every connection has the same 1.8 ms delay.
  - Three WGSL kernels run per chunk:
    - `update`: every neuron, its own thread;
    - `fix`: sets up an indirect dispatch;
    - `deliver`: one workgroup per firing neuron, with integer atomics.
  - Poisson input comes from a PCG hash.
  - `tools/validate_live.mjs` compares it with `sim.py` neuron by neuron. The result is in
    `web/data/live/validation.json`, shown on Evidence.
- **The pack** (`tools/export_live.py` writes it; `connections.js` and `decode.worker.js` read it).
  - Neurons are renumbered for locality (by cell type, then position), and `perm.bin` maps them back.
  - The targets are delta-coded varints, and the weights are zigzag varints. That is about 39 MB to download.
  - The pack is cached in Cache Storage. A stalled download is retried.
- **Electrodes, surgery, screen.**
  - Electrodes give Poisson spikes per cell group. There is a custom slot for any cell type, and the recorded stripes
    input is played back on the GPU.
  - Surgery means silence (Shiu's way), snip and scramble.
  - The silencing screen is in `screen.js`.
- **Failure paths.** WebGPU error scopes guard creation. A GPU error mid-run stops the loop with the reason.

## Data (`web/data/`, written by `tools/export_*` from `engine/runs/` and the brain packs)
| File | What it holds |
|---|---|
| `setups.json` | The 8 runs (brain × wires): labels, owners, scoreboard stats with sources, file paths |
| `runs/<id>/rec.json`, `level.json` | The arena's recording and level, minified |
| `runs/<id>/neuro.json` | The brain jar's per-run activity: read-out spike times, input windows and events |
| `brain/*.brp` | BRP1 packs (the reader is `web/js/brp.js`): somata, shells, read-out meshes, cable anchors |
| `live/*` | The Operating table: `live.json`, the connection pack (`deg`, `col`, `wgt`, `perm`), `stripes.bin`, `types.*`, `validation.json` |

## Tools and tests
- **Python 3.11** (numpy, scipy, fast-simplification, torch for the live check) for the exporters.
- **Node 20+** for the checks and tests.
  - `npm run check` runs the honesty lint, the data validation, the syntax check and the property tests. CI runs it
    before every deploy.
  - Browser passes, with Playwright: `npm run qa` (screenshots), `npm run perf` (load times and frame times), and
    `npm run judge` (the whole judge path on the live site).
- **Property-based tests** cover the pure modules. They are P1 to P11 in the design:
  - the time maps, spike windows and scoreboard recomputation;
  - the degree-preserving shuffle;
  - the live brain's connection pack, scramble and snip;
  - the screen's candidate list;
  - the end card's verdict, which must speak of the brain that played.
