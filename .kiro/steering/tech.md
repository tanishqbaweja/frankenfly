---
inclusion: always
---

# Tech

## Runtime: a static site, no build step
- Vanilla ES modules, plus three.js 0.170.0 vendored in `web/vendor/three-0.170.0`.
  - Import map: `three` and `three/addons/`.
  - No bundler, no framework, no CDN at runtime. The whole app is the `web/` folder.
- **Hosting:** GitHub Pages, deployed by `.github/workflows/pages.yml`. No server, GPU, login or cookies.
- **Browsers:** current Chrome, Edge, Firefox and Safari (WebGL2).
- **Phones:** a stacked layout with a lighter arena look.
- **Budgets:**
  - first view under 25 MB transferred;
  - the Lab interactive in under 4 s on a laptop;
  - 60 fps at 1080p on an integrated GPU with the default look.

## Two WebGL views
- **Arena (`web/arena/`, prior work).**
  - The three.js replay of one recorded run, embedded as a same-origin iframe.
  - The parent drives it through `window.REPLAY.control` (play, pause, seek, speed).
  - It reads the sim clock from `window.REPLAY.now`. This bridge is added by `web/arena/js/embed.js`, and changes
    inside `web/arena/` stay minimal and marked `Frankenfly:`.
- **Brain jar (`web/js/brainjar.js`).**
  - A three.js scene of the MaleCNS map: glass neuropil shells, all 166,700 soma positions, the read-out neurons' meshes
    and our code's cables.
  - It is driven by the arena's sim clock, from the run's own recorded spike times.

## Data (`web/data/`, written by `tools/export_data.py` from `engine/runs/` and the brain packs)
| File | What it holds |
|---|---|
| `setups.json` | The 8 runs (brain × wires): labels, owners, scoreboard stats with sources, file paths |
| `runs/<id>/rec.json`, `level.json` | The arena's recording and level, minified |
| `runs/<id>/neuro.json` | The brain jar's per-run activity: read-out spike times, input windows and events |
| `brain/*.brp` | BRP1 packs (the reader is `web/js/brp.js`): somata, shells, read-out meshes, cable anchors |

## Tools and tests
- **Python 3.11** (numpy, scipy, fast-simplification) for the exporters.
- **Node 20+** for the checks and tests:
  - `node --test` and fast-check;
  - `tools/honesty_lint.mjs`, `tools/validate_data.mjs`;
  - `tools/qa_screens.mjs` (Playwright screenshots).
- **Property-based tests** cover the pure modules: time maps, spike windows, scoreboard recomputation, and the
  degree-preserving shuffle used in the scramble animation.
