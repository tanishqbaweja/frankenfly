---
inclusion: always
---

# Structure

```
.kiro/                 steering (this), specs/frankenfly-lab/{requirements,design,tasks}.md, hooks/*.kiro.hook
web/                   the site (GitHub Pages root)
  index.html           the app shell: the Lab, the Operating table, the tour, Evidence and How it works
  css/app.css          tokens, layout and every view
  js/                  app.js (router, state and the Lab), arena.js (the replay iframe), brainjar.js, timeline.js,
                       scoreboard.js, scramble.js, data.js, clock.js, format.js, shuffle.js, fx.js, brp.js
  js/live/             the Operating table:
                         engine.js        the WebGPU brain (WGSL kernels, electrodes, surgery)
                         connections.js   the connection pack, the scramble and the snip
                         decode.worker.js download and decode the pack off the main thread
                         table.js         the table's UI
                         screen.js        the silencing screen
                         scope.js         the read-out traces
                         audio.js         Listen, the audio monitor
  arena/               INITIAL SIMULATION PHASE: the three.js run replay (embed.js is new; changes in it are marked Frankenfly:)
  data/                written by tools/export_*; never edited by hand. live/ is the Operating table's pack.
  assets/, vendor/     third-party assets (CREDITS.md), three.js and the meshoptimizer decoder
engine/                INITIAL SIMULATION PHASE: sim/ (the brain model and the closed-loop jobs; mcns_lib.py builds the graph),
                       runs/ (the 8 recordings and their summaries), brain/ (the offline renderer and pack tools).
                       RESULTS.md is new: the verified numbers, in plain text.
tools/                 exporters: export_data.py, export_brain.py, export_live.py, pack_fly_mesh.mjs
                       checks: honesty_lint.mjs, validate_data.mjs, check_syntax.mjs
                       the live check: validate_live_ref.py + validate_live.mjs
                       browser passes: qa_screens.mjs, perf_pass.mjs, judge_path.mjs; plus serve.mjs
tests/                 node:test + fast-check property tests (P1 to P11 in the design)
```

## Boundaries
- **`engine/` and `web/arena/` were developed in the initial simulation phase.** Edit them only when the app needs it. Mark each change with a
  `Frankenfly:` comment and list it in DEVELOPMENT_HISTORY.md.
- **`web/data/` is generated output.** Change the exporter, re-run it, and let `validate_data.mjs` check the result.
- **Pure logic lives apart from rendering.** Keep it in small modules (clock, format, shuffle, connections, screen
  candidates) so that the tests can import it without a DOM or a GPU.
- **One graphics card is shared.** The live brain and every 3D view use it. A view that is not on screen does not draw:
  the Lab sleeps when another view is shown, and the table's jar pauses when it is scrolled away.
