---
inclusion: always
---

# Structure

```
.kiro/                 steering (this), specs/<feature>/{requirements,design,tasks}.md, hooks/*.kiro.hook
web/                   the site (GitHub Pages root)
  index.html           the app shell: Lab, Evidence and How-it-works views
  css/                 app.css (tokens, layout), lab.css
  js/                  app.js (router and state), lab.js (wiring the views), switchboard.js, scoreboard.js,
                       timeline.js, brainjar.js, cables.js, data.js, clock.js, format.js, brp.js
  arena/               PRIOR WORK: the three.js run replay (embed.js is the only new file in it)
  data/                written by tools/export_data.py; never edited by hand
  assets/, vendor/     third-party assets (see CREDITS.md) and three.js
engine/                PRIOR WORK: sim/ (brain model + closed-loop jobs), runs/ (the 8 recordings + summaries),
                       brain/ (offline renderer + pack tools); RESULTS.md (new: the verified numbers, readable)
tools/                 export_data.py, honesty_lint.mjs, validate_data.mjs, qa_screens.mjs, serve.mjs
tests/                 node:test + fast-check property tests
```

## Boundaries
- **`engine/` and `web/arena/` are prior work.** Edit them only when the app needs it. Mark each change with a
  `Frankenfly:` comment and list it in PRIOR_WORK.md.
- **`web/data/` is generated output.** Change the exporter, re-run it, and let `validate_data.mjs` check the result.
- **Pure logic lives apart from rendering.** Keep it in small modules (clock, format, setups, shuffle, windows) so
  that the tests can import it without a DOM.
