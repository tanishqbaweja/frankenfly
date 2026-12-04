# Implementation plan: the Frankenfly Lab

- [x] 1. Data foundation
  - [x] 1.1 Write `engine/RESULTS.md`: the verified per-arm numbers for level runs 1 to 3, each with its source key. _Requirements: R6.1, R8.2_
  - [x] 1.2 Write `tools/export_data.py`, which builds `web/data/setups.json` and `runs/<id>/{rec,level,neuro}.json` for the 8 runs. _Requirements: R2.1, R3.1, R4.2, R5.1, R6.1_
  - [x] 1.3 Export the brain packs: somata, shells, decimated read-out meshes and cable anchors (`web/data/brain/`). _Requirements: R4.1_
  - [x] 1.4 Write `tools/validate_data.mjs`: schema, files, sorted spikes, and recomputed scoreboard equal to the stored one. _Requirements: R8.2_
  - [x]* 1.5 Property tests P2 (`spikesIn`), P4 (aggregate recomputation) and P6 (`formatKN`). _Requirements: R6.1, R8.2_

- [x] 2. Arena embed bridge
  - [x] 2.1 Write `web/arena/js/embed.js` and the minimal `Frankenfly:` hooks in `arena/js/main.js`: control API, `REPLAY.now`, ready and end messages. _Requirements: R3.2, R3.3_
  - [x] 2.2 Embed URL presets per run family (runs 1 to 3), with the engine overlays the app replaces turned off. _Requirements: R3.1, R3.4_
  - [x] 2.3 Check that every one of the 8 runs loads and plays in the iframe, with a screenshot each. _Requirements: R3.1_

- [x] 3. App shell and Lab layout
  - [x] 3.1 `index.html`, design tokens (dark lab theme, meaning colours), header and views, responsive grid. _Requirements: R1.1, R8.5_
  - [x] 3.2 `app.js` state and URL hash (`#lab/real/walk-cut/senses-plugged`) so that setups can be linked. _Requirements: R2.2_
  - [x] 3.3 Switchboard with knife-switch toggles, descriptions and Reanimate (with its effect and reduced-motion fallback). _Requirements: R1.2, R1.3, R2.1–R2.4, R8.3, R8.4_
  - [x] 3.4 Scoreboard with owner tags, k/n, notes and sources, and the changed-row flash. _Requirements: R6.1–R6.3_
  - [x] 3.5 Player controls: play and pause, restart, speed, next event, and keyboard shortcuts. _Requirements: R3.2, R8.3_

- [x] 4. Brain jar
  - [x] 4.1 Scene, camera and orbit, shells as glass, the somata point cloud with family colours. _Requirements: R4.1, R4.4, R4.5_
  - [x] 4.2 Read-out meshes with spike fronts and tints driven by the arena clock. _Requirements: R4.2_
  - [x] 4.3 Population and input lighting (danger cells, sugar cells, motion cells). _Requirements: R4.3_
  - [x] 4.4 Our code's cables: hazard shader, drive pulses, cut and plug animation. _Requirements: R2.5, R4.3_
  - [x]* 4.5 Property test P3 (activity kernel). _Requirements: R4.2_

- [x] 5. Timeline
  - [x] 5.1 Raster rows with owner chips, input bands and event markers. _Requirements: R5.1, R5.3_
  - [x] 5.2 Click and drag to seek; marker jumps. _Requirements: R5.2_
  - [x]* 5.3 Property test P1 (the timeline mapping round-trips). _Requirements: R5.2_

- [x] 6. Evidence and How-it-works views
  - [x] 6.1 Evidence: the four setups summary, the escape tests, the shortcut's false alarm, the scrambled control and its limits, the pre-registration. _Requirements: R7.1_
  - [x] 6.2 How it works: the pipeline diagram, the ownership table, the limits, credits and licences, development timeline. _Requirements: R7.2_
  - [x] 6.3 Scramble explainer: a small graph rewired by the degree-preserving shuffle. _Requirements: R7.1_
  - [x]* 6.4 Property test P5 (the shuffle keeps degrees). _Requirements: R7.1_

- [x] 7. Quality gates and release
  - [x] 7.1 `tools/honesty_lint.mjs`, run over `web/` and the README. _Requirements: R8.1_
  - [x] 7.2 `tools/qa_screens.mjs`: Playwright screenshots of every view at 3 sizes, reviewed at full size (Lab, tour, Operating table gate, live table and screen, Evidence, How it works). _Requirements: R8.5_
  - [x] 7.3 Performance pass: load budget, frame time, slow-GPU fallback, WebGL2 fallback (`tools/perf_pass.mjs`). On the live site, 20 Mbps, cold cache, Intel Iris Xe: intro 0.5 s, brain jar 3.3 s, Reanimate to playing 4.0 s after 6 s on the intro, 6.8 s on an immediate click (17 s before the fly body was packed and prefetched); replay frames median 21 ms. A software GPU switches to the light look; without WebGL2 the page says why and keeps the scoreboard. _Requirements: R1.1, R1.4_
  - [x] 7.4 README, CREDITS.md, LICENSE (MIT) and the Pages workflow; deploy and smoke-test the live URL. _Requirements: R1.1_

- [x] 8. The Operating table (the whole brain, live)
  - [x] 8.1 `tools/export_live.py`: rebuild the runs' graph, assert the hash and the somata order, write the pack and `live.json`. _Requirements: R9.1_
  - [x] 8.2 `connections.js` and the module-worker decoder with progress and Cache Storage. _Requirements: R9.1, R9.2_
  - [x] 8.3 `engine.js`: the WebGPU update, fix and deliver kernels, electrodes, disconnect, snip and scramble. _Requirements: R9.1, R9.3_
  - [x]* 8.4 Property tests P7 to P9 (`tests/connections.test.mjs`). _Requirements: R9.3_
  - [x] 8.5 The reference check against `sim.py` (`tools/validate_live_ref.py`, `tools/validate_live.mjs`) and the Evidence section. _Requirements: R9.5_
  - [x] 8.6 The UI: gate, jar live mode, electrodes, surgery, read-outs and five experiments with measured numbers. _Requirements: R9.2–R9.4, R9.6_
  - [x] 8.7 Deploy and a live smoke test: assemble, then the sugar, snip and bitter experiments with no errors. _Requirements: R9.1_
  - [x] 8.8 Moving-stripes electrode: play back the recorded eye-model input (`stripes.bin`, 555 chunks × 13,579 cells) on the GPU. Check it in the reference simulator first (walking neurons on with the real wiring, off when scrambled), measure the cards (4 seeds), and add the stripes, stripes + sugar and stop-candidate cards. _Requirements: R9.3, R9.6_
  - [x] 8.9 Any cell type: `types.bin` and `types.json` (11,751 MaleCNS types), plus a drive electrode (slot 15) and a watch lane on any type, with autocomplete and a "not checked one by one" note. Experiment links `#table/<id>`. _Requirements: R9.3, R9.4_
  - [x] 8.10 The silencing screen (`screen.js`).
    - Candidates: a read-out's strongest excitatory input types, from the real wiring.
    - One type silenced at a time, 2 seeds each, a ranked bar chart, "Watch" for any row, and `#table/screen-<id>` links.
    - Check it in the engine first: escape PVLP151 (44 → 20 Hz), tongue GNG108 (66 → 16), walking CB0244 (15 → 5).
    - Property test P10.
    _Requirements: R9.3, R9.4_

- [x] 9. After release: what a judge would hit first
  - [x] 9.1 Fail cleanly. If a browser's WebGPU rejects a shader or a buffer, catch it with error scopes, give the reason and play the recording. Stop the loop on a GPU error mid-run. Test both by injecting failures, and run the whole table in Firefox 161. _Requirements: R9.1_
  - [x] 9.2 First replay under 5 s. Pack the 17.4 MB fly body with meshoptimizer (`tools/pack_fly_mesh.mjs`, round trip checked, pixel diff against the raw body). Prefetch it while the level builds and warm it while the intro is read. Preload the jar's packs. Measure with `tools/perf_pass.mjs`. _Requirements: R1.1, R1.2_
  - [x] 9.3 Guide the next step:
    - the quiet-brain hint offers a first experiment and a jump to all 8;
    - a finished replay shows its result (the scoreboard's own sentence) and the next cut along the tour's path.
    _Requirements: R1.1, R9.6_
  - [x] 9.4 Phones. The Lab intro fits, with the tour link. The Evidence tables become one card per row. _Requirements: R8.5_
  - [x] 9.5 Keep the effect in view and the pace short. Each of these is tested at 1366x768 (`tools/judge_path.mjs`, `npm run judge`: the full path on the live site in 2.5 minutes):
    - starting an experiment from the cards brings the jar back;
    - Reanimate from the switchboard brings the arena back;
    - a screen started from a link scrolls to its bars;
    - the one second of stripes can be played again;
    - replays run at 1x;
    - Next event skips to the end card when nothing is left.
    _Requirements: R1.2, R9.6_
  - [x] 9.6 Share the graphics card fairly. The brain and the jar run on the same GPU:
    - the jar draws only while it is on screen, which took the silencing screen at 1800x1200 from 70 to 233 s down to 20 s, and the README and gallery screenshots were retaken;
    - if the brain still falls behind real time, the jar drops to 30 fps for the visit (at 1800x1200, 0.54 to 1.04x became a steady 1.00x).
    _Requirements: R9.1, R9.4_
  - [x] 9.7 Listen. An audio monitor on any read-out lane gives one click per spike (Web Audio, off until chosen). The rate is the model's, and the click times are spread inside each read-back window, as the tooltip says. Checked: listening to the left escape neuron during looming gave 78.8 clicks/s, in line with its measured rate under looming (about 75 Hz over 4 runs). _Requirements: R9.4_
  - [x] 9.8 A stalled download no longer freezes the assembly. With no bytes for 15 s the worker aborts and retries, up to three times, and takes back that attempt's progress. After three stalls the page says so and plays the recording. Tested with a held first request for `col.bin`: the brain assembled with no error. _Requirements: R9.1_
  - [x] 9.9 The Lab sleeps while another view is on screen. Its hidden replay kept drawing at 30 fps, and its page loop kept redrawing the timeline and the jar, so after a Lab run the silencing screen took about 17 minutes instead of 20 s. The replay now skips drawing when told it is asleep (and a replay that loads late stays asleep), and the Lab loop idles; the screen after a Lab run takes 18 s. Waking on return was checked. _Requirements: R9.1, R1.2_
  - [x] 9.10 Honest about the visitor's machine:
    - a returning visitor's gate says the brain is cached on this device (it then assembles in about 1.5 s);
    - a device that runs the brain below 0.7x real time for 4 s is told that the read-outs still match the cards, because every rate is per second of brain time. Checked under 40x CPU throttling (0.1x) and with none (no note).
    _Requirements: R9.1, R9.4_
  - [x] 9.11 A graphics card that never answers becomes an explained failure within a minute: "did not answer", shown with the recording, and a brain that arrives late is discarded. Tested with a `requestDevice` that never resolves: the page explained itself at 65 s. _Requirements: R9.1_
  - [x] 9.12 The Lab has "Copy link" too. It gives a link that opens the current setup and plays it, like the tour's `/go` links. Tested: the copied link opened WALK cut / SENSES plugged and played it. _Requirements: R2.1_
  - [x] 9.13 Screen it: the silencing screen on any watched cell type, under the inputs that are on (a drive on any cell type included; the stripes left out). It takes the top 30 input types, 2 seeds each. A pick that does not fire under those inputs is explained instead of ranked. Checked: PVLP151 under looming (baseline 16 Hz: PVLP122 and DNp04 take it to 14 Hz), MDN with nothing on ("does not fire"), and the escape screen still correct afterwards. _Requirements: R9.3, R9.4_
  - [x] 9.14 Restart and All off. "Reset" only rewound the brain's clock, so the last experiment's electrode and snip stayed on and the status still named the screen's experiment. Now Restart runs the same set-up from rest (a stripes playback starts over), All off clears every input, the snip, the disconnects, the screen's silencing and the scramble, and the "Live: the screen's experiment" line clears as soon as the set-up changes. Checked in the browser: Restart after "Cut the direct line" kept the danger electrode and the 311 cut and took brain time from 2.5 s to 0.2 s; All off after a scramble, a disconnect and the snip left the real wiring with nothing on, and the brain went quiet. _Requirements: R9.3_
  - [x] 9.15 A second cold review, at a 1366x650 laptop window and on a phone, found ten problems. Fixed and checked:
    - With every input off, the brain kept firing after the stripes while the page said it has no activity of its own. Measured (`npm run cards`, 4 of 4 runs): from 2 to 6 s, 42,600 to 44,300 spikes/s and the walking neurons at 18.6 to 20.8 Hz, carried by the head-direction cells (PEN_a, PEN_b, EPG, Delta7). After bitter the runaway goes on; after sugar or looming activity dies within 2 s. A note under the read-outs now says why when it happens, and the stripes card states it.
    - The end card covered the fly at the flagpole: it now sits above the fly, and on a phone under the replay.
    - The SENSES-cut replay showed "0 coins used up" while its card said the tongue neuron fired: the card now says what the counter counts (this fly's tongue neuron fired 34 times; our walking program carried it through its coins).
    - Labels in the jar overlapped each other and the credit line: a firing label now steps around the fixed ones (checked: 8 labels at a coin of the WALK-cut replay, no overlaps).
    - On a short window the sticky jar was cut under the header: there only the read-outs stick now.
    - A screen started from its panel finished below the fold: the panel was the last on the page, so room is now kept for its results and its cards come to the top.
    - On a phone the jar came after the switchboard: it now sits under the replay. The next run's recording downloads while an end card is read: on the live site, Next then plays in 1.0 s instead of 2.1 s.
    - Wording: How's heading over six cards, a cut-off table cell, a plainer run label, Evidence notes on the test names and on the two escape measures, and "So how much was the fly?" answered in one paragraph.
    _Requirements: R1.2, R9.4_
  - [x] 9.16 A third cold review, of the paths the second skipped (any cell type, Screen it, the screens' rows, surgery, Listen, Copy link, keyboard), at a 1440x820 MacBook Air window, found ten problems. Fixed and checked:
    - The Drive switch: typing a name and clicking the switch turned it off again (the name box's change event switched it on first). It stays on now.
    - A scrambled replay's end card quoted the real wiring's numbers ("it still started walking (16/16)"). It now speaks of the brain that played.
    - Screen it on the stripes set-up left the stripes out, so the walking neurons "did not fire". The stripes are included now (0.8 s runs, as in the walking screen): DNg100's screen ran 62 runs in 16 s.
    - Copy link on a set-up of your own gave a bare #table. It now gives a set-up link (inputs, drive, watch, snip, disconnects, a screen row's silenced type, the shuffle seed), and a fresh page rebuilt it exactly.
    - Reconnect left "with PVLP151 silenced" in the status; a disconnected read-out lane now says "disconnected: reaches no one" (its cells still fire, as in Shiu's silencing); New shuffle says what it did.
    - Space after clicking "Set it up" restarted the experiment (the button kept the focus); a mouse click now leaves no button focused, so Space pauses.
    - Names: Foxglove, Bluebell, moonwalker, giant fibre and P9 find their MaleCNS types (GNG458, DNg60, MDN, DNp01, DNp09), and a name that matches none offers the nearest (PEN: PEN_a(PEN1), PEN_b(PEN2)).
    - The read-outs' time labels have their own strip under the lanes, Listen names the watched lane, and the note on activity that keeps going sits above the traces.
    _Requirements: R9.3, R9.4_
  - [x] 9.17 A fourth cold review, on a phone (412x915 and 360x740, as a judge opening the Devpost link), found ten problems. Fixed and checked in phone emulation:
    - On a phone the replay carried no whose-is-it labels at all (label=0 hid them), and in a narrow frame they ran over the score. The replay now hides them in a frame under 560 px and the page shows the same words under it, readable (disclosed in DEVELOPMENT_HISTORY.md).
    - Back needed two presses after each run: every new replay added a history entry. The replay's page is now replaced, not navigated; one Back returns to the tour.
    - On the live table a tap on a control showed nothing: the read-outs were 1,000 to 2,000 px away. Their rates are now pinned to the bottom of the screen while their panel is out of view, disconnected lanes struck through.
    - Finger-sized controls (22 px boxes in 38 px rows, 52x30 switches, a 36 px Listen menu), smaller jar tags, the WALK-cut tag gone at once when WALK is plugged, Evidence's colour key before its table, hover looks only where there is hover, a dimmer poster behind the intro, and a one-line coin-counter aside.
    _Requirements: R1.2, R9.4_
  - [x] 9.18 A fifth cold review, for keyboard-only and screen-reader use (the Impact criterion asks "how accessible"), found nine problems. Fixed and checked with the keyboard alone and an accessibility snapshot:
    - The read-outs were canvas only: a screen-reader user could run every experiment and never learn its result. The canvas label now carries the current rates, and an experiment's rates are said once, 1.5 s in ("Looming on the left, after 1.6 s: Escape neuron, left 78 hertz, Escape neuron, right 35 hertz; the other 3 are silent").
    - Focus fell to the page whenever the pressed control hid itself (Reanimate, Assemble, an end card's Next, "Try: looming") or the view changed. It now moves to the new content: the player, the assembly message, the first experiment, the read-outs, the view. The end card is said and its Next focused.
    - The whole scoreboard was a live region (378 words per switch); only its verdict is now. One polite announcer says results: a run starting and ending, the assembly, an experiment, the snip, a screen's finding.
    - The jar's "firing" tags sat in the accessibility tree even with nothing firing; the tag layer is hidden from it.
    - A keyboard press no longer scrolls its control away; the result is said instead.
    - Panel titles are headings (15 on the table), a skip link leads to the view's first heading, controls name their action ("Snip ...", "Disconnect: ...", "Set up experiment 1: ...", the tour's "Open it: <step>"), and Evidence's rows have row headers and say which number is the real and which the scrambled wiring.
    Lighthouse accessibility stays at 100 on the Lab, Evidence and the table. _Requirements: R1.2, R9.4_
  - [x] 9.19 A numbers audit: every number in the app, the README and the Devpost text checked against its source. Fixed:
    - The card measurements were not kept. `npm run cards` now writes its rows to `engine/live_cards.jsonl` (committed), and it measures the scramble card with the shuffle visitors get (it used another seed). Every card number matches the new run; bitter's runaway came at 0.14, 0.23, 0.26 and 1.62 s, so its card now says "within 0.26 s in 3 of 4 runs" (it said "a quarter of a second").
    - Evidence said every number on it was recomputed by the checks; only the setups' 35 counts are (the escape tests come from the initial simulation phase's reports). `validate_data` now reports 35 counts and 17 entries that do not apply, not "52 numbers".
    - Corrected: the download is about 39 MB (38.6 MB of wiring and 2.7 MB of stripes measured on the live site, not 36); a screen runs each cell type twice; the any-type drive goes up to 200 Hz; "never switch on while the sugar is on"; the mapping reads every 10 ms; the scramble caption matches its drawing.
    - The three screens re-run after the neuron renumbering give the published findings: PVLP151 44 to 20 Hz, GNG108 66 to 16 Hz, CB0244 15 to 5 Hz. The table keeps up with real time on the Intel Iris Xe even at 482,000 spikes/s (its own readout: 0.99x).
    _Requirements: R9.5, R9.6_
  - [x] 9.20 A sixth cold review, in Firefox 161 on the Intel Iris Xe at a 1281x743 window, found ten problems (one, shader compiler warnings, was not actionable). Each was checked in Chrome before fixing, and a two-lens review of the fix (state and layout, every finding re-checked by a second agent) found five more problems in it, now fixed too:
    - The top bar scrolled away after about 700 px on every long page: the body was one window tall, so the sticky bar left with it. The body now grows with the page.
    - Copy link after a screen gave the screen's link and dropped the Watch; with a Watch set it now gives the whole set-up. A screen on your own pick no longer hands out, or re-runs, an earlier screen's link.
    - "All off" and "Set up from a link" stayed in the status line after later changes; they now clear like the other statuses, and Reconnect clears a link's silencing status.
    - After an end card's Next, the last run's wiring, glow and label stayed up for seconds under the new setup's switches. The jar now shows the new wiring at once and the timeline says "Loading the run…". The review found that this reset crashed a Reanimate pressed before the Lab's jar had loaded (the loading screen stayed up): only a ready jar is touched now, a jar that finishes later takes the run (which also ends a false "Could not load this run" when the run beat the jar), and a failed jar is dropped.
    - At 1281x743 the quiet-brain hint covered the nerve cord and met the jar credit: on a wide jar it now sits beside the brain, with the stripes prompt; elsewhere it sits above the credit. The note on activity that keeps going slides in to its own height while the read-outs make room (they jumped 89 px), without replaying on a return to the view, and the read-outs repaint while they resize (they went blank).
    - The device note waited for 0.7x real time (Firefox there ran at 0.75x and said nothing); it now shows below 0.85x. The screen's intro no longer promises "seconds" (a screen took 50 s there); measured in Chrome, the three screens take 12 to 20 s on the Iris Xe and the escape screen 5 s on an RTX 3080 Ti, now the numbers in the README.
    - The gate's note on what a link sets up came only after the checks; the gate's recording showed the bar from before the Tour (cropped off); the Drive and Watch boxes cut off their examples on narrow windows.
    _Requirements: R9.3, R9.4_
