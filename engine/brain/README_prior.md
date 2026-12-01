# Brain renderer (BR takes): how to drive it

A three.js r170 page that draws the real MaleCNS v1.0 map (CC BY 4.0, "MaleCNS v1.0, Berg et al., Cell 2026 (CC BY 4.0)")
with the activity runs from `research/visuals/activity`, one take per JSON spec, frame by frame through a deterministic
`window.renderAt(t)`. Renders run on Colab T4 runtimes (headless Chromium, WebGL2 through ANGLE Vulkan on the T4), never
on the laptop; the laptop only authors specs, builds bundles and runs small single-frame probes.

## Folders

| Path | What |
|---|---|
| `web/brain.html`, `web/js/*.js` | the renderer page (`main.js` take assembly and `renderAt`, `layers.js` shaders, `post.js` post chain, `activity.js` spike read-out, `util.js` easing, time map, camera rig, `brp.js` pack reader) |
| `web/vendor/three.module.js` | three.js 0.170.0 (MIT), copied from `game/vendor` |
| `assets/` | the data packs (BRP1 format, `prep/brp.py`), built on Colab by `prep/prep_job.py`; md5s in `assets/PREP.json` |
| `takes/<id>.json` | one spec per take, written by `author_takes.py`; `takes/INDEX.json` lists them with their plan shots and narration origin |
| `author_takes.py` | the creative direction: every take's camera, layers, time map and cues, from the real word timings |
| `prep/` | `select_neurons.py` (which skeletons to fetch), `prep_job.py` (Colab CPU: fetch + simplify + pack), `subset_meshes.py`, `brp.py` |
| `render/` | `make_bundle.py`, `drive_colab.py` + `guard_colab.py` + `launch_detached.ps1` (laptop side), `rt_setup.py` + `rt_status.py` + `colab_worker.py` (runtime side), `probe.cjs` (a local single-frame probe) |

## The packs (assets/)

| Pack | Content |
|---|---|
| `fibres.brp` | 12,329 real neuron skeletons (every non-input neuron that fires in runs a, b, d and the closed-loop 88001 re-run; the named groups; every best-path neuron; the escape subgraph; 1,200 firing T4/T5 cells; 6,000 random others), soma-rooted, twigs < 5 um pruned, Douglas-Peucker 0.8 um: 4.97 M nodes; per node uint16 position (0.02 um), parent, path distance from the soma |
| `somata.brp` | all 166,700 neurons: position, region, input role, read-out family |
| `shells.brp`, `shells_wire.brp` | brain / optic lobes / nerve cord / neck neuropil shells (quadric-simplified, Taubin-smoothed); a coarse copy for the wireframe |
| `meshes_key.brp` | 148 key neurons' surfaces (read-out neurons, stop cells, MN9, 8 + 8 right-eye LC4/LPLC2, the T4/T5 column, leg motor neurons, sugar cells, every best-path neuron), quadric-simplified from the full-resolution meshes, each with its full skeleton and per-vertex nearest skeleton node |
| `mesh_full_GF_R.brp`, `mesh_full_LPLC2_R_20103.brp` | full-resolution surfaces for close-ups (1.86 M and 0.52 M faces) |
| `spikes_<run>.brp` | every neuron's spike times (CSR, ms) for runs a, b, c, d and the three closed-loop re-runs |
| `data.json` | groups, best paths, the BR-B synapse sites (LPLC2 20103 onto GF_R, 48) and all danger-cell synapses onto both giant fibres, the escape subgraph, read-outs and events |

Rebuild: `py -I tool/prep/select_neurons.py <root> tool/prep/selection.json`, then `make_bundle.py prep` and a CPU job
(`"kind": "prep"`) through the driver; the result lands in the driver's out dir: copy it into `assets/` and check the md5s
against its `PREP.json`. A full prep took 5.5 min on a Colab CPU runtime; downloads are from storage.googleapis.com/flyem-male-cns.

## Make a take

1. Add a function to `author_takes.py` and call `take('<id>', ['<p>.<shot>', ...], '<what it shows>', fn)`. The shot keys
   are `paragraph.shot index` in `project/visual_plan_gpt.json`; `wt(p, 'phrase')` gives a word's narration time and
   `rel(t)` turns it into take time (take t = 0 is 1 s before the first shot's first word: the handle).
2. `py -I tool/author_takes.py <root>` writes `takes/<id>.json` and `takes/INDEX.json`.
3. Probe one frame locally (small, laptop GPU via ANGLE D3D11):
   `node tool/render/probe.cjs <id> 2.0,4.5 <out dir> --w 1920 --h 1080 --ss 1 --gpu [--q "mk=meshes_key_readouts.brp"]`
   (`mk=` swaps in a smaller key-mesh pack; `meshes_key_readouts.brp` holds the 7 read-out meshes).
4. Bundle and render on Colab (below).

## The spec (main.js reads these keys; envelopes are `[[t, value], [t, value, 'ease'], ...]`)

| Key | Meaning |
|---|---|
| `dur`, `fps`, `alpha` | length (s), 60, transparent output (ProRes 4444 with alpha) |
| `packs` | `{fibres, somata, shells: false}` to skip a pack; `wire: true` loads the wireframe shells |
| `time` | `{run: 'a_real_88001', keys: [[t, sim_ms], ...]}`: piecewise-linear screen time to simulated time; two keys with the same t make a jump (activity cuts to another real moment; camera and structure keep moving) |
| `camera.keys` | `{t, target: [x, y, z] EM um or a name ('cns', 'brain', 'contact', '<mesh key>.soma'), az, el (deg), dist (um), fov, roll, shift: [sx, sy], ease}`. az 0 = in front of the face, 90 = the fly's left side, -90 = its right side; el up. Distance eases in log space |
| `dof` | `{aperture (CoC px at infinity), max, mesh: true}`: ribbons and points blur themselves (width and size grow, energy kept); meshes get a halo-free gather blur from the depth buffer |
| `cut` | `{plane: [nx, ny, nz, d] EM, soft}`: hide n.p + d < 0 (BRAIN_CUT keeps z_em < 430 um: the brain without the nerve cord) |
| `sweep` | the build-up plane of BR-A4: `{n, d: env, soft, band, bandGain}` |
| `shells` | `parts`, `opacity`, `fill`, `rim`, `pow`, `spec`, `tint`, `rimTint`, `partOpacity`, `wire`, `wireTint` |
| `fibres` | `base` (structure brightness), `width` (px), `fraction` (seeded share of plain map neurons drawn), `jitter` (per-neuron brightness spread), `depthCue`, `classes` (`map`, `input`, `go`, `stop`, `jump`, `tongue`, `highlight`: colour, a, spike, gain, glow, w), `classGroups` ({class: [group names]}), `inputDefault: 'map'`, `highlightRows`, `hideRows`, `classEnv` (per-region gain envelopes), spike pulse `speed` (um per screen s), `pulseW`, `pulseDecay`, `glowDecay`, `glowGain`, `pulseGain` |
| `somata` | `um`, `minPx`, `flashGain`, `flashGrow`, `fill` (BR-A6 fill fraction envelope), `classes`, `regionEnv` |
| `meshes` | `[{label, pack ('key' or 'GF_R' / 'LPLC2_R_20103'), key, colour, rimColour, spikeColour, core, rim, rimPow, intensity, opacity, opaque, spikes (false = none), spikeTimes (screen s, illustrative), origin ('soma', a name, or [x, y, z]), invert, reveal (env, um along the spike coordinate), fill {level env, radius, colour, gain}, pulse {Speed, PulseW, PulseDecay, GlowDecay, PulseGain}, glowGain}]` |
| `synapses` | `{set: 'br_b' | 'GF_R' | 'GF_L', t0, t1, radius, dim, colour, core, gain, axis, jitter, pow, ease}`: contact points light one by one between t0 and t1 |
| `split` | `[{x0, x1, run, camera?}, ...]`: side-by-side views (BR-A11) |
| `calib` | `{target: 0.55, t: [...]}` or `false`: the map's structure exposure is calibrated once per take (99.7th percentile of a structure-only render), so framing does not blow out the fibres; deterministic |
| `post` | `exposure`, `bloom`, `grain`, `vignette`, `grade` ('cool' / 'warm'), `tone` ('aces' / 'agx'), `sat`, `lift`, `gain`, `bgCentre`, `bgEdge`, `bgCtr` |
| `track` | names whose screen positions are written per frame (`<id>_track.json`) for the graphics kit's labels |
| `keys` | times of the full-size stills the worker saves (`<id>_kNN.png`) |

Colour = meaning (DESIGN.md direction B): go `#7FD59B`, stop `#C49AF2`, jump `#EF7462`, tongue `#F6C34E`, inputs (danger,
sugar and motion cells) `#7BC7EC`, the map neutral blue-grey `#93A2B5`, generic spikes white.

## Render on Colab

```
py -I tool/render/make_bundle.py render <root> <bundle.tar> BR-A2,BR-A3          # only the packs those takes need
# batch.json: {"out_dir", "log_dir", "max_min", "idle_min", "jobs": [{"session", "profile", "kind": "render", "gpu": "T4",
#              "bundle", "ids": [...], "par": 1, "cap_min": 80}]}
powershell -NoProfile -File tool/render/launch_detached.ps1 -Batch <abs batch.json> -GuardCap 110
```

The driver (detached through WMI, with the guard) creates the session, uploads in 48 MiB parts, runs `rt_setup.py`
(watchdog at `cap_min`, Playwright 1.48 + Chromium, the NVIDIA Vulkan ICD, then the worker in the background), polls
`rt_status.py`, packs, downloads every part with md5 checks, verifies every file against the runtime's `DONE.json` and
stops the session in a finally block. Per take the worker writes `<id>.mp4` (H.264 High, yuv420p, CRF 13, BT.709,
GOP 60) or, for alpha takes, `<id>_4444.mov` (ProRes 4444, yuva444p10le input; ffprobe shows the decoder's
yuva444p12le), `<id>_overblack.mp4` (the same light over black, for Screen/Add compositing) and `<id>_review.mp4`
(over grey), plus `<id>_kNN.png`,
`<id>_track.json` and `<id>_info.json`. Ids starting `LD-` render their `keys` as stills only (look-dev).

Measured on a T4: 20-40 ms to draw a frame at 3840x2160 (2x supersampling, MSAA 4x) plus the PNG capture; about
4-5 fps end to end.

## Determinism

Nothing reads the clock or Math.random: spike visuals come from the run's spike times through the time map, grain is a
hash of pixel and frame number, the per-neuron variation is a seeded hash of the graph row, and the structure exposure is
measured from fixed frames. The same spec and packs give the same frames on the same GPU type (T4).

## Second step (2026-11-04): BR-D, E, F, G, H, I and EM

Everything below is additive: a take that does not use a key renders exactly as before (the first step's 23 takes and
INDEX entries are byte-identical after re-authoring).

New take keys (`web/js/extras.js`, wired in `main.js`):

| Key | Meaning |
|---|---|
| `wires` | the "our code" wire (DESIGN.md: hatching = our code): `[{id, points ([x, y, z] EM um or names), radius (um), tip, tipR, reveal (env 0..1, plugs in along the curve), drive (env 0..1: tip glow, brighter hatching), pulses {t0, t1, every, speed}, fade (env), snip {t, s, gap, pullDelay, pullDur, fadeDelay, fadeDur}}]`. Screen-space hatching (white, 2 px every 11 px at 45 deg) with a 1.5 px edge; after a snip the outer piece pulls back out of frame and the piece left on the cells becomes a dashed outline and fades. Named points `wire.<id>.tip`, `wire.<id>.cut` |
| `graph` | BR-I: `{nodes: [[x, y, z] EM], nodeCls, links: [[a, b (old far end), c (new far end), t0 (reroute start), cls before, dur, cls after]], width, lift, moveGain, over (alpha-over blending), tone, linkClasses: [{colour, a (env)}] x 4, nodeClasses: [{colour, a, size (env)}] x 3}`. Named points `gnode.<i>` |
| `marks` | screen-space marks drawn with Canvas 2D at projected anchors, composited after the tone curve (crisp, no text): `{type: ring / brackets / x / ticks / dot, at (name or EM point), t0, t1, fin, fout, size / r, lw, colour, close (brackets close in 135% -> 100%), in / out (tick counts), inColour, outColour}` |
| `fibres.classTimeEnv` | `{class: env}`: a class's brightness over time (e.g. the danger cells rise while the rest dims); classes can be new names (`leg`) with their own colour |
| `split[i].hideSyn` | hide the contact points in that half (BR-D5's scrambled side) |
| `activity.on` | now also fades the meshes' spikes smoothly (was a hard cut) |
| named points | `grp.<group>` (soma mean) and `grp.<group>.fib` (skeleton-node mean) for every group in `data.json`, for cameras, marks and tracks |
| colours | `signal` `#8CCBF2` (DESIGN B) added to `COL` |

New spike packs (`tool/prep/make_spike_packs.py`, runs locally in seconds; sources, md5s and notes in
`assets/EXTRA_PACKS.json`): `rec88201` and `rec89001` (the level recordings' own read-out spike times; their LC4/LPLC2
channels are population sums, so each population spike is drawn on one cell picked by a seeded hash; rec89001 adds our
coin input re-drawn at the rule's 200 Hz inside the recorded sugar windows), `w2w16` (test W2, world 16: the V-16
clip's episode) and `testNq2t0` (test N, stripes, replicate 0: all 381 leg motor neurons). The probe-only mesh subsets
`assets/mk_d.brp`, `mk_e.brp`, `mk_g2.brp` hold the meshes the local probes need (`--q "mk=mk_d.brp"`).

Authoring: `author_takes.py` now ends by executing `author_takes_r2.py` (the second step's 26 takes), then writes
INDEX.json; run `py -I tool/author_em.py <root>` AFTER it (it writes `takes/EM_spec.json` and adds EM-A / EM-B to
INDEX.json).

## Fix round 1 (2026-11-04): colour that keeps its meaning

Additive like the second step: a key a take does not set keeps the old behaviour, except the defaults listed under
"Changed defaults". Every take was re-authored and re-rendered with these.

| Key | Meaning |
|---|---|
| `post.hue`, `hueLo`, `hueHi`, `white` | hue-preserving highlight curve (M1). Bright light (max channel above `hueLo`..`hueHi`) moves from per-channel ACES to ACES on the max channel with the channel ratios kept, so a lit neuron keeps its design hue and saturation; only light above about 3x display white drifts toward white (`white`). Every take sets `hue: 1`. |
| `post.alphaLo`, `alphaHi` | alpha takes: the light-to-alpha knee (S15 black point; A1-alpha uses 0.11 / 0.55) |
| `meshes[].activeColour`, `actTint`, `tintDecay`, `tintFloor` | activity tint: behind each spike front the surface turns from its idle `colour` to `activeColour` and fades `tintDecay` s after the last spike; `tintFloor` (envelope) keeps a calm "named" tint. Read-out neurons rest in `idle` grey and take their button colour only while they fire. |
| `fibres.classes[c].colour2`, `mix` | a class changes colour over time (e.g. the danger cells neutral until named, input colour while our code drives them) |
| `fibres.regionsPost`, `somata.regionsPost` | region gains applied after the exposure calibration (S5: the plain central brain at 0.55 in whole-map takes; the calibration would undo a gain applied before it) |
| `synapses.gain` | may be an envelope (A5's contact points fade after the cut) |
| `graph.linkClasses[i].w` | per-class link width envelope (BR-I2's bold in/out links) |
| `marks[].type: 'tally'` | `n` bold upright bars beside the anchor (`dx`, `dy`, `h`, `gap`, `lw`, `stagger`); no numerals and no strike-through (a strike means "removed") |
| `alphaPng` | the worker also writes the RGBA PNG sequence and checks every frame is RGBA with real alpha |

Changed defaults (main.js): the `input` fibre and soma classes are drawn in the map tone at rest and only their spikes carry
the input colour; the `go`, `stop`, `jump` and `tongue` fibre classes likewise rest in the map tone and spike in their
colour; colours `idle` (#A9B1BC), `lit` (#F5EADB, the pre-controller warm white) and `pearl` (#EED9BE) are added. The
authoring adds: `readouts(..., pre=True)` (warm white instead of the button colour before 2:41.8), `whole(d)` (whole-map
look: calibration 0.4, central brain 0.55 after calibration), hidden read-out soma points in every take (S16), a deep
merge of spec overrides, and whole frames with the last frame at or after the 1 s tail (S19).

Colab safety (drive_colab.py, guard_colab.py): a stop is retried until a clean `sessions` listing confirms the session is
gone, and "none of ours" is only logged after a sessions call that answered cleanly ("UNVERIFIED" otherwise).

EM-A / EM-B are not three.js takes: `tool/prep/em_job.py` runs on a Colab CPU runtime (`make_bundle.py em <root>
<tar>`, a batch job with `"kind": "em", "gpu": null`). It reads the official neuroglancer scene, opens the EM image
layer and the segmentation with tensorstore over plain HTTPS (storage.googleapis.com/flyem-male-cns, no sign-in),
checks the alignment (the segmentation at the dive synapse's presynaptic point must be LPLC2 20103), fetches one slice
per scale around the synapse (EM-B) and a 61 um x 8 um slab (EM-A), and renders both with numpy/OpenCV in the brain
renders' palette, vignette and grain.
