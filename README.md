# Frankenfly

**A real fruit fly's brain wiring, stitched into a simulated body and a platformer level. Replay its recorded runs and
cut the wires our code plugs into it, then put the whole brain on the operating table, live in your browser. See what
is really alive.**

**Live app:** https://tanishqbaweja.github.io/frankenfly/ · **Five-minute tour:**
https://tanishqbaweja.github.io/frankenfly/#tour · Kiroween 2026, Frankenstein category

**The question:** how much of a "fruit fly brain plays a game" clip is the fly? **Short answer:** its own wiring did
the walking and the stopping; spotting danger was our code ([the numbers](#what-it-found-16-flies-per-brain)).

![Frankenfly: the fly's brain in a glass jar, its escape neurons firing, with our electrode plugged into its danger cells](web/og.jpg)

| The Lab: recorded runs, taken apart | The Operating table: the whole brain, live |
|---|---|
| ![The Lab: a recorded run replays; the fly touches a coin and its tongue neuron flashes in the brain jar](docs/lab.gif) | ![The Operating table, live: switch on the left eye's danger cells and both escape neurons fire](docs/live.gif) |

### Three minutes, three links

1. **[Cut our walking trigger](https://tanishqbaweja.github.io/frankenfly/#lab/brain-real/walk-cut/senses-plugged/go):** a
   recorded fly starts walking on its own walking neurons. 16/16 flies do; with a scrambled brain, 0/16.
2. **[The whole brain, live](https://tanishqbaweja.github.io/frankenfly/#table/stripes):** press *Assemble the brain*
   (about 40 MB, once), and the same moving stripes switch on its walking neurons on your graphics card. This needs
   WebGPU (we run it in Chrome and Firefox); without it you get a 23-second recording.
3. **[Find the backup route](https://tanishqbaweja.github.io/frankenfly/#table/screen-escape):** the page silences 40
   cell types one at a time, and finds the relay that still drives the escape neuron when its direct line is cut.

Or take the [five-minute tour](https://tanishqbaweja.github.io/frankenfly/#tour).

## The chimera

| Part | What it is |
|---|---|
| **The brain** | MaleCNS v1.0. The electron-microscopy wiring map of one male fruit fly's brain and nerve cord: 166,700 neurons (Berg et al., *Cell* 2026, CC BY 4.0). |
| **The spark** | Our PyTorch port of the Shiu et al. 2024 leaky integrate-and-fire model, run on that wiring in 0.1 ms steps. |
| **The body** | NeuroMechFly v2: a six-legged physics fly in MuJoCo, through FlyGym. |
| **The world** | A 3D platformer level in three.js, with coins, walking mushroom enemies and a flagpole. |

Brain and body ran in closed lockstep, one millisecond at a time. We ran 4 setups, each on the real brain and on a
scrambled one, with 16 flies per run. Frankenfly replays those real recordings and lets you take them apart. On the
Operating table, it also runs the whole brain live in your browser.

## Why

In September 2026 a wave of "fruit fly brain plays X" clips went viral. Few of them showed how much of the play came
from the brain and how much from the code around it. Frankenfly is built for science communicators, teachers,
students and curious viewers. It lets you:
- cut the wires our code plugs in, one at a time;
- swap in a scrambled brain as a control;
- watch exactly which simulated neurons fire.

## What you can do in the Lab

1. **Pick a brain.** Choose the real wiring, or a scrambled one. The scrambled brain keeps every neuron and each one's
   number of connections, but sends every connection to a random partner.
2. **Plug or cut our wires:**
   - **WALK:** our walking program drives the legs. Cut it, and its own walking neurons (DNg100) decide when to walk.
   - **SENSES:** our shortcuts. Our code spots each enemy for it, and any touch on a coin counts. Cut it, and only our
     eye model reaches its danger cells, and only mouthparts and feet count on a coin.
3. **Reanimate.**
   - The real recorded run for that setup plays in the arena.
   - Its neurons fire in the 3D brain jar: the giant-fibre escape neuron, the tongue motor neuron, the walking neurons
     and the stop-signal candidates. Each flash is a spike from the recording.
   - The timeline shows every spike next to our code's inputs.
   - When the replay ends, a card sums up what that setup showed. It offers the next cut, in the tour's order, ending
     on the live brain.
4. **Read the scoreboard.** It covers all 16 flies of the setup, real against scrambled, as k/n. Each row is marked
   **fly**, **our code**, **both** or **luck**.

## The Operating table: the whole brain, live

Press **Assemble the brain** and all 166,700 neurons and 25,582,837 connections of MaleCNS v1.0 run live on your
graphics card (WebGPU). It is the same neuron model as the recorded runs, with the same settings. There is no body and no
level, just the brain:
- **Electrodes.** Our electrodes send random spikes into sugar, bitter or danger cells at the rate you set.
  - *Moving stripes* plays back, chunk by chunk, what our eye model fed the 13,579 T4/T5 motion cells during the 1 s
    of moving sky stripes in a recorded run.
- **Read-outs.** Live traces of the neurons the runs read: the escape neurons, the tongue neuron, the walking neurons
  and the stop-signal candidates.
  - **Listen** turns any lane into an audio monitor, as on an electrophysiology rig: one click per spike. The rate
    you hear is the model's. Spikes are read back in short windows, so the click times inside each window are spread
    at random.
- **Surgery while it runs.**
  - *Scramble* the wiring.
  - *Snip* the direct connections from the danger cells to the escape neurons.
  - *Disconnect* a cell type: Shiu et al.'s silencing, where the cells still fire but reach no one.
- **The jar.** Every flash in it is a real simulated spike. Cells our electrodes drive glow amber.
- **Any cell type.** Drive any of MaleCNS's 11,751 named cell types at up to 200 Hz, or add any type as a read-out lane.
  This is open territory: the result is the model's answer, and we have not checked those one by one.
- **The silencing screen.** This is how neuroscientists find a circuit's key cells: silence each candidate, one kind at
  a time, and watch what breaks. The page reruns an experiment twice for each of the 30 or 40 cell types with the most
  synapses onto a read-out neuron, with that type silenced, then ranks the effect. In Chrome on a laptop's built-in
  Intel Iris Xe the three screens take 12 to 20 s; the escape screen takes about 5 s on the same laptop's RTX 3080 Ti.
  - In our runs, with the direct danger-to-escape connections snipped, silencing **PVLP151** (4 cells) cut the right
    escape neuron from 44 to 20 Hz. That is a relay on its backup route.
  - The tongue screen points to **GNG108** (2 cells: 66 to 16 Hz), and the walking screen to **CB0244** (2 cells: 15 to
    5 Hz).
  - "Watch" sets up any row live. All of it is the model's answer.
  - **Screen it** runs the same screen on any cell type you watch, with the inputs you have on. Example: with looming
    on the left, PVLP151 itself (baseline 16 Hz) loses most when our own input cells are silenced; next come PVLP122
    and DNp04 (14 Hz each). If your pick does not fire under those inputs, the page says so instead of ranking zeros.
- **Links.** Every experiment and screen has its own link (`#table/stripes`, `#table/screen-escape`, …). A teacher
  can send a class straight to one, and it runs as soon as the brain is assembled. **Copy link** also captures a set-up
  of your own (its electrodes, any-type drive, watched cell type, snip, disconnects, a screen's silenced type and the
  shuffle), and the link rebuilds it from rest.

Eight experiments are one click away. Each was measured beforehand, 4 runs each (1 s, 1.5 s with the stripes, 2 s for
bitter, 6 s for what outlives the stripes; `npm run cards` re-measures them, and its last run is in
[`engine/live_cards.jsonl`](engine/live_cards.jsonl)):

| Experiment | What happens |
|---|---|
| Sugar on the mouthparts, 200 Hz (our coin rule's input) | Tongue neuron about 77 Hz |
| Moving stripes (the recorded eye-model input) | The walking neurons switch on, first spike at 180 to 373 ms (4 of 4). When the stripes end they keep firing at about 20 Hz (4 of 4): the stripes also start the head-direction cells (EPG, PEN, Delta7), which in this model keep themselves going |
| Stripes and sugar together | Tongue neuron about 80 Hz; the walking neurons never switch on while the sugar is on (4 of 4) |
| The same, with the two stop-signal candidates disconnected | The walking neurons still stay off (no spikes in 3 of 4 runs, 2 stray spikes in the fourth): those two cells are not what keeps it still |
| Looming on the left, 8 Hz | Escape neurons about 75 Hz (left) and 46 Hz (right) |
| The same, with all 311 direct danger-to-escape connections snipped | Left drops to about 7 Hz; right stays at about 43 Hz, through longer routes |
| Stripes and sugar, scrambled wiring | Tongue and walking neurons silent (4 of 4) |
| Bitter, 200 Hz (never used in the runs) | Runaway activity across the brain (within 0.26 s in 3 of 4 runs, at 1.6 s in the fourth): where this simple model breaks |

![The silencing screen: 40 input cell types of the right escape neuron, silenced one at a time; PVLP151 halves it](docs/screen.jpg)

**Checked against the runs' simulator.** We fed `engine/sim/sim.py` (the PyTorch simulator of the recorded runs) and
the browser engine exactly the same random input, and compared every neuron's spike count per 50.4 ms window:

| Input | Spikes, simulator / live | Every neuron identical for |
|---|---|---|
| Danger cells, left eye, 8 Hz | 3,057 / 3,057 | all 504 ms |
| Sugar cells, mouthparts, 200 Hz | 11,091 / 11,091 | all 504 ms |
| Bitter cells, 200 Hz | 29,298 / 29,298 | all 202 ms |

This was measured on our test laptop's Intel Iris Xe graphics.
- **The match can depend on the GPU.** A tiny floating-point detail, such as whether the GPU's shader compiler fuses a
  multiply and an add, can move one spike that sits right at threshold, and in a busy network the change spreads. An
  earlier build of this same kernel diverged that way after 151 ms, with totals still within 0.4%. Other GPUs may too.
- **Speed.** On the same laptop the engine kept up with real time, even at about 480,000 spikes per second.

## What it found (16 flies per brain)

**So how much was the fly?** Its own wiring did the walking and the stopping: with our walking program cut, its walking neurons started it walking when the sky stripes moved, in 16 of 16 flies, and stopped it at 48 of 48 coins. Its tongue neuron fired at 45 of 46 coins its mouthparts reached, with our shortcuts cut. Spotting danger was our code: with only our simple eye model in front of its wiring, its escape neuron warned it in time for 0 of 48 enemies. A scrambled brain never took a step (0 of 16).

| Setup | Real wiring | Scrambled wiring |
|---|---|---|
| All wires plugged | Escape neuron fired before contact: 48/48 enemies. Tongue neuron fired at 48/48 coins. | 0/48 and 0/48 |
| WALK cut | Started walking on its own: 16/16. Stopped at 48/48 coins. | Never took a step: 0/16 |
| SENSES cut | Escape neuron warned it in time: 0/48. Tongue neuron fired at 45/46 coins its mouthparts reached. | 0/48 and 0/46 |
| Every wire cut | Walked 16/16 and stopped at 43/48 coins. Tongue neuron at 40/42 mouthpart coins. Escape in time for only 1/47 enemies, about chance. | Never took a step: 0/16 |

The full tables, with notes, are in [`engine/RESULTS.md`](engine/RESULTS.md). Every number is recomputed from the
per-fly records twice: once by `tools/export_data.py` and once, independently, by `tools/validate_data.mjs`. The runs
were pre-registered: each plan was written before its runs existed.

**Read it honestly.**
- The scrambled brain is a weak control: it goes nearly silent. It shows that the real wiring's routes matter, not
  that every exact connection does.
- The escape failure without the shortcut is a limit of our simple eye model, not a finding about real flies.

## Run it

```bash
node tools/serve.mjs          # then open http://localhost:8765/
```

There is no build step and no install, and it needs no server code. Any static server pointed at `web/` works.
- The 3D views need WebGL2.
- The Operating table needs WebGPU: a recent Chrome, Edge or Firefox on a desktop or laptop. Tested in Chrome and in
  Firefox 161 on Windows (Intel Iris Xe). In Safari's engine (WebKit 26.4) the Lab and every page work; that build has no
  WebGPU, so the Operating table there showed its recording. Real Safari on a Mac, with WebGPU, is not yet tested.

## Checks

```bash
npm install                   # fast-check, for the property tests
npm run check                 # honesty lint + data validation + syntax check + property tests
npm run qa                    # Playwright screenshots of every view at 3 sizes (needs: npm i -D playwright)
npm run perf                  # cold-cache load times on a throttled 20 Mbps connection, and frame times
npm run judge                 # the whole judge path on the live site, led by the end cards
npm run cards                 # re-measure the eight experiment cards on the live engine
```

| Check | What it does |
|---|---|
| `tools/honesty_lint.mjs` | Fails on overclaiming words: "conscious", "uploaded", "sees", "tastes", "eats", a "dodge" that was luck. Also fails on third-party game names. | <!-- honesty-lint: quoted -->
| `tools/validate_data.mjs` | Checks the schema, the 8 runs' files and the spike order. Recomputes all 35 scoreboard counts (and checks the 17 entries that do not apply). |
| `tests/` | Property-based tests (node:test + fast-check). They cover the timeline mapping, spike windows, the activity kernel, the degree-preserving shuffle, k/n formatting, the scoreboard, the live brain's connection pack, its scramble, its snip, the silencing screen's candidate list and the end card's verdict (properties P1 to P11 in the design). |
| `tools/validate_live_ref.py` + `tools/validate_live.mjs` | Run the runs' PyTorch simulator and the WebGPU engine on the same random input, compare every neuron's spike counts, and write `web/data/live/validation.json` (shown on the Results page). |
| `tools/perf_pass.mjs` | A first visit on a throttled 20 Mbps connection. Last run on the live site (Intel Iris Xe): the intro in 0.5 s, the brain jar in 3.3 s, a replay playing 4.0 s after Reanimate when the intro is read for 6 s first (6.8 s on an immediate click). Replay frames have a median of 21 ms. |
| `tools/measure_cards.mjs` | Measures the eight experiment cards on the live engine, 4 seeds each: the read-out rates, the walking neurons' first spikes, and when activity passes 100,000 spikes per second. Every number on the cards comes from it (`npm run cards`). |
| `tools/judge_path.mjs` | The whole judge path at 1366x768 on the live site, led by the end cards: four Lab runs, then the live brain and its stripes. Fails on any page error. Last run: 2.5 minutes, no errors. |
| `tools/pack_fly_mesh.mjs` | Packs the 17.4 MB fly body with meshoptimizer (about 4 MB on the wire) and checks the round trip: positions within 0.001% of each part's box, normals within 0.01°, every triangle kept. |

## How it is built

```
.kiro/      steering (product, tech, structure, science honesty), the Lab spec (requirements, design, tasks), hooks
web/        the static app: index.html, js/ (lab, brain jar, timeline, scoreboard), js/live/ (the WebGPU engine, the
            connection decoder, the Operating table), arena/ (the replay engine), data/ (written by the tools/export_*)
engine/     the simulation (sim/, with mcns_lib.py that builds the MaleCNS graph), the 8 recorded runs (runs/),
            the offline brain renderer (brain/), RESULTS.md
tools/      exporters (export_data.py, export_brain.py, export_live.py), checks, the live-engine check, local server, QA
tests/      property tests
```

### Development with Kiro

Kiro's agentic coding tools supported architecture, implementation, debugging, performance tuning and testing of the
Lab and the live Operating table. The development workflow is spec-driven, with project-specific steering and
repeatable quality checks kept alongside the application code.

| Kiro capability | Role in Frankenfly |
|---|---|
| [Specs](.kiro/specs/frankenfly-lab/) | [Requirements](.kiro/specs/frankenfly-lab/requirements.md) define nine areas of functionality with EARS-style acceptance criteria; the [design](.kiro/specs/frankenfly-lab/design.md) defines the replay architecture, WebGPU engine and correctness properties; the [tasks](.kiro/specs/frankenfly-lab/tasks.md) track implementation and validation against those requirements. |
| [Steering](.kiro/steering/) | [Product](.kiro/steering/product.md), [technology](.kiro/steering/tech.md) and [structure](.kiro/steering/structure.md) establish project conventions. [Science honesty](.kiro/steering/science-honesty.md) keeps simulated neural activity separate from programmed behavior, requires sourced results and documents the limits of the experimental controls. |
| [Hooks](.kiro/hooks/) | Four checked-in automations connect changes and agent lifecycle events to reproducible quality checks (see below). |
| [Property-based testing](tests/) | Eleven correctness properties (P1–P11 in the design), implemented with Node.js and fast-check, cover time mapping, spike windows, activity, experimental aggregates, graph shuffling, result formatting, connection packing, selective cuts, screening candidates and end-card verdicts. |

The hook configurations connect the specification and steering to executable checks:

| Hook | Trigger | Action |
|---|---|---|
| [Scientific honesty](.kiro/hooks/honesty-lint.kiro.hook) | Relevant user-facing file edits | `node tools/honesty_lint.mjs` |
| [Data validation](.kiro/hooks/validate-data.kiro.hook) | Exporter or selected experimental data edits | `node tools/validate_data.mjs` |
| [Syntax and property tests](.kiro/hooks/tests-on-stop.kiro.hook) | Agent turn completion | `npm run syntax && npm test` |
| [Screenshot QA](.kiro/hooks/screenshot-qa.kiro.hook) | On demand | Agent runs `npm run qa`, reviews the three viewport sizes and addresses findings. |

To reproduce the deterministic checks outside Kiro, install the development dependencies with `npm install` and run
`npm run check`. See [Checks](#checks) for browser QA and the separate PyTorch/WebGPU reference comparison.

**The arena.** It is the original replay engine, embedded through a same-origin iframe. `web/arena/js/embed.js`
exposes play, pause, seek and rate, and publishes the sim clock. The brain jar and the timeline follow that clock
frame by frame.

**The brain jar.** It is drawn directly from the MaleCNS-derived packs:
- 166,700 soma positions;
- the neuropil shells;
- the read-out neurons' real surfaces, with path distances along their skeletons, so each spike can travel outward
  from the soma.

## Development timeline

The simulation pipeline, the eight recorded runs and the level replay were built between 1 and 9 November 2026, for a
video about the same experiment. That is inside the hackathon's submission period. See
[`DEVELOPMENT_HISTORY.md`](DEVELOPMENT_HISTORY.md) for the component breakdown and original import commit; subsequent
interactive application development was specifically for Kiroween.

## Credits

The brain map is MaleCNS v1.0 (Berg et al., *Cell* 2026, CC BY 4.0). The neuron model follows Shiu et al., *Nature*
2024. The body is NeuroMechFly v2 via FlyGym (Apache-2.0). The level models are by Quaternius (CC0), and the sky is
from Poly Haven (CC0). Full list: [`CREDITS.md`](CREDITS.md). Code: MIT.

No living fly was involved. The brain is a simulation running on a wiring map.
