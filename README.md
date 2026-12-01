# Frankenfly

**A real fruit fly's brain wiring, stitched into a simulated body and a platformer level. Cut the wires our code plugs
into it and see what is really alive.**

**Live app:** {{LIVE_URL}} · **Demo video:** {{VIDEO_URL}} · Kiroween 2026, Frankenstein category

![The Frankenfly Lab: the recorded run, the brain jar with our code's wires, the spike timeline and the switchboard](docs/lab.jpg)

## The chimera

| Part | What it is |
|---|---|
| **The brain** | MaleCNS v1.0. The electron-microscopy wiring map of one male fruit fly's brain and nerve cord: 166,700 neurons (Berg et al., *Cell* 2026, CC BY 4.0). |
| **The spark** | Our PyTorch port of the Shiu et al. 2024 leaky integrate-and-fire model, run on that wiring in 0.1 ms steps. |
| **The body** | NeuroMechFly v2: a six-legged physics fly in MuJoCo, through FlyGym. |
| **The world** | A 3D platformer level in three.js, with coins, walking mushroom enemies and a flagpole. |

Brain and body ran in closed lockstep, one millisecond at a time. The fly ran 8 setups, 16 flies each. Frankenfly
replays the real recordings and lets you take them apart.

## Why

In September 2026 a wave of "fruit fly brain plays X" clips went viral. None of them showed how much of the play came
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
4. **Read the scoreboard.** It covers all 16 flies of the setup, real against scrambled, as k/n. Each row is marked
   **fly**, **our code**, **both** or **luck**.

## What it found (16 flies per brain)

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

There is no build step and no install, and it needs no server code. Any static server pointed at `web/` works. A
WebGL2 browser is required for the 3D views.

## Checks

```bash
npm install                   # fast-check, for the property tests
npm run check                 # honesty lint + data validation + property tests
npm run qa                    # Playwright screenshots of every view at 3 sizes (needs: npm i -D playwright)
```

| Check | What it does |
|---|---|
| `tools/honesty_lint.mjs` | Fails on overclaiming words: "conscious", "uploaded", "sees", "tastes", "eats", a "dodge" that was luck. Also fails on third-party game names. | <!-- honesty-lint: quoted -->
| `tools/validate_data.mjs` | Checks the schema, the 8 runs' files and the spike order. Recomputes all 52 scoreboard numbers. |
| `tests/` | Property-based tests (node:test + fast-check). They cover the timeline mapping, spike windows, the activity kernel, the degree-preserving shuffle, k/n formatting and the scoreboard (properties P1 to P6 in the design). |

## How it is built

```
.kiro/      steering (product, tech, structure, science honesty), the Lab spec (requirements, design, tasks), hooks
web/        the static app: index.html, js/ (lab, brain jar, timeline, scoreboard), arena/ (the replay engine),
            data/ (written by tools/export_data.py and tools/export_brain.py)
engine/     the simulation (sim/), the 8 recorded runs (runs/), the offline brain renderer (brain/), RESULTS.md
tools/      exporters, checks, local server, screenshot QA
tests/      property tests
```

The build is spec-driven, from `.kiro/specs/frankenfly-lab/`:
- **Requirements** in EARS form.
- **Design** with six correctness properties.
- **Tasks.**

The steering files keep every change inside the honesty rules. The hooks automate four things:
- the honesty lint on every text edit;
- data validation whenever the exporter or the data changes;
- the property tests after each agent turn;
- a screenshot QA pass on demand.

**The arena.** It is the prior-work replay engine, embedded through a same-origin iframe. `web/arena/js/embed.js`
exposes play, pause, seek and rate, and publishes the sim clock. The brain jar and the timeline follow that clock
frame by frame.

**The brain jar.** It is drawn directly from the MaleCNS-derived packs:
- 166,700 soma positions;
- the neuropil shells;
- the read-out neurons' real surfaces, with path distances along their skeletons, so each spike can travel outward
  from the soma.

## Prior work

The simulation pipeline, the eight recorded runs and the level replay were built between 1 and 9 November 2026, for a
video about the same experiment. That is inside the hackathon's submission period. See
[`PRIOR_WORK.md`](PRIOR_WORK.md) for exactly what came from there; everything after that commit was built for
Kiroween.

## Credits

The brain map is MaleCNS v1.0 (Berg et al., *Cell* 2026, CC BY 4.0). The neuron model follows Shiu et al., *Nature*
2024. The body is NeuroMechFly v2 via FlyGym (Apache-2.0). The level models are by Quaternius (CC0), and the sky is
from Poly Haven (CC0). Full list: [`CREDITS.md`](CREDITS.md). Code: MIT.

No living fly was involved. The brain is a simulation running on a wiring map.
