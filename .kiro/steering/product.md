---
inclusion: always
---

# Product: Frankenfly

## One line
A real fruit fly's brain wiring, stitched into a simulated body and a platformer level. Cut the wires our code plugs
into it and see what is really alive, then run the whole brain live (no body) on the Operating table.

## The chimera (Kiroween 2026, Frankenstein category)
Four parts that were never meant to meet, stitched into one browser app:

| Part | What it is |
|---|---|
| The brain | MaleCNS v1.0, the electron-microscopy wiring map of one male fruit fly: 166,700 neurons (Berg et al., Cell 2026, CC BY 4.0) |
| The spark | Our PyTorch port of the Shiu et al. 2024 leaky integrate-and-fire model, run on that wiring |
| The body | NeuroMechFly v2: a physics fly with six legs, run in MuJoCo through FlyGym |
| The world | A 3D platformer level in three.js, with coins, walking mushroom enemies and a flagpole |

## Who it is for and why
- **The problem.** In September 2026 a wave of "fruit fly brain plays X" clips went viral. Few of them show how much
  of the play came from the brain and how much from the code around it, so viewers can rarely judge the claim.
- **The people.** Science communicators, teachers, students and curious viewers, who need a hands-on way to see what a
  connectome does and does not do.
- **What they get.** Frankenfly answers the question with real, pre-registered runs, a scrambled-brain control and
  every piece labelled.

## The core loop (the Lab)
1. Pick a brain: the **real wiring** or a **scrambled wiring**. The scrambled one keeps every neuron and its number of
   connections, but rewires where they go.
2. Plug or cut **our code's wires**:
   - **WALK**: our walking program drives the legs all the time. Cut it, and its own walking neurons (DNg100) switch the
     program on and off through our mapping.
   - **SENSES**, two strands cut together:
     - Plugged: our code spots each enemy and pokes its danger cells, and any touch on a coin pokes its mouthpart sugar cells.
     - Cut: only our eye model reaches its danger cells, and only mouthparts and feet on a coin reach its sugar cells.
3. Hit **Reanimate**. The real recorded run for that setup plays in the arena, and its neurons fire in the brain jar.
4. The scoreboard shows what the fly's own neurons did against our code, over all 16 flies of that setup, real against
   scrambled.

There are 2 brains × 4 wire setups = 8 runs. All of them were really simulated (level runs 1 to 3). When a replay
ends, a card gives its result and the next cut along the tour's path.

## The second half (the Operating table)
The whole brain, live on the visitor's own graphics card: 166,700 neurons and 25,582,837 connections, with the same
model and settings as the recorded runs, checked spike for spike against their simulator.
1. **Assemble the brain.** It is about 40 MB, cached after the first time. The glass jar fills with its neurons as the
   wiring downloads.
2. **Electrodes** drive sugar, bitter or danger cells at a chosen rate, or play back the input our eye model gave
   13,579 motion cells during the moving stripes. Any of the 11,751 named cell types can be driven or watched.
3. **Surgery while it runs:** disconnect a cell type (Shiu's silencing), snip the direct danger-to-escape connections,
   or scramble the wiring.
4. **Read-outs** trace the escape, tongue, walking and stop-signal neurons live. **Listen** makes any lane click once
   per spike.
5. **Eight experiments** carry their measured numbers, and **the silencing screen** ranks which cell types a read-out
   needs. Every experiment and screen has its own link.

There is no body and no level on the table: what happens there is the model's answer, and the page says so.

## The tour
Seven one-click steps from the first replay to the live brain, for anyone who has seen a "fly brain plays…" clip.
Teachers can send any step as a link.

## Tone
- Halloween mad-science lab: the brain in a jar, cables with hazard stripes for our code, a lightning-crackle Reanimate.
- Science comes first, though. Every claim is plain and checkable, and the spooky look never costs legibility.

## Success
- A judge understands the question in 10 seconds and gets their first answer within one minute: cut the SENSES wire and
  the escape neuron stops warning it in time.
- Within a minute of Assemble, the same judge sees the whole brain answer the moving stripes live. `npm run judge`
  walks this path.
- Every number on screen can be traced to a run file in `engine/runs/` and to `engine/RESULTS.md`, or, on the table,
  to a measured run of the live engine.
- Every effect happens where the visitor is looking, and a view that is not on screen does not take the graphics card.
