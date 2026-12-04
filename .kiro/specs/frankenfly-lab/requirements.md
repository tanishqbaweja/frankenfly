# Requirements: the Frankenfly Lab

## Introduction
The Lab lets a visitor reanimate a real fruit-fly connectome in a platformer level. They choose its brain and which of
our code's wires stay plugged, watch the real recorded run, and see what its own neurons did against what our code did.
All content comes from level runs 1 to 3 (see `engine/RESULTS.md`).

## Requirements

### R1: Reanimate
**User story:** As a first-time visitor, I want to understand the experiment and start it in one click, so that I get
to the interesting part fast.

#### Acceptance criteria
1. WHEN the app loads THEN the system SHALL show:
   - the brain jar with the real MaleCNS map;
   - a one-paragraph introduction;
   - a "Reanimate" control, within 4 s on a laptop connection.
2. WHEN the visitor presses Reanimate THEN the system SHALL load the selected run into the arena and start playback
   within 5 s.
3. WHILE a run loads THEN the system SHALL show a reanimation effect and a progress message, and keep the controls usable.
4. IF WebGL2 is unavailable THEN the system SHALL show a static fallback (poster frames and the scoreboard) and say why.

### R2: Switchboard (brain + wires)
**User story:** As a visitor, I want to swap the brain and cut our code's wires, so that I can see what changes.

#### Acceptance criteria
1. The system SHALL offer three controls:
   - Brain: Real or Scrambled;
   - WALK wire: Plugged or Cut;
   - SENSES wire: Plugged or Cut.
2. WHEN any control changes THEN the system SHALL:
   - select the matching run of the 8 simulated runs;
   - update the scoreboard immediately;
   - load the run when the visitor reanimates, or immediately if a run is already playing.
3. The system SHALL describe each wire state in one plain sentence that names what is ours and what is the fly's.
4. The system SHALL never present a combination that was not simulated as if it had been.
5. WHEN a wire is cut THEN the brain jar SHALL animate that cable being cut. WHEN it is plugged THEN the cable SHALL
   reconnect.

### R3: Arena replay
**User story:** As a visitor, I want to watch the real recorded run, so that I see the behaviour itself.

#### Acceptance criteria
1. The arena SHALL replay the selected recording with the original replay engine:
   - the NeuroMechFly body;
   - coins, enemies, the flagpole and the coin moments.
2. The visitor SHALL be able to play and pause, restart, change speed (1x, 0.5x, 0.25x) and jump to the next event.
3. The arena SHALL expose its sim clock, so the brain jar and timeline stay within one frame of it.
4. WHEN the arena's own HUD overlaps app UI THEN the system SHALL hide the duplicate. The app's timeline and
   scoreboard replace it.

### R4: Brain jar
**User story:** As a visitor, I want to see the real brain map and which neurons fire, so that "the brain did it" is
visible.

#### Acceptance criteria
1. The brain jar SHALL draw:
   - the MaleCNS neuropil shells;
   - all 166,700 soma positions;
   - the read-out neurons: escape (GF), tongue (MN9), walking (DNg100) and the stop-signal candidates.
2. WHEN a read-out channel spikes in the recording THEN its neurons SHALL flash in their colour within one frame of the
   arena clock.
3. WHILE our code drives an input (danger-cell drive, sugar input, moving sky) THEN the matching cable SHALL pulse and
   the input cells SHALL light.
4. The visitor SHALL be able to orbit the brain, and it SHALL idle-rotate when untouched.
5. The jar SHALL credit "MaleCNS v1.0, Berg et al., Cell 2026 (CC BY 4.0)".

### R5: Timeline
**User story:** As a visitor, I want a spike raster with the game events, so that I can see cause and timing.

#### Acceptance criteria
1. The timeline SHALL show rows for:
   - escape (GF L/R);
   - tongue (MN9 L/R);
   - walking (DNg100 L/R);
   - our inputs (danger drive, sugar input, sky drift).
   It SHALL also show markers for coin touches, enemy contacts, jumps and the flag.
2. Clicking or dragging on the timeline SHALL seek the arena.
3. Every row label SHALL say whose it is (FLY or OUR CODE).

### R6: Scoreboard
**User story:** As a visitor, I want the results over all flies, so that one run is not mistaken for the rule.

#### Acceptance criteria
1. For the selected wire setup, the scoreboard SHALL show the real brain and the scrambled brain side by side, over 16
   flies each, as k/n:
   - walking started by itself;
   - flag reached;
   - stopped at coins;
   - tongue neuron fired at coins;
   - escape neuron fired in time;
   - enemies cleared.
2. Each row SHALL carry an owner tag and a source reference. Rows that do not apply SHALL say why (e.g. "our program
   walks it").
3. Luck SHALL be shown as luck: enemies that missed it after early spikes are counted separately.

### R7: Evidence and How it works
**User story:** As a sceptical visitor or judge, I want the method and the controls, so that I can trust or challenge
the numbers.

#### Acceptance criteria
1. The Results view (#evidence) SHALL summarise:
   - the four setups;
   - the escape tests;
   - the shortcut and its false alarm (a retreating swatter);
   - the scrambled control and its limits;
   - the pre-registration.
2. The How-it-works view SHALL show:
   - the pipeline;
   - an ownership table (fly against our code);
   - the limits;
   - the credits and licences;
   - the development timeline disclosure.

### R8: Quality, honesty, accessibility
#### Acceptance criteria
1. User-facing text SHALL pass `tools/honesty_lint.mjs`.
2. `web/data/` SHALL pass `tools/validate_data.mjs`. Every scoreboard number SHALL be recomputed from the summaries and
   match.
3. All controls SHALL work by keyboard and have visible focus. Colour SHALL never be the only carrier of meaning.
4. WHEN the visitor prefers reduced motion THEN the system SHALL drop the idle rotation and the lightning effects.
5. The layout SHALL work from 360 px to 2560 px wide.

### R9: The Operating table (the whole brain, live)
**User story:** As a visitor, I want to run the real wiring myself, not only watch recordings, so that I can test what
its neurons do with my own input and my own cuts.
#### Acceptance criteria
1. WHEN the visitor presses "Assemble the brain" THEN the system SHALL download the full MaleCNS v1.0 connection list
   (every connection the recorded runs used) and run it in the browser with the runs' model and settings (Shiu et al.
   2024 LIF, weight scale 0.6).
2. Nothing of the live brain SHALL download before that press. WHEN WebGPU, or a large enough GPU buffer, is missing
   THEN the system SHALL say so and point to the Lab.
3. The system SHALL let the visitor:
   - switch electrodes on sensory cell groups at a chosen rate;
   - scramble the wiring (keeping degrees);
   - snip the direct danger-to-escape connections;
   - disconnect cell types (Shiu's silencing);
   - pause, restart the same set-up from rest, switch every input and all surgery off at once, and change the speed.
4. The system SHALL show live firing rates of the read-out neurons the runs used, and live activity of all 166,700
   neurons in the brain jar, colouring the cells our electrodes drive as ours.
5. The engine SHALL be checked against the runs' simulator (`engine/sim/sim.py`) on the same random input, and the
   result SHALL be published on the Results view.
6. Every number on an experiment card SHALL come from runs of this engine, and the card SHALL say so.
