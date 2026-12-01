---
inclusion: always
---

# Science honesty: rules for every word, label and number

The app's whole value is that it does not overclaim. These rules apply to UI text, data files, README, video and
Devpost copy. `tools/honesty_lint.mjs` enforces the word rules on `web/` and the README. Run it after every change to
user-facing text.

## Words
- **Never** say the fly is conscious, uploaded, thinking, learning or smart. Never say it sees, tastes or eats.
  - "Sees" is out: it gets **our eye model**. Our optics and motion detector feed its motion-sensing cells. The eye panel
    is never "what the fly sees".
  - "Tastes" and "eats" are out: say **sugar-sensing cells switched on** and **coin touched / used up**.
- **"Dodged" or "escaped"** is said only when its escape neuron (GF) fired in time before contact and our jump cleared
  the enemy.
  - An enemy that missed it after an early or chance spike is **"missed it (luck)"**.
  - In level run 3, 5 of the 8 misses (arm F) and 2 of 3 (arm E) were early background spikes.
- **The scrambled brain is a weak control.** Its brain goes nearly silent.
  - It shows that the real wiring's routes matter.
  - It does not show that each exact connection matters.
  - Never write "only its exact wiring can do this".
- **Walking.** The walking program is always ours. When WALK is cut, *when* it walks or stands comes from its own
  walking neurons, read through our mapping.
- **Model, not fly.** Say "the model's neurons" or "its simulated neurons" where a reader could take it for a living
  fly. No living fly was involved; MaleCNS was mapped from one fly's tissue.

## Labels: whose is it
Every visible behaviour carries one of two owners:
- **FLY**: a spike in its simulated neurons, on the real (or scrambled) MaleCNS wiring.
- **OUR CODE**: everything else. That covers:
  - the walking program;
  - the jump and landing assist;
  - the tongue animation (its timing comes from the MN9 spikes);
  - the eye model;
  - the coin rule;
  - the danger-cell shortcut;
  - the moving sky stripes;
  - the camera, sparkles and labels.

## Numbers
- Every number comes from the verified per-arm summaries in `engine/runs/*/summary.json.gz`, as restated in
  `engine/RESULTS.md`. Where a report and its verifier disagreed, the verifier's number won, and RESULTS.md keeps that
  value.
- Show k/n, never a bare percentage.
- Medians carry their n.
- Never show a setup we did not simulate as if we had.
