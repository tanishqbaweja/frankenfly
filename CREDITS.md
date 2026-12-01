# Credits and licences

The code in this repository is MIT-licensed (see `LICENSE`). Everything listed below keeps its own licence.

## Data

**MaleCNS v1.0** (Janelia FlyEM): the connectome of one male *Drosophila melanogaster* central nervous system.
- Licence: CC BY 4.0. Citation: Berg et al., *Cell* 2026.
- Where it is used:
  - The neuron positions, neuropil shells and neuron surfaces in `web/data/brain/` are derived from it.
  - So is the wiring the simulation ran on (`engine/sim/`).
- Changes: positions quantised to 0.02 µm; meshes decimated; populations grouped.

## Models and methods

**Leaky integrate-and-fire brain model**: Shiu, P.K. et al., "A Drosophila computational brain model reveals sensorimotor processing", *Nature* 2024.
- Our implementation is `engine/sim/sim.py`, a PyTorch reimplementation.

**NeuroMechFly v2 via FlyGym** (NeLy-EPFL): the fly body.
- Licence: Apache License 2.0, copyright 2023-2026 The NeuroMechFly v2 Authors.
- Files: `web/arena/models/neuromechfly/` (the licence copy is in that folder).

## 3D assets (`web/assets/`, full record in `web/assets/LICENSES.txt`)

- **Platformer Game Kit**: Quaternius, CC0 1.0.
- **Ultimate Monsters** (the Mushnub enemy): Quaternius, CC0 1.0.
- **Kloofendal 48d Partly Cloudy (Pure Sky)**: Greg Zaal and Jarod Guest, Poly Haven, CC0.
- **Fly** (backup model): Kohyzazi via Poly Pizza, CC0 1.0.

## Software and fonts

- **three.js 0.170.0**: MIT (`web/vendor/three-0.170.0/LICENSE`).
- **meshoptimizer 0.22.0** decoder, by Arseny Kapoulkine: MIT (`web/vendor/meshoptimizer-0.22.0/LICENSE.md`). It unpacks
  the fly body that `tools/pack_fly_mesh.mjs` packs with the same library's encoder (development only).
- **Space Grotesk**: SIL Open Font License 1.1 (`web/fonts/OFL-SpaceGrotesk.txt`).
- **JetBrains Mono**: SIL Open Font License 1.1 (`web/fonts/OFL-JetBrainsMono.txt`).
- **fast-check**: MIT. Development only, for the property tests.

No living fly was involved. The brain is a simulation running on a wiring map.
