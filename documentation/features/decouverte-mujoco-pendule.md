# Feature: Discovering MuJoCo with a pendulum

**Status**: ✅ Done

> These scripts and `models/pendule.xml` were replaced by lesson 00 on 2026-12-15 (`lessons/00-mujoco-warp-pytorch-basics/`, sheet `lecon-00.md`): the model is translated there, the MuJoCo Warp script became MJX (D-008), then MuJoCo Warp again on 2026-12-16 with the new stack (D-021). The text below describes them as they were.
**Priority**: normal
**Milestone**: outside milestones (before the scoping)
**Requirements covered**: none (learning)
**Depends on**: none

## Description

First steps with MuJoCo: write an MJCF model of a pendulum, load it, simulate it on CPU, then simulate 256 pendulums in parallel on GPU with MuJoCo Warp.

## Goal

Understand the model → data → simulation step cycle, and check that batched simulation works on the Jetson GPU.

## Impacted files

- `models/pendule.xml`, `models/pendule_motorise.xml`
- `scripts/01_verifier_modele.py`, `scripts/02_simulation_cpu.py`, `scripts/03_mjwarp_batch.py`

## Expected behaviour

- `01` prints the number of bodies, joints, degrees of freedom, geoms and the timestep.
- `02` simulates 5 s starting from 0.6 rad and prints the angle and velocity every 0.5 s.
- `03` simulates 256 pendulums (initial angles from 0.2 to 1.0 rad) for 500 steps on `cuda:0` and prints the angle of the first and the last one.

### Edge cases

The scripts must be run from the root of the repository (paths built with `os.getcwd()`).

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof | Status |
|---|---|---|---|
| 1 | The three scripts run without error from the root | Manual check: run them (`dev.md`) | ⬜ to prove (no written record of the runs) |

## Notes / Decisions

- `pendule_motorise.xml` is ready but no script uses it yet.
- MuJoCo Warp was then set aside in favour of MJX for training (D-002).
