# Feature: PPO training of a planar biped with MJX

**Status**: ✅ Done (first version) — results to be documented
**Priority**: high
**Milestone**: outside milestones (before the scoping)
**Requirements covered**: EQ-04 and EQ-05 to apply to the next experiments
**Depends on**: `decouverte-mujoco-pendule.md`

## Description

A planar biped (`models/bipede.xml`, 9 degrees of freedom, 6 motors) learns to stand and move forward, with PPO written in JAX. The physics runs with MJX on GPU, 1024 environments in parallel; the policy is then watched in the native MuJoCo viewer.

## Goal

Get a policy that makes the biped move forward without falling, and have a fast training pipeline for the next experiments.

## Impacted files

- `models/bipede.xml`
- `scripts/train_biped.py`
- `scripts/biped_policy.npz`

## Expected behaviour

- Observation (17): pelvis height, tilt, x/z/pitch velocities of the pelvis, 6 joint angles and 6 joint velocities, clipped to ±10.
- Action (6): motor commands in [-1, 1], applied for 4 steps of 5 ms (50 Hz).
- Reward: `upright × height × (0.5 + 1.5 × forward speed clipped to [-0.5, 1.5])` − 0.015 × ‖action‖² − 0.05 × pitch velocity²; −10 on a fall or divergence.
- Fall: pelvis below 0.5 m or tilt beyond 0.7 rad for 3 steps in a row; episode limited to 800 steps (16 s).

### Edge cases

- Diverging simulation (`nan`): the episode ends with the penalty.
- `--render` without a display: fails with "could not create window".

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof | Status |
|---|---|---|---|
| 1 | Training runs on GPU and saves a policy | `biped_policy.npz` present, `log_std` between −1.0 and −0.4 (exploration has decreased) | ✅ observed on 2026-12-13 |
| 2 | The biped moves forward without falling during a full episode | Measure to be defined (see `questions.md` Q1) | ⬜ to prove |

## Notes / Decisions

- First version in native MuJoCo on CPU (commit `941d85a`), converted to MJX (commit `9c935af`): D-002, D-003, D-005.
- The command, seed, duration and numbers of the training run that produced `biped_policy.npz` were not recorded (EQ-04).
- Improvement ideas found while analysing the code: see the backlog in `pilotage/tasks.md`.
