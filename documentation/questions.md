# Open questions

> Questions whose answer belongs to the project owner, not to the technique. The AI does not decide in their place: it writes them down here and carries on with the rest.

## Q1 — Success criterion for the biped's walk
**Context**: the current reward already gives a bonus for standing still; without a measured criterion, we cannot tell when the experiment has succeeded.
**Questions**:
1. Which forward speed and which duration without falling do you aim for (for example 0.5 m/s during the 16 s of an episode)?
2. Does the quality of the gait matter (alternating steps, no sliding), or only the distance?
**Related sheet**: `documentation/features/entrainement-bipede-ppo-mjx.md`
**Raised on**: 2026-12-13
**Answer** (2026-12-13, scoping phase 3): at least 0.5 m/s on average during the 16 s of an episode, without falling, alternating the feet (near-human walk). See `cadrage.md` → Success.

## Q2 — What comes after the planar biped
**Context**: the README talks about humanoid robots; today the project has a 2D biped.
**Questions**:
1. Next target: 3D biped, full humanoid, model of a real robot?
2. Should a policy one day run on a physical robot?
**Related sheet**: none yet (scoping)
**Raised on**: 2026-12-13
**Answer** (2026-12-13, scoping): open, chosen over time (more complex robots, other exercises); no real robot in the first version. See `cadrage.md` → First version.

## Q3 — The author's personal metrics
**Context**: on top of the lesson evaluation protocol (RM-03), the author wants to track other metrics for their own use.
**Questions**:
1. Which ones, and what are they for?
2. Should they be computed during training, during evaluation, or both?
**Related sheet**: evaluation tool (EF-08), to be created
**Raised on**: 2026-12-13
**Answer** (2026-12-17): alternating feet, the biped upright (pelvis at a given height), walking without falling at least 9 times out of 10; then two gaits, walking and running. They became the criteria of lesson 02 (`cadrage.md` → Success) and can be revised if necessary. No separate personal metric for now.

## Q4 — A more precise walking criterion
**Context**: the critical reviewer showed that the current criterion can be gamed (stepping in place or a very crouched walk would pass; "alternating feet" has no threshold). Antoine wants to refine it calmly, later, together.
**Questions**:
1. Fixed fall thresholds (pelvis height, tilt) and a minimum mean pelvis height?
2. Minimum number of alternating steps per episode, and no phases where both feet are in the air?
**Related sheet**: lesson 02 (milestone 2)
**Raised on**: 2026-12-13
**Partial answer** (2026-12-17): the robot walks upright and follows a target speed of 0.5 to 1.0 m/s; what is measured is listed in `cadrage.md` → Success; the numbers are set in milestone 2 after the baseline measurement, with the GIF in front of us, before the reward is changed (D-033).
**Answer** (closed on 2027-01-01, at the delivery check of `v1.0`): the goal of the behaviour `walk` of `lessons/02-biped-walking/evaluate.py` (`--behaviour walk`, D-045), set in milestone 2 and published with lesson 02. 1. Fixed thresholds: mean tilt 10° at most and largest tilt 30° at most (upright), mean height of the pelvis at least 0.85 of its standing height (not crouched), no fall. 2. Steps: at least 0.5 per second of each foot, each foot making at least 0.7 of the steps of the other, steps of 0.25 m at least and 3 per second at most, the steps of both feet alike (0.9), both feet in the air 5 % of the time at most, the feet side by side 10 % at most, sliding 0.10 m/s at most; 9 episodes out of 10 and at least 90 out of 100.

## Q5 — When to handle x86 compatibility?
**Context**: D-018 postpones x86 compatibility (EQ-11) until after the three lessons work on the Jetson. The scoping planned to check it before v1.0.
**Questions**:
1. Does v1.0 wait for x86 compatibility, or is it released "Jetson only" with a milestone 4 "x86 compatibility" afterwards?
**Related sheet**: `documentation/features/verification-gpu-jax.md` (the script will also be used on the PC)
**Raised on**: 2026-12-13
**Answer** (2026-12-17): `v1.0` is released for the Jetson only, with the repository made public; x86 compatibility is milestone 4, `v1.1` (D-034).

## Q6 — Success criterion for the motorized pendulum
**Context**: RM-05 asks for a criterion set before the lesson. Measured on 2026-12-17: a controller written by hand gets the hanging pendulum upright for good in 3.8 s on average, 5.14 s at most (100 starts; a first measure on three starts gave 3.4 s).
**Questions**:
1. Is this right: upright (less than 0.2 rad, 11°) after 5 s at the latest, then until the end of a 10 s episode?
2. Is this strict enough: 10 episodes out of 10, at least 95 out of 100 others, for each of 3 training seeds?
**Related sheet**: `documentation/features/ppo-pendule.md`
**Raised on**: 2026-12-17
**Answer** (2026-12-17): yes to both, with 6 s instead of 5 s after the measure on 100 starts. See `features/ppo-pendule.md`.
