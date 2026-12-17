# Feature: PPO written by hand, tried on the motorized pendulum

**Status**: ✅ Done (2026-12-17)
**Priority**: high
**Milestone**: 2 — The biped walks (task 1, D-033)
**Requirements covered**: EQ-01, EQ-03, EQ-04, EQ-05, EQ-06, EQ-07, EQ-08, EQ-09, EQ-10, RM-03, RM-05; prepares EF-04 (lesson 01, milestone 3) and EF-07
**Depends on**: none

## Description

PPO (the learning algorithm) written by hand in PyTorch, with the physics in MuJoCo Warp, all on the GPU. It is tried first on a motorized pendulum that must swing up and stay upright. Its code becomes the code of lesson 01.

## Goal

- Check the hand-written PPO on a small problem, where a mistake is easy to find, before the biped relies on it (D-033, risk in `cadrage.md`).
- Have the code of lesson 01 ready. The text of the lesson is written in milestone 3.

## What exists already

- `documentation/features/choix-pile/b/biped_warp.py`: MuJoCo Warp environment for PyTorch (one CUDA stream, CUDA graph, reset by mask), with RSL-RL for the learning. Its structure is reused. It returns only the observation after a reset.
- `scripts/train_biped.py`: PPO by hand, in JAX. Same algorithm, settings to start from. Its initialization is not reused (`context.md`, pitfalls).
- `lessons/00-mujoco-warp-pytorch-basics/pendulum.py`: `start_gpu`, `load_model`, CUDA graph; copied, not imported (D-009).
- No PPO in PyTorch exists in the repository.

## The physics, measured on 2026-12-17

Native MuJoCo 3.17.0, `models/pendule_motorise.xml` without its `range`, action held for 20 ms, controller written by hand (gives energy to the pendulum, then holds it). Command: `python documentation/features/ppo-pendule/swing_up_by_hand.py`.

- torque needed to hold the pendulum horizontal: 8.33 N·m; motor: 2 N·m. It must build up momentum;
- near the top, the motor can hold it up to 13.9° (0.24 rad) from the vertical, no further;
- from hanging at rest, within ±0.2 rad (100 starts): upright for good after 3.8 s on average, 5.14 s at most, 100 out of 100. About 1 start in 100 takes more than 5 s;
- from any angle, speed up to 1 rad/s (100 starts): 1.9 s on average, 3.7 s at most, 100 out of 100.

The task can therefore be done, and these times are the reference for the success criterion. (A first measure from three starts only, 0 and ±0.05 rad, gave 3.4 s at most: too few starts.)

## Impacted files

New folder `lessons/01-reinforcement-learning-pendulum/`:

| File | Role |
|---|---|
| `pendulum.py` | The file to run, with two functions chosen on the command line: `train` (creates the environment, calls the training loop, saves) and `render` |
| `pendulum_env.py` | The task: model, observation, reward, start of an episode; the batch of pendulums on the GPU |
| `ppo.py` | The learning: network, collection, GAE, loss, update, training loop, saving and loading the weights. Knows only the contract of the environment, nothing about the pendulum |
| `evaluate.py` | The measure: success of an episode, RM-03 protocol |
| `make_gif.py` | GIF without a display |
| `motorized_pendulum.xml` | The model: names in English, no end stop, camera and light |
| `policy.npz`, `results/` | Reference weights (training seed 1, chosen in advance), their log and GIF; in git |
| `checkpoints/` | What the reader trains: weights and log; outside git (already in `.gitignore`) |
| `tests/`, `pytest.ini`, `requirements-jetson.txt`, `requirements-jetson-lock.txt`, `README.md` | As in every lesson |

Also: `README.md` (state of lesson 01), `INSTALL.md` only if a package is missing (none expected), `documentation/context.md`, `documentation/architecture.md`. `models/pendule_motorise.xml` is not changed.

## Expected behaviour

1. `python pendulum.py train`: trains the weights again from zero and saves them. Options: seed, total steps, number of environments, start (`upright` for the easy case, `anywhere` for the swing-up), learning settings, output file. Readable progress lines, CSV log, weights as `.npz` (actor, critic, `log_std`, D-005).
2. `python pendulum.py render`: opens the MuJoCo window and shows the pendulum driven by the weights trained and saved before, in real time, one 10 s episode after another until the window is closed. Options: weights file, start (`hanging` by default). No training, native MuJoCo (D-023).
3. Without `train` or `render`: the help is printed, nothing is run.
4. `python evaluate.py`: RM-03 protocol (10 episodes, seeds 0 to 9, mean action), then 100 other episodes (seeds 100 to 199), and whether the criterion is met. Options: weights file, start (`hanging` by default, `upright` for the easy case).
5. `python make_gif.py`: GIF of one episode, without a display.

**Which weights.** `train` always works without any option: it writes `checkpoints/policy.npz` and its log `checkpoints/policy.csv`. If these files exist, they are first renamed `policy.previous.npz` and `.csv`, and the script says so: a second training never destroys the first one by accident (EQ-07). `render`, `evaluate.py` and `make_gif.py` take `checkpoints/policy.npz` if it exists, otherwise the reference `policy.npz`, and print which one they use. No script writes the reference files: they are copied by hand, once, at the end of step 5.

### Edge cases

- **End by time limit**: the pendulum never falls, so *every* episode ends by the time limit. Treating this end as a failure, as the biped does today, would teach a wrong value to every state. The PPO therefore handles the two kinds of end (failure, time limit) from this task on. The port of the biped (task 2) still declares its time limit as a failure, so that nothing else changes, and task 2b separates them.
- Angle beyond one turn: without the end stop the angle grows without limit; the observation uses its sine and cosine, "upright" is measured modulo one turn.
- `render` without any weights file: message that says to run `train` first. Incompatible file: clear message.
- `render` without a display (SSH): `DISPLAY` and `WAYLAND_DISPLAY` are checked before the window is opened; clear message that points to `make_gif.py`.
- Invalid options (zero environments, fewer transitions than batches): clear message before the training starts.
- `nan` in the simulation or the loss: the training stops with a message and saves nothing.
- No GPU: same clear message as lesson 00, for `train` and `evaluate.py` only; `render` and `make_gif.py` run on the CPU, and do not import Warp.

### Out of scope

- The text of lesson 01, its learning curve image and its glossary terms: milestone 3.
- The biped, its reward and its evaluation: tasks 2 to 5.
- RSL-RL on the pendulum, unless the swing-up fails (see "If the swing-up fails").

## Design (Conception)

Why a design: the link between environment and PPO will be reused by the biped (task 2) and shown in lesson 01.

**How the end of an episode reaches the PPO** (the part that is hard to change later):

| Option | For | Against |
|---|---|---|
| A. `step` returns the observation to act on next, and also the one **before** the reset (`final_obs`), with two separate flags, `failed` and `timed_out` | Exact; one GAE formula for every case, easy to explain | One more pass in the critic per step |
| B. As RSL-RL: at a time limit, `gamma × V(observation before the step)` is added to the reward | Nothing to add to `step` but a flag | Approximate (value of the previous state); hides the reason in the reward, hard to explain |
| C. As `biped_warp.py`: a single `done` flag | Simplest | Wrong for the pendulum, whose episodes all end by the time limit |

**Chosen: A.** Contract:

- `env.num_envs`, `env.obs_dim`, `env.action_dim`; `env.reset() -> obs`.
- `final_obs` is always finite: a simulation that diverged counts as `failed` and its values are replaced by 0. One diverged world must not spoil the others (useful for the biped).
- `env.step(action) -> (obs, reward, failed, timed_out, final_obs)`, all tensors on the GPU with `num_envs` rows. `action` is the raw output of the policy; the environment applies `tanh` and the torque limit (as for the biped). `failed` and `timed_out` are never both true: failure wins. The environment resets finished episodes by itself: `obs` is then the start of the new episode, `final_obs` the end of the old one. For the others, both are equal. The tensors returned are copies, not views of the memory of the simulation, which changes at the next step.
- GAE, with `V' = V(final_obs)`:
  `delta = reward + gamma × V' - V`, with `V'` replaced by 0 where `failed` is true (by `torch.where`: `0 × nan` would still be `nan`);
  `advantage = delta + gamma × lambda × (1 - failed or timed_out) × next advantage`.
- The pendulum does not fall: its `failed` is true only if its simulation diverged, and `pendulum.py train` then stops with a message (criterion 12). The port of the biped will return its time limit in `failed`, to change nothing, until task 2b.

**Other choices**

- All episodes start together and last as long: without care, all would end on the same step. The step counters start at random values in the first episodes, by an option of the environment that only `train` uses: an evaluated episode always lasts 500 actions, and its last angle is read in `final_obs`.
- Three starts: `hanging` (±0.2 rad, at rest), `upright` (±0.1 rad of the top, at rest), `anywhere` (any angle, speed up to 1 rad/s). For the evaluation, one function turns the seed of *one* episode into its start; MuJoCo Warp, native MuJoCo and the GIF all use it, so episode 3 is the same everywhere.
- Action every 20 ms (10 physics steps), episodes of 500 actions (10 s).
- Observation: sine and cosine of the angle, angular speed divided by a constant. One function, used by training, evaluation, window and GIF.
- Reward: height of the ball (0 hanging, 1 upright) minus small costs on speed and torque; the costs are set by trial in step 5 and the trials are written in Notes.
- Network: two separate networks, actor and critic, two hidden layers of 64, `tanh`, PyTorch's default initialization (`context.md`). `torch.optim.Adam`.
- Weights in `.npz` as elsewhere in the repository: each matrix is (inputs, outputs), the transpose of PyTorch's. With 64 × 64 layers a forgotten transposition would not change the shapes, so a test recomputes the actions in NumPy (`x @ w + b`).
- Starting settings: those of `scripts/train_biped.py` (1 024 environments, 64 steps per collection, 5 epochs, learning rate 3e-4, clip 0.2, lambda 0.95, value coefficient 0.5, starting `log_std` -0.5), except:
  - rewards multiplied by 0.1 for the learning (found in step 4, see Notes);
  - gamma 0.995 instead of 0.99: 0.99 looks about 2 s ahead at 50 Hz, and the swing-up takes 4 to 5 s;
  - 8 batches per epoch instead of a fixed batch size of 8 192 (same size with 1 024 environments): lowering the number of environments alone then always works (EF-07);
  - entropy bonus 0 instead of 0.005: the probability is computed before `tanh`, so the bonus can make the noise grow with no effect on the motor. The noise and the share of saturated actions are written in the log.
- Limit on the change of the policy (added in step 3, see Notes): a batch is skipped when the estimated KL divergence from the policy that collected is above 0.02.
- Total steps: 12 M for the easy case (66 s); 20 M for the swing-up (101 s).
- `nan` is looked for once per update, not at every step: each check makes the CPU wait for the GPU.
- `render` and the GIF run in native MuJoCo, the training and the evaluation in MuJoCo Warp (D-023).

**If the swing-up fails**: six settings of the reward and of the learning at most, all compared with the same measure (EQ-05) and written in Notes. Two seeds out of three is a failure: the setting is not kept. After six, stop: RSL-RL on the same environment tells whether the PPO or the task is the cause, then Antoine decides.

**Data**: `.npz` with the key names of D-005; nothing to migrate. **Security**: `.npz` files are read with `allow_pickle=False`, so a file cannot run code. **Undoing**: new folder only; removing it and the row of the README is enough. **Smallest first step for the uncertain part**: step 4, easy case.

Review (`kit:critique`, 2026-12-17), answers by Claude, approved by Antoine with the plan on 2026-12-17:

| Objection | Answer |
|---|---|
| 1. `train` would always be refused once the reference weights are published | Fixed: own files in `checkpoints/`, reference never written by a script |
| 2. The environment could not be evaluated as described (random counters, no `hanging` start, seeds of a batch) | Fixed: three starts, one seed per episode, option for the counters, `final_obs` |
| 3. The short `README.md` would break the tests; criterion 4 reads outside the lesson | Fixed: the four mandatory sections, link in the root README; the comparison of the models goes in the root `tests/` |
| 4. Settings missing, fixed batch size breaks small GPUs | Fixed: settings listed, number of batches |
| 5. `0 × nan` is `nan` | Fixed: `torch.where`, `final_obs` finite |
| 6. Wrong orientation of the matrices could stay unseen | Fixed: orientation written, test in NumPy |
| 7. Nothing planned if the swing-up fails | Fixed: six settings, then RSL-RL, then Antoine |
| 8. The collection loop has no place | Fixed: in `ppo.py` |
| 9. `tanh` and entropy | Fixed: no bonus to start with, noise and saturation in the log |
| 10. `render` without display or GPU | Fixed: display checked first, no GPU needed |
| Reference times without a script | Fixed: `ppo-pendule/swing_up_by_hand.py`; measured on 100 starts, which changed the numbers (question 7) |

## Open questions (Questions ouvertes)

Answered by Antoine on 2026-12-17: recommendations accepted, with one request (6).

- [x] 1. The code lives in `lessons/01-reinforcement-learning-pendulum/`, with a short `README.md` that says the lesson is being written; state "In progress" in the root README.
- [x] 2. By hand: the whole PPO (GAE, loss, training loop). From PyTorch: the layers of the network, autograd and `torch.optim.Adam` (D-022 specified).
- [x] 3. Easy case: the same pendulum, started close to upright, that only has to stay up.
- [x] 4. Success: 10 s episodes, started hanging (within ±0.2 rad, at rest); the pendulum is less than 0.2 rad (11°) from the vertical after 6 s at the latest (answer 7), and stays there until the end. 10 episodes out of 10, at least 95 out of 100 others, for each of 3 training seeds (Q6).
- [x] 5. A GIF in this task; the image of the learning curve waits for milestone 3.
- [x] 6. Antoine's request: the file of the pendulum has two functions, `train` (trains the weights again, with its settings) and `render` (shows the pendulum with the weights trained and saved before), chosen when the file is started.
- [x] 7. Time to get upright: 6 s instead of 5 s, then upright for the last 4 s: the controller written by hand needs up to 5.14 s. Approved by Antoine with the plan, 2026-12-17.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | Easy case (started within ±0.1 rad of upright, at rest): the trained pendulum stays less than 0.2 rad from the vertical for 10 s, 10 episodes out of 10 | Training then evaluation, output copied in Notes (10/10 and 100/100, see Notes) | ✅ proven on 2026-12-17 |
| 2 | Swing-up: the success criterion (answer 4) is met with 3 training seeds (EQ-04: commands, durations, results written) | Three trainings, three evaluations, outputs copied in Notes (3 seeds out of 3, see Notes) | ✅ proven on 2026-12-17 |
| 3 | The criterion cannot be met by accident: a motor at rest and an untrained policy both get 0 out of 10 at the swing-up | Evaluation of both, output in Notes; test of the success measure on made-up trajectories (late, falls at the end, full turns) (see Notes; `tests/test_evaluate.py`, with `test_no_success_without_learning`) | ✅ proven on 2026-12-17 |
| 4 | The model has the same physics as `models/pendule_motorise.xml` (masses, inertia, friction, motor), without end stop and with names in English | Quick test in the root `tests/` (a lesson does not read outside its folder, D-009) (`tests/test_lesson_models.py`) | ✅ proven on 2026-12-17 |
| 5 | Observation, reward and reset give the expected values, beyond one turn too; a reset only touches the finished environments; an evaluated episode lasts exactly 500 actions (EQ-01) | Quick tests on the functions, heavy test on the GPU (`tests/test_pendulum_env.py` of the lesson) | ✅ proven on 2026-12-17 |
| 6 | GAE gives the values computed by hand: no end, end by failure, end by time limit, both in one batch, `nan` after a failure (EQ-01) | Quick test (`test_advantages_…`, 5 tests of `tests/test_ppo.py`) | ✅ proven on 2026-12-17 |
| 7 | PPO loss: values computed by hand, with and without clipping; the gradient raises the probability of an action that did better than expected (EQ-01) | Quick test (`test_actor_loss_values`, `test_a_stopped_action_no_longer_changes_the_policy`, `test_learning_makes_good_actions_more_likely`, `test_critic_loss_value`) | ✅ proven on 2026-12-17 |
| 8 | At a time limit, the PPO receives the observation from before the reset, not the one of the new episode | Heavy test that crosses the end of an episode (environment: `test_only_the_finished_episodes_start_again`; PPO: `test_update_values_the_end_of_the_episode_not_the_next_one`) | ✅ proven on 2026-12-17 |
| 9 | The environment shares its memory with PyTorch without copy, and its CUDA graph gives the same states as the same steps without graph | Heavy test (`test_pytorch_shares_the_memory_of_the_simulation`, `test_the_graph_gives_the_same_states_as_the_plain_steps`) | ✅ proven on 2026-12-17 |
| 10 | A short training improves the mean reward clearly, without `nan` | Heavy test, with a threshold measured first (`test_a_short_training_makes_progress`) | ✅ proven on 2026-12-17 |
| 11 | The saved policy, loaded again, gives the same actions, also when they are recomputed in NumPy; a second training keeps the weights and the log of the first; a missing or incompatible file and invalid options give a clear message (EQ-06, EQ-07) | Quick tests (`tests/test_ppo.py`, section "Saving and loading"; `tests/test_pendulum.py`) | ✅ proven on 2026-12-17 |
| 12 | A `nan` stops the training with a message, without saving a policy (EQ-06) | Quick test (`test_a_nan_stops_the_training`, `test_a_broken_training_saves_nothing`) | ✅ proven on 2026-12-17 |
| 13 | Same command, same seed, run twice: results of the same order, successful episodes the same within 1 (EQ-08, EQ-10) | Second run of one seed, output in Notes (seed 1 trained twice: 10/10 and 100/100 both times, see Notes) | ✅ proven on 2026-12-17 |
| 14 | The log of a training (settings, progress, result) is readable and kept as CSV (EQ-09) | Reading the file; quick test of its columns (`test_training_saves_weights_that_can_be_loaded_and_a_log`; file read) | ✅ proven on 2026-12-17 |
| 15 | The number of environments can be reduced by an option (EF-07) | Short training with 256 environments, output in Notes (10/10 and 100/100 with 256, see Notes) | ✅ proven on 2026-12-17 |
| 16 | ruff and all the tests, quick and heavy, pass; the lesson has its dependency files with the audited versions (EQ-03) | `uvx ruff@0.17.7 check`, `python -m pytest`, `python -m pytest -m heavy` (ruff: no mistake; root 82 quick and 1 heavy, lesson 01 84 quick and 16 heavy, all passed; same versions as lesson 00, audited for `v0.1`) | ✅ proven on 2026-12-17 |
| 17 | `python pendulum.py train` trains and saves; `python pendulum.py render` shows the pendulum with these weights, without training, and prints which file it uses; without a choice, the help is printed | Quick test of the choice and of the help; **Antoine** runs both on the Jetson and watches the window (`test_without_a_command_the_help_is_shown`, `test_render_shows_the_episodes_at_real_speed`; Antoine: "le mouvement me convient") | ✅ proven on 2026-12-17 |
| 18 | `render` without weights or without a display gives a clear message (EQ-06) | Quick tests (`test_render_without_weights_gives_a_clear_message`, `test_render_without_a_screen_gives_a_clear_message`) | ✅ proven on 2026-12-17 |
| 19 | The pendulum drawn in native MuJoCo succeeds as in MuJoCo Warp (D-023) | The 10 episodes of the protocol replayed in native MuJoCo, output in Notes (same as MuJoCo Warp, see Notes; `test_the_weights_of_the_lesson_succeed_in_native_mujoco`) | ✅ proven on 2026-12-17 |
| 20 | The GIF shows the swing-up, without a display, 2 MB at most | `python make_gif.py`; Antoine looks at it (464 KB, `test_the_gif_lasts_8_seconds_and_stays_small`; Antoine: same answer) | ✅ proven on 2026-12-17 |

Not applicable here: EQ-11 (milestone 4), EQ-12 and EQ-13 (text of the lesson, milestone 3; the GIF gets its alt text when it is shown on a page).

## Implementation plan (Plan d'implémentation)

Each step ends with its tests passing. Each file is commented for a beginner, as in lesson 00.

- [x] Step 1 — Folder of the lesson: model, `pytest.ini`, dependency files, `README.md` with the four mandatory sections ("being written"), state and link in the root README (criterion 4)
- [x] Step 2 — `pendulum_env.py`: observation, reward, reset, two kinds of end, GPU batch with CUDA graph (criteria 5, 8, 9)
- [x] Step 3 — `ppo.py`: network, collection, GAE, loss, update, training loop, saving and loading; tests against values computed by hand (criteria 6, 7, 11, 12)
- [x] Step 4 — `pendulum.py train` and `evaluate.py`; easy case trained and measured; motor at rest and untrained policy measured; speed measured, then the total number of steps is set (criteria 1, 3, 12, 14, 15)
- [x] Step 5 — Swing-up: at most six settings tried and written down, then frozen; three seeds, then one run again; seed 1 copied as the reference (criteria 2, 10, 13)
- [x] Step 6 — `pendulum.py render`, `make_gif.py`, comparison with native MuJoCo; Antoine runs `train` and `render` and watches (criteria 17 to 20)
- [x] Step 7 — Documentation (`architecture.md`, with the name of the folder, `context.md`), ruff, all the tests quick and heavy (criterion 16)

## Notes / Decisions

- Step 1 (2026-12-17): the lock file is the one of lesson 00. The environment used for the development has the same direct packages, but two other versions (markupsafe 3.0.4, pyparsing 3.3.3) and the packages of RSL-RL. Before lesson 01 is published (milestone 3), it has to be tried in a new environment, and the lock file made again there.
- Step 2 (2026-12-17): `pendulum_env.py`, 12 quick and 10 heavy tests. Twelve mistakes put in the code on purpose, one at a time, are all caught by the tests. Speed on the Jetson, without learning: 341 000 actions per second with 1 024 pendulums (3.0 ms per step), 831 000 with 4 096.
- `mujoco_warp.reset_data` is not called: it took 6.4 ms per step, against 2.9 ms for the physics. With the training ends spread over time, some pendulum finishes at almost every step, so it was paid at every step (13.7 ms per step in all). It is useless for a pendulum, whose state is only its angle and speed. The biped touches the ground and will need it: its cost is to be measured in task 2.
- Step 3 (2026-12-17): `ppo.py`, 35 quick tests, no GPU needed. Eighteen mistakes put in the code on purpose, one at a time, are all caught. Criteria 11 and 12 are covered for `ppo.py` (weights read back, also in NumPy; unusable files refused; `nan` stops the training); what is left of them belongs to `pendulum.py` (keeping the weights of the previous training, saving nothing after a `nan`).
- **The textbook PPO collapsed.** On the simplest exercise possible (action = observation, 1 or -1), it found the solution, then lost it (mean reward from about 0 down to -4.9) each time the noise of the actions had become small (0.01 to 0.09): a small change of the weights is then huge compared with the noise. Compared on 6 seeds, 150 updates, learning rate 1e-3, worst error of the final answers: nothing added 0.83; entropy bonus 0.005 or 0.02: 1.27 and 1.48, no better; noise never below 0.1: 0.01, but the reward still falls to -0.54 on the way; batches skipped when the KL divergence is above 0.02: 0.02, and the reward never falls below -0.03. The last one is kept. At 3e-4, nothing collapsed in 150 updates, but the noise was still decreasing. To be told in "What went wrong" of lesson 01, and to watch on the biped.
- First contact with the pendulums (easy start, 20 updates, 1.3 M actions, 8 s): about 190 000 actions per second with the learning. Too short to learn anything. The error of the critic is still large (49, from 94): with gamma 0.995 it has to predict scores of up to 200 points, far from the small numbers it starts from. First thing to look at in step 4.
- Step 4 (2026-12-17): `pendulum.py train` and `evaluate.py`, 21 more quick tests and 3 heavy ones. Sixteen mistakes put in the code on purpose: two were not caught at first, both in the measure of success (pendulum leaning on the negative side, limit of 6 s); tests added, all caught.
- **Rewards too large for the critic.** First easy training, rewards as they are: success after 20 M actions, but the mean reward stayed around 0.65 until about 14 M. With gamma 0.995 the critic must predict up to 200 points. Compared on the easy case, 12 M actions, seeds 1 to 3: rewards unchanged, 0/100 for the three seeds; multiplied by 0.1 or by 0.01, 100/100 for the six trainings (mean reward above 0.95 after 5.2 to 6.4 M). 0.1 is kept. To be told in "What went wrong" of lesson 01.
- **Easy case, final code** (Jetson AGX Thor, versions of `requirements-jetson.txt`, seed 1): `python pendulum.py train --start upright --steps 12000000`, then `python evaluate.py --start upright`. 10/10 and 100/100, mean reward per action 1.000, episodes of 500 actions, 66 s, 180 000 actions per second with the learning. With `--num-envs 256`: 10/10 and 100/100, 171 s, 70 000 per second.
- **Without learning** (`python evaluate.py --baseline rest` and `--baseline untrained`): swing-up 0/10 and 0/100 for both, mean reward 0.001 to 0.002; easy case with the motor at rest, 0/10 and 0/100, mean reward 0.53.
- Step 5 (2026-12-17): **the pendulum swings up with the first setting tried** (1 of the 6 allowed), the one kept from step 4. No other was tried; the reward and the settings are frozen. Commands: `python pendulum.py train --seed N`, `python evaluate.py --weights …`; 20 M actions, 1 024 pendulums, start `anywhere`, versions of `requirements-jetson.txt`.

  | Training seed | 10 episodes | 100 others | Upright after (100 episodes) | Mean reward per action |
  |---|---|---|---|---|
  | 1 | 10/10 | 100/100 | 3.74 s on average, 5.00 s at most | 0.728 |
  | 2 | 10/10 | 100/100 | 3.83 s on average, 5.14 s at most | 0.723 |
  | 3 | 10/10 | 100/100 | 3.76 s on average, 5.60 s at most | 0.727 |

  The controller written by hand needs 3.8 s on average and 5.14 s at most, on 100 other starts of the same range: the networks found by themselves a movement about as fast.
- Duration: 101 s for seed 1 alone (198 000 actions per second with the learning); 233 s each when the three trainings share the GPU.
- Same command, same seed, run again: exactly the same weights, even though the first run shared the GPU with two others. This is better than the approximate reproducibility promised (RM-04), and is not guaranteed on another GPU or with other versions.
- Reference: the second run of seed 1, copied in `policy.npz`, `results/training.csv` and `results/evaluation.txt`. A heavy test checks that these weights reach the goal.
- Step 6 (2026-12-17): `pendulum.py render`, `make_gif.py`, and `evaluate.py --native` (added: the same protocol in native MuJoCo, on the CPU; also useful to a reader without an NVIDIA GPU).
- `python evaluate.py --native --weights policy.npz`: 10/10 and 100/100, each of the 10 times equal to MuJoCo Warp's to the hundredth of a second (3.74 s on average, 5.00 s at most over the 100 others). The window and the GIF therefore show what was measured.
- GIF: `python make_gif.py --weights policy.npz --out results/swing_up.gif`, 8 s, 464 KB.
- The window froze when stopped with Ctrl+C: it draws in its own thread, `close()` does not wait for it, and the program ended while it was still drawing. `render` now waits for this thread. Tried on a real screen: closed 3 times out of 3 in 0.6 s.
- Left for criteria 17 and 20: Antoine runs `train` then `render`, and looks at the window and at the GIF.
- Asked by Antoine on 2026-12-17, after step 6: `python pendulum.py -h` explains every option of both commands on one page, with examples; `render --angle DEGREES` begins at an exact angle, at rest. Tried in native MuJoCo with the weights of the lesson, every 30 degrees from -180 to 180: upright every time, after 4.14 s at most (from 0, hanging).
- Step 7 (2026-12-17): documentation updated (D-038, D-039, pitfalls in `context.md`, commands in `dev.md`, goal reached in `cadrage.md`), first results and GIF in the `README.md` of the lesson. The quick tests before each commit now take about 37 s, against 15 s before this task: the 84 tests of lesson 01 take 21 s.
- Validation (2026-12-17): every proof that a command can give was replayed in a new clone, except seeds 2 and 3 and the trial with 256 pendulums; seed 1 trained again gives exactly the reference weights. Independent review (`kit:critique`): no security flaw, no error in the computations. Corrected after it, without any change to the learning (no new training needed):
  - three settings of the PPO (`gae_lambda`, `value_weight`, sign of the entropy bonus) could be broken without any quick test failing: two tests added;
  - `--out` naming an existing folder, a seed too large and a single action per collection are refused before the training, with a clear message;
  - `clip` and `max_change` were described as strict limits: texts corrected here, in the code and in D-039. In the reference training, batches are skipped in 61 updates out of 305;
  - the times of the controller written by hand were counted 20 ms shorter than those of the networks: same rule now (5.14 s at most instead of 5.12 s);
  - the page of the lesson says that the training starts from any position;
  - durations of the tests corrected in `dev.md` and `tests/README.md`.
  Found while rereading: a simulation that gave `nan` would have counted as a success in `evaluate.py --native`. It never happened; it is now a failure, with a test.
