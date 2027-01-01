# Feature: Choice of the simulation and learning stack

**Status**: ✅ Done (2026-12-15; plan approved by Antoine with RSL-RL's PPO for option B; option B chosen)
**Priority**: high (lesson 00 waits for it: its approval, step 7, is paused)
**Milestone**: 1 — Foundations + lesson 00 (the choice decides what lesson 00 teaches), with effects on milestones 2 and 3
**Requirements covered**: EF-03, EF-04, EF-05, EF-07 (what the lessons teach and run), EQ-03 (pinned versions), EQ-04 and EQ-05 (measured comparison), EQ-11 (x86 later); decisions D-002, D-004, D-005, D-008, D-010, D-012, D-014, D-015
**Depends on**: none. Blocks: lesson 00 (step 7), and every lesson 01 / 02 task

## Description

Choose, with measurements on the Jetson, the software stack that the rest of the tutorial uses to simulate robots on the GPU and to train them: stay all in JAX (MJX), or move to MuJoCo Warp with PyTorch and RSL-RL (possibly through mjlab). Stable-Baselines3 is studied as a third option, to show why it is or is not suited.

## Goal

Antoine's question (2026-12-15): moving to MuJoCo Warp would let the tutorial leave JAX for PyTorch, which is more widely used and better maintained, with a simulator at least as fast. Facts gathered so far:

- Brax 0.14.2, the latest release, fails with JAX 0.12.0.1 (`jax.device_put_replicated` removed); it needed a stand-in function (lesson 00, review round 3).
- MuJoCo's documentation presents MuJoCo Warp as optimized for NVIDIA GPUs and interoperable with PyTorch; MJX itself can now run on it (`impl="warp"`, used by default by Playground's pendulum).
- Isaac Lab's documentation: Stable-Baselines3 has no vectorized GPU training; RSL-RL, skrl and RL-Games do; RSL-RL is the fastest of the four on its Humanoid benchmark. mjlab (Isaac Lab's design + MuJoCo Warp + RSL-RL) is used for humanoid locomotion, including by Unitree.
- On the Jetson: Stable-Baselines3 on `Pendulum-v1` learned on the CPU (−1 114.7 → −234.5 in 99 s) and did not with its defaults on the GPU.
- Installed (venv paths of the author's Jetson, as examples): `~/venvs/mujoco` (mujoco-warp 3.17.0, warp-lang 1.18.0, torch 2.14.1), `~/venvs/jax_thor_test` (MJX 3.17.0, Brax 0.14.2, Playground 0.2.0, torch 2.15.0, rsl-rl-lib 5.5.2, stable-baselines3 2.9.2). mjlab is not installed.

## Impacted files

Now: this sheet only, plus prototype scripts and logs, kept in `choix-pile/` (see its README).
After the decision, if the stack changes: `documentation/architecture.md` (D-002, D-004, D-005, D-008, D-010, D-014, D-015, D-012 revised), `documentation/cadrage.md` (EF-03 names JAX and MJX), `AGENTS.md` (Technologies, source of truth), `lessons/00-mujoco-jax-basics/` (name, scripts 03–05, *Concepts*), `GLOSSARY.md`, `INSTALL.md`, `check_setup.py`, `scripts/train_biped.py`. Those changes are separate tasks, not this one.

## Expected behaviour

The sheet ends with a decision, written in `architecture.md`, backed by numbers measured on the Jetson for each option on the same task: simulation speed, training time to a given reward, final reward, GPU memory, effort to install and pitfalls met.

### Edge cases

- An option does not install or does not run on the Jetson (aarch64, sm_110): it is recorded as a result, with the error, not worked around silently.
- A comparison that is not fair (different model, solver settings, network size or PPO settings): the differences are listed next to the numbers.
- Too few training runs to separate the options (learning varies with the seed): several seeds, or the conclusion says the gap is within noise.

## Design (Conception)

### Options

| | A — all JAX | B — MuJoCo Warp + PyTorch | C — MuJoCo Warp + Stable-Baselines3 |
|---|---|---|---|
| Simulation | MJX (`impl="jax"` or `"warp"`) | MuJoCo Warp, arrays shared with PyTorch without copy | MuJoCo Warp, or MuJoCo on the CPU through Gymnasium |
| Network, optimizer | JAX by hand (D-010), or Flax + Optax | PyTorch (`torch.nn`, `torch.optim`) | PyTorch, inside SB3 |
| PPO | by hand in JAX (D-004), then Brax | by hand in PyTorch, then RSL-RL (directly or through mjlab) | SB3 |
| Strengths | one compiled loop; code already written (`scripts/train_biped.py`); lesson 00 done | most used ML library; RSL-RL is the robotics reference on GPU; MuJoCo Warp actively developed | best known, best documented |
| Weaknesses | fast-moving JAX ecosystem, Brax lagging; fewer tutorials | rewrite lesson 00 (part), the biped and the PPO; Warp/PyTorch stream synchronization pitfall; no gradients through physics | no vectorized GPU training: data go through NumPy on the CPU at every step |

### Smallest first step that tests the uncertain assumptions

1. B installs and runs on the Jetson: MuJoCo Warp ↔ PyTorch zero-copy, RSL-RL PPO on a small task.
2. B is at least as fast as A on a task that matters (the biped), for the same physics settings.

### Review (`kit:critique`)

Run on 2026-12-15 after step 6. Objections and answers:

1. ❌ The reset difference given for A was false (A draws a new initial state at every reset, like B), so the explanation of B's better learning does not hold. → **Fixed** in the sheet. B also learns with far fewer steps (thresholds below), which points to the algorithm side, not to the physics; test launched: option A with PyTorch's default initialization (3 seeds, 20 M steps).
2. ❌ The speed comparison measures the physics engine, not JAX against PyTorch: A spends about 84 % of its time in MJX's JAX physics; outside physics, A's compiled JAX loop costs about 4.2 µs per action and environment against about 13.5 µs for PyTorch + RSL-RL (reviewer's computation from the sheet's numbers). A with MJX `warp` could be faster than B (reviewer's estimate about 135 000 steps/s, not measured). → **Accepted**. "Pure stack comparison" removed. A with MJX `warp` tried again (template outside the transformations, contact budget for all environments): same `UnexpectedTracerError`; still unmeasured. Open question for Antoine.
3. ❌ Learning-quality conclusions are within noise (3 seeds against 3; A seed 2 beats B seed 3), the reward caps the useful speed at 1.5 m/s, and A has not converged at 50 M steps. → **Accepted**: speed above 1.5 m/s is not counted as better; return per episode added to the common evaluator; time to thresholds added (below); the quality gap is declared "not separated" with 3 seeds.
4. ⚠️ Criterion 2 not fully proven: B's memory (Warp not counted), training only at 1 024 environments, no time to a set reward. → **Accepted**, step 6 unticked; measures launched: Warp memory pool, A and B at 4 096 environments, thresholds.
5. ⚠️ `warn_overflow = 0` silenced every overflow warning, not only the line search; speed measured with a saturated line search. → **Fixed**: only `LS_ITERATIONS` silenced; a 5 M-step check run of B; benchmarks rerun with `ls_iterations` 10 and 50.
6. ⚠️ What would be chosen (PPO by hand in PyTorch for lessons 01 and 02) is not what was measured (RSL-RL). → **Answered by Antoine (2026-12-15): accepted.** RSL-RL comes in the tutorial after a few reinforcement learning examples written by hand; judging the stack with RSL-RL is what matters for the rest of the course.
7. ⚠️ Hard-to-undo decision without a threshold set beforehand; RSL-RL API instability (major version 5) not weighed against Brax's lag. → **Answered by Antoine (2026-12-15): the criterion is that both stacks reach similar results.** Written as a measure: on the common evaluator (native MuJoCo, 10 episodes, 3 seeds), no falls for either option, and B's mean return over the 3 seeds within ±10 % of A's. If met, B is chosen for its speed and its wider use (Q6). The RSL-RL API risk is handled by pinning its version (D-011).
8. ⚠️ Install command: `--extra-index-url` with `unsafe-best-match` lets PyPI supply any name of the PyTorch index (dependency confusion); no `pip-audit` (EQ-03). → **Accepted** for the published guide: to settle in the installation task (index restricted to `torch`, `pip-audit`); the trial venv stays as is.
9. Minor: the environment test does not cross a reset nor the 800-step limit; the zero-copy test does not use the training setup (own stream + CUDA graph). → **Accepted**, to add when the environment is written for a lesson.
10. Minor: timing asymmetries (A's total includes 31 s of compilation and periodic saves; B's `done.any()` synchronization at every step). → **Accepted**: steady-state speeds are the ones compared; noted.

## Open questions (Questions ouvertes)

Answered by Antoine on 2026-12-15:

- [x] Q1 — Teaching: PPO, the network and Adam written by hand first (D-004 and D-010 kept in spirit, in PyTorch if B wins); RSL-RL afterwards.
- [x] Q2 — mjlab: not now. Option B is MuJoCo Warp + PyTorch + RSL-RL used directly; mjlab comes later.
- [x] Q3 — Comparison task: the biped. The goal is a humanoid robot doing many different tasks later, so the comparison is made on the walking robot, not on a toy task.
- [x] Q4 — Option C is not measured. Lesson 00 mentions it and explains its limits (no vectorized GPU training; the `Pendulum-v1` run).
- [x] Q5 — A new venv for option B; Antoine installs it, after a dry run. The JAX venv `jax_thor_test` is kept aside, unchanged, in case.
- [x] Q6 — Antoine expects B to perform better, and it is the most widespread solution today: if it works and works well, the tutorial moves to it and lesson 00 is renamed.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof | Status |
|---|---|---|---|
| 1 | Each studied option has been run on the Jetson on the comparison task, or its failure is recorded with the error | Logs in Notes: A and B, 3 seeds each at 1 024 envs, one each at 4 096, A with PyTorch init; A with MJX `warp`: failure recorded with its error | ✅ proven on 2026-12-15 |
| 2 | The comparison table gives, per option: simulation steps per second at several batch sizes, time to reach a set reward, final reward (several seeds), GPU memory, versions | Notes: speeds at 1 to 8 192 envs (physics) and 1 024 / 4 096 (training), thresholds, returns over 3 seeds, memory (JAX peak, PyTorch allocator, Warp pool), versions | ✅ proven on 2026-12-15 |
| 3 | The settings that differ between options are listed next to the numbers | Notes, step 5 and conclusion; the false reset difference corrected after the review | ✅ proven on 2026-12-15 |
| 4 | MuJoCo Warp ↔ PyTorch zero-copy is checked (same GPU buffer, synchronized streams) | Notes, step 2 (same buffer, shared stream, gap with native MuJoCo of the same order as MJX); training runs with own stream + CUDA graph | ✅ proven on 2026-12-15 |
| 5 | `kit:critique` has reviewed the design; each objection has an answer | Review section: 10 objections, each answered | ✅ proven on 2026-12-15 |
| 6 | Antoine has chosen; the decision is written in `architecture.md` (D-014 settled, the other decisions revised or kept), and the follow-up tasks are in the backlog | `architecture.md` D-021, D-022, D-023 (D-002, D-008, D-010, D-015 replaced, D-014 settled); follow-up tasks in `tasks.md` | ✅ proven on 2026-12-15 |
| 7 | No package installed by the AI; the reference venv `jax_thor_test` unchanged (versions of JAX, MuJoCo, torch before = after) | `uv pip list` of `jax_thor_test` before and after: identical (156 lines) | ✅ proven on 2026-12-15 |

EQ-02 (secrets), EQ-06/07 (script messages and inputs), EQ-13 (alt text): not applicable to a measurement sheet; they apply to the lesson changes that follow.

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — Option B venv: the AI writes the install commands (MuJoCo, MuJoCo Warp, Warp, PyTorch with CUDA, RSL-RL, exact versions); Antoine runs the dry run, then the install; versions of `jax_thor_test` recorded before (criterion 7)
- [x] Step 2 — Zero-copy check: MuJoCo Warp arrays seen by PyTorch without copy, stream synchronization, a result compared with native MuJoCo (criterion 4)
- [x] Step 3 — Simulation speed on the biped (`models/bipede.xml`, same solver settings as D-003): MJX and MuJoCo Warp, steps per second at 1 to 8 192 environments, GPU memory (criterion 2, speed part)
- [x] Step 4 — Option A baseline: the existing `scripts/train_biped.py` (hand-written JAX PPO), run from a copy that writes its policy elsewhere (the original overwrites `biped_policy.npz`), 3 seeds, same budget of steps; time, reward and episode length over time, GPU memory
- [x] Step 5 — Option B: the same biped environment (observation, reward, fall, reset) in MuJoCo Warp + PyTorch, trained with RSL-RL's PPO set as close as possible to A's settings; 3 seeds, same budget, same measures; quick tests that the environment matches A on a few steps (same observation and reward for the same actions, within a tolerance)
- [x] Step 6 — Comparison table with the differences of settings listed (criteria 1, 2, 3)
- [x] Step 7 — `kit:critique` on this sheet; each objection answered (criterion 5)
- [x] Step 8 — Antoine's decision; `architecture.md` (D-014 settled, others revised or kept), follow-up tasks in the backlog: rename and rework lesson 00, option C paragraph in lesson 00, `/kit:cadrage` for EF-03, port of the biped (criterion 6); `jax_thor_test` checked unchanged (criterion 7)

## Notes / Decisions

### Step 1 — reference versions (2026-12-15)

`jax_thor_test` before the task (156 packages, full list compared before and after): brax 0.14.2, jax 0.12.0.1, jax-cuda13-plugin 0.12.0.1, jaxlib 0.12.0.1, mujoco 3.17.0, mujoco-mjx 3.17.0, numpy 2.5.4, rsl-rl-lib 5.5.2, stable-baselines3 2.9.2, torch 2.15.0 (+cu132, installed with uv from an index, no direct URL recorded), warp-lang 1.18.0.

### Step 1 — option B venv (2026-12-15)

`~/venvs/warp_torch`, installed by Antoine after a dry run (70 packages, nothing removed): `uv pip install --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match torch==2.15.0 mujoco==3.17.0 mujoco-warp==3.17.0 warp-lang==1.18.0 rsl-rl-lib==5.5.2 tensordict==0.15.4 numpy==2.5.4 matplotlib==3.11.2 pillow==13.0.0 pytest==9.2.0 pyopengl==3.1.10`. **Warning**: this command lets PyPI supply any package name that is also on the PyTorch index (`--extra-index-url` with `unsafe-best-match`, no hashes), a dependency-confusion risk, and this venv was not checked with `pip-audit`; good enough for a trial venv, not to copy into the installation guide (backlog task "Install guide and `check_setup.py` for the new stack"). PyOpenGL pinned to the version of `jax_thor_test` (the resolver chose 4.0.0, a new major version, and EGL rendering works with 3.1.10). Checked: torch 2.15.0+cu132 sees the GPU (NVIDIA Thor), Warp 1.18.0 sees `cuda:0` (sm_110), MuJoCo 3.17.0, MuJoCo Warp 3.17.0.

### Step 2 — zero-copy check (2026-12-15)

Script `zero_copy.py` (`choix-pile/b/`): biped with D-003 settings, 4 worlds, `mjw.put_data`, `wp.to_torch` on `qpos` and `ctrl`; PyTorch writes a different constant command per world, `mjw.step` runs inside `wp.ScopedStream(wp.stream_from_torch(...))` (Warp kernels on PyTorch's stream), PyTorch reads the result.

- Same buffer: `tensor.data_ptr() == warp_array.ptr` for `qpos` and `ctrl` (True, True); tensors `(4, 9)` and `(4, 6)`, `cuda:0`, float32.
- Largest `qpos` gap with native MuJoCo (float64, CPU), per world: after 20 steps (0.1 s) 1.10e-3, 8.98e-4, 6.77e-4, 1.96e-3; after 200 steps (1 s) 2.04e-2, 7.61e-3, 2.28e-3, 7.28e-3. Same with `ls_iterations` 50: unchanged.
- Reference, same test with MJX (`Impl.JAX`, `jax_thor_test`): after 20 steps 1.07e-3, 9.28e-4, 6.92e-4, 1.99e-3; after 200 steps 2.05e-2, 8.02e-3, 1.61e-2, 9.55e-3. MuJoCo Warp is as close to native MuJoCo as MJX; the gap is the float32 contact solver of both, growing with time (the pendulum, without contacts, was within 1e-6).
- MuJoCo Warp prints a warning that MJX does not: "linesearch iterations limit reached - please increase ls_iterations beyond 10". The D-003 setting saturates the line search on the biped in both engines; to keep in mind (it does not change the gap here).

### Step 4 — option A, first measure

Copy of `scripts/train_biped.py` in `choix-pile/a/`; differences: `XML_PATH` found from the script's own location, policy written to `POLICY_OUT` (the original overwrites `scripts/biped_policy.npz`), peak GPU memory printed (JAX `memory_stats`), run with `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Default settings (1 024 envs, rollout 64, minibatch 8 192, 5 epochs, lr 3e-4, γ 0.99, λ 0.95).
Short run, seed 1, 2 million steps: 95.7 s including compilation, about 36 700 steps per second, mean reward per step 0.819 and episode length about 60 steps at the end, GPU peak 192 MiB.
Then launched: 50 million steps for seeds 1, 2 and 3.

### Step 5 — option B environment (2026-12-15)

Script `biped_warp.py` (`choix-pile/b/`, `~/venvs/warp_torch`): class `WarpBiped`, RSL-RL `VecEnv` interface. MuJoCo Warp `Data` for all environments, `qpos`, `qvel`, `ctrl` seen by PyTorch through `wp.to_torch`; the 4 physics steps per action recorded once as a CUDA graph (`wp.ScopedCapture`) and replayed. Pitfall met: a CUDA graph cannot be captured on the default stream ("Warp error: unknown stream"); PyTorch and Warp both run on one new stream (`torch.cuda.set_stream`).

Same as option A: model and D-003 settings, observation (17 values), reward, fall rule (3 steps), 800 steps per episode, action `tanh` of a Gaussian sample with the log-probability taken before `tanh`, no bootstrap at the time limit (no `time_outs` given to RSL-RL), network 2 × 128 `tanh` for actor and critic, initial std e^−0.5, 1 024 envs, rollout 64, 8 minibatches of 8 192, 5 epochs, lr 3e-4 fixed, γ 0.99, λ 0.95, clip 0.2, value coefficient 0.5, entropy 0.005, advantages normalized over the whole batch, no observation normalization.
Differences: RSL-RL clips the gradient norm (set to 1e9, so in effect off), uses PyTorch's default layer initialization (A: Gaussian He-like); the MuJoCo Warp line-search overflow print is silenced (first `m.opt.warn_overflow = 0`, which silenced every overflow warning; after the review, only `LS_ITERATIONS` is silenced and a run checks that no other overflow is printed).

Check `test_env_match.py` (pytest): same initial state and the same 60 random actions in A (`MjxBiped.step`, `jax_thor_test`) and B. Result: same end step (fall at step 60); over the first 30 steps (0.6 s), largest gap 2.88e-3 on positions and 2.58e-3 on the reward; later, the gaps grow like those of MJX versus native MuJoCo (step 2), mostly on the joint velocities at contact impacts. 1 passed.

Short run, seed 1, 1 million steps (GPU shared with option A's training at the same time): about 32 000 steps per second, mean reward per step 0.892 and episode length about 54 at the end, 30.7 s; peak 67 MiB in PyTorch's allocator (Warp's memory not counted).

### Common evaluator

`evaluate.py`: native MuJoCo (CPU, float64), 10 episodes with seeds 0 to 9, deterministic policy `tanh(mean)`, reset and fall rule of `NativeBiped`, up to 800 steps (16 s); prints falls, mean length and mean forward speed. Both options are judged by the same code. On the existing `scripts/biped_policy.npz`: falls 1/10, mean length 776 steps (15.5 s), mean forward speed 0.630 m/s.

### Step 4 — option A, 50 million steps (2026-12-15)

`train_biped_a.py --train --steps 50000000 --seed N` (762 updates of 65 536 transitions), `jax_thor_test`, alone on the GPU except during the first 15 minutes of seed 1 (short tests of option B at the same time). Mean reward per step and episode length estimated over the last rollout (the estimate `1 / done rate` over 64 steps is rough, and can exceed 800):

| Seed | 3.3 M steps | 13.1 M | 26.2 M | 39.3 M | 49.8 M (end) | Total time | Speed | GPU peak (JAX) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.637 | 0.900 | 1.418 | 1.713 | 1.891 (length ≈ 728) | 1 375.2 s | about 38 000 steps/s | 192 MiB |
| 2 | 0.732 | 1.728 | 2.286 | 2.353 | 2.374 (length ≈ 771) | 1 358.4 s | about 38 000 steps/s | 192 MiB |
| 3 | 0.827 | 0.514 | 1.335 | 1.619 | 1.708 (length ≈ 799) | 1 366.6 s | about 37 000 steps/s | 192 MiB |

First update about 31 s (XLA compilation). Evaluation of the three policies: with option B's, at the end.

Option B's first update, alone on the GPU: about 56 000 steps per second (setup 1.4 s, no long compilation).

### Step 5 — option B, 50 million steps (2026-12-15)

`biped_warp.py --steps 50000000 --seed N`, `~/venvs/warp_torch`, alone on the GPU (the common evaluation of seed 1 ran on the CPU during seed 2). Same progress measures as option A:

| Seed | 3.3 M steps | 13.1 M | 26.2 M | 39.3 M | 49.8 M (end) | Total time | Speed | GPU peak (PyTorch allocator only) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.487 | 2.074 | 2.258 | 2.293 | 2.322 (length ≈ 830) | 835.0 s | 50 000 to 66 000 steps/s | 67 MiB |
| 2 | 0.503 | 2.034 | 2.280 | 2.315 | 2.335 (length ≈ 898) | 833.4 s | 53 000 to 66 000 steps/s | 67 MiB |
| 3 | 0.505 | 1.921 | 2.286 | 2.311 | 2.324 (length ≈ 580) | 803.7 s | 54 000 to 70 000 steps/s | 67 MiB |

Setup 1.4 s, no long compilation.

### Step 3 — physics speed of the biped (2026-12-15)

Scripts `bench_mjx.py` (`jax_thor_test`) and `bench_warp.py` (`warp_torch`), run alone on the GPU after the trainings: biped with D-003 settings, a random constant command per environment, 800 physics steps (4 s simulated), second run timed (the first includes compilation). MJX with `impl="jax"`, MJX with `impl="warp"` (`naconmax = 16 × envs`, `njmax 64`), MuJoCo Warp directly (CUDA graph of one step, replayed 800 times).

| Envs | MJX `jax`: physics steps/s | MJX `warp` | MuJoCo Warp | MJX `jax` compile + run | MJX `warp` compile + run | MuJoCo Warp setup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 999 | 3 073 | 3 185 | 10.07 s | 1.76 s | 0.65 s |
| 64 | 39 823 | 126 503 | 132 646 | 11.49 s | 1.07 s | 0.01 s |
| 1 024 | 180 688 | 1 232 533 | 1 267 882 | 16.66 s | 1.28 s | 0.02 s |
| 4 096 | 194 033 | 1 987 527 | 2 055 797 | 30.17 s | 2.32 s | 0.03 s |
| 8 192 | 156 744 | 2 230 285 | 2 241 977 | 58.55 s | 3.59 s | 0.04 s |

JAX peak memory, MJX `jax`: 160 to 341 MiB; MJX `warp`: 0 to 276 MiB (Warp buffers partly outside JAX's count). MuJoCo Warp: not measurable in this first run (`torch.cuda.mem_get_info` gives the whole system on the Jetson, where CPU and GPU share one memory); measured afterwards with Warp's memory pool, see "Measures added after the review".

Reading: on the biped, the Warp implementation is 7 times faster than MJX's JAX implementation at 1 024 environments and 14 times at 8 192; MJX `warp` and MuJoCo Warp directly give the same speed (same kernels).

### Option A with MJX `impl="warp"` (tried, failed)

Since MJX `warp` simulates as fast as MuJoCo Warp, option A with `impl="warp"` (JAX PPO unchanged) could combine the faster physics and the single compiled loop. Tried on `a/train_biped_a.py` with `MJX_IMPL=warp` (error kept in `results/a_mjx_warp_error.txt`): fails at the first rollout with `jax.errors.UnexpectedTracerError` (a `float32[16]` value under `vmap` escapes the transformation, 16 = `naconmax` per world). Tried without success: data built inside the reset, reset inside the step reusing the current data, physics substeps unrolled instead of `fori_loop`. Not solved within the time given to it; the speed of this variant stays unmeasured. MuJoCo Playground does use MJX `warp` with Brax (its pendulum ran in this session), so it is possible with a different environment structure.

### Step 6 — comparison (2026-12-15)

Common evaluation (`evaluate.py`, native MuJoCo, 10 episodes, seeds 0 to 9, deterministic policy, 16 s):

| Policy | Falls | Mean forward speed (min to max) | Mean reward per step at the end of training |
|---|---|---|---|
| A seed 1 | 0/10 | 1.463 m/s (1.438 to 1.487) | 1.891 |
| A seed 2 | 0/10 | 1.705 m/s (1.686 to 1.728) | 2.374 |
| A seed 3 | 0/10 | 1.335 m/s (1.316 to 1.347) | 1.708 |
| B seed 1 | 0/10 | 1.806 m/s (1.791 to 1.834) | 2.322 |
| B seed 2 | 0/10 | 1.743 m/s (1.721 to 1.772) | 2.335 |
| B seed 3 | 0/10 | 1.651 m/s (1.621 to 1.669) | 2.324 |
| `scripts/biped_policy.npz` (existing) | 1/10 | 0.630 m/s (0.604 to 0.655) | — |

| Measure | A — MJX (`jax`) + PPO by hand in JAX | B — MuJoCo Warp + PyTorch + RSL-RL |
|---|---|---|
| 50 M steps of training | 1 358 to 1 375 s (about 23 min) | 804 to 835 s (about 14 min): 1.65 times faster |
| Training speed | about 37 000 to 38 000 steps/s | about 60 000 steps/s on average |
| Start | about 31 s of compilation | 1.4 s |
| Pure physics, 1 024 envs | 180 688 physics steps/s | 1 267 882 physics steps/s |
| Falls (3 seeds × 10 episodes) | 0/30 | 0/30 |
| Mean speed over the 3 seeds | 1.50 m/s | 1.73 m/s |
| Spread between seeds (reward at the end) | 1.708 to 2.374 | 2.322 to 2.335 |
| GPU memory | 192 MiB (JAX peak) | 67 MiB in PyTorch + 161 MiB in Warp's pool (measured after the review) |
| Installation | JAX with CUDA plugin, MJX | PyTorch from the PyTorch index (cu132), MuJoCo Warp, Warp, RSL-RL; one dry run, one pin (PyOpenGL) |
| Pitfalls met | Brax lags behind JAX (`device_put_replicated`); MJX `warp` + vmapped env: tracer error | CUDA graph not capturable on the default stream; line-search overflow warnings (silenced) |

Differences of settings to keep in mind when reading the learning results (criterion 3): network initialization (A: Gaussian He-like; B: PyTorch default), gradient clipping (B: set to 1e9, in effect off), weight of the value loss (A: 0.5 × 0.5 × squared error, so 0.25; RSL-RL: 0.5 × squared error, checked in RSL-RL 5.5.2's `ppo.py`: twice A's weight, probably of little effect since Adam rescales gradients and actor and critic are separate networks), physics engine (A: MJX `jax`; B: MuJoCo Warp; same model and settings, gaps of the same order as with native MuJoCo). Corrected after the review (objection 1): an earlier version of this sheet said that A's environments always restart from the same initial state; that was wrong (`reset` splits the key and the new key is kept at each reset). The cause of B's better and steadier learning was then found to be the initialization (see "Initialization test" below). The speed comparison is not a pure stack comparison either (objection 2): A's time is mostly MJX's JAX physics.

Where B's time goes: about 60 000 actions per second = 240 000 physics steps per second, a fifth of what MuJoCo Warp alone reaches at 1 024 environments; most of B's time is in PyTorch, RSL-RL and Python, not in the physics. Room to gain later: more environments, `torch.compile`, fewer synchronizations (the progress line reads two GPU values per update).

Not checked: whether the gaits alternate the feet (no foot-contact measure yet; milestone 2 task); a single training budget (50 M steps).

### Measures added after the review (2026-12-15)

**Return per episode** (common evaluator, training reward summed over the episode, native MuJoCo, 10 episodes, seeds 0 to 9): A seeds 1, 2, 3: 1 677.7, 2 054.2, 1 485.2 (mean 1 739.0); B seeds 1, 2, 3: 1 932.0, 1 973.6, 1 975.3 (mean 1 960.3). No falls (60 episodes).

**Time to a reward threshold** (mean reward per step over a rollout, first logged update reaching it; thresholds chosen after seeing the runs, so indicative):

| Threshold | A seed 1 | A seed 2 | A seed 3 | B seed 1 | B seed 2 | B seed 3 |
|---|---|---|---|---|---|---|
| 1.0 | 458 s / 15.7 M | 288 s / 9.2 M | 548 s / 19.7 M | 115 s / 6.2 M | 106 s / 5.9 M | 101 s / 6.2 M |
| 1.5 | 811 s / 28.8 M | 367 s / 12.1 M | 892 s / 32.4 M | 144 s / 7.9 M | 134 s / 7.5 M | 137 s / 8.5 M |
| 1.7 | 1 050 s / 38.0 M | 393 s / 13.1 M | 1 301 s / 47.5 M | 160 s / 8.8 M | 162 s / 9.2 M | 167 s / 10.5 M |
| 2.0 | never | 445 s / 15.1 M | never | 201 s / 11.5 M | 221 s / 12.8 M | 232 s / 14.7 M |

B needs fewer steps, not only less time: part of the gap is on the learning side (algorithm or initialization), not the physics.

**Line search**: MuJoCo Warp, `ls_iterations` 50: same speed as 10 at every size (1 265 142 physics steps/s at 1 024 envs), no overflow warning other than the silenced line search. MJX `jax`, `ls_iterations` 50: about twice slower (89 943 physics steps/s at 1 024 envs, 82 451 at 8 192): MJX runs a fixed number of iterations, MuJoCo Warp stops when converged.

**Overflow check**: B, 5 M steps, seed 4, only `LS_ITERATIONS` silenced: no overflow message (contacts, constraints). 90.9 s.

**Memory**: Warp memory pool high-water mark (`wp.get_mempool_used_mem_high`): 161 MiB at 1 024 envs, 645 MiB at 4 096, 1 291 MiB at 8 192 (benchmark; the mark keeps the maximum since the start of the process). B training at 1 024 envs: 161 MiB Warp + 67 MiB PyTorch; at 4 096: 645 MiB + 170 MiB. A (JAX peak): 192 MiB at 1 024, 430 MiB at 4 096.

**4 096 environments**, 20 M steps, seed 1, minibatch 32 768 (8 minibatches):

| | Speed | Total time | First update | Mean reward per step at 15.7 M steps |
|---|---|---|---|---|
| A | about 40 000 to 41 600 steps/s | 530.4 s | 37.0 s | 0.550 |
| B | about 150 000 steps/s | 132.4 s | 2.0 s | 0.733 |

At 4 096 environments B is 3.7 times faster than A: MJX's JAX physics stops scaling, MuJoCo Warp keeps scaling. Neither has learned much in 20 M steps with 4 times bigger batches (fewer updates); not a quality comparison.

**Initialization test (objection 1)**: option A unchanged except the network initialization, set to PyTorch's default for linear layers (uniform in ±1/√fan_in for weights and biases, `a/train_biped_a.py` with `TORCH_INIT=1`), 20 M steps, 1 024 envs, seeds 1 to 3, alone on the GPU:

| | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Reward per step at 20 M steps, A (He-like init) | 1.165 | 2.252 | 1.035 |
| Reward per step at 20 M steps, A (PyTorch init) | 2.208 | 2.306 | 2.188 |
| Reward per step at 20 M steps, B | 2.222 | 2.219 | 2.196 |
| Threshold 2.0 reached, A (PyTorch init) | 303 s / 9.8 M | 304 s / 9.8 M | 311 s / 10.2 M |
| Threshold 2.0 reached, B | 201 s / 11.5 M | 221 s / 12.8 M | 232 s / 14.7 M |
| Return per episode (evaluator), A (PyTorch init, 20 M steps) | 1 890.0 | 1 943.5 | 1 939.5 |
| Return per episode (evaluator), B (50 M steps) | 1 932.0 | 1 973.6 | 1 975.3 |

All without falls. **Conclusion: the learning gap came from option A's initialization, not from the stack.** With the same initialization, A learns as fast in steps as B (even slightly faster) and as steadily. Side result for the project: `scripts/train_biped.py`'s initialization is the main cause of its slow and seed-dependent learning (matches the backlog task "Initialize the last actor layer at a small scale").

4 096-environment policies (20 M steps, seed 1, evaluator): A falls 3/10, mean return 307.4; B falls 0/10, mean return 1 273.0. Both undertrained at this budget (4 times fewer updates); A also has its He-like initialization here.

### Step 6 — conclusion of the comparison (2026-12-15)

Antoine's criterion (review answer 7): no falls, and B's mean return within ±10 % of A's.

- Original A (He-like init, 50 M steps): mean return 1 739.0; B 1 960.3: B is 12.7 % **above** A, no falls on either side.
- A with the same initialization as B (20 M steps): mean return 1 924.3; B is 1.9 % above: **similar results; criterion met.** "Within ±10 %" is read as "B not more than 10 % below A".
- Limit (second review, objection 1): this last comparison puts A trained 20 M steps against B trained 50 M steps. At the same 20 M steps, the training logs give close rewards per step (A 2.208, 2.306, 2.188; B 2.222, 2.219, 2.196), but B's 20 M-step policies were not passed to the evaluator. **Accepted by Antoine on 2026-12-15**: not needed, B is chosen in any case.

Speed: B trains 1.65 times faster at 1 024 environments (about 60 000 against 38 000 steps/s) and 3.7 times faster at 4 096 (about 150 000 against 40 000), starts in 1 to 2 s instead of 30 to 37 s. The gain comes from the physics engine (MuJoCo Warp against MJX's JAX implementation); outside physics, A's compiled JAX loop is probably cheaper than PyTorch + RSL-RL (reviewer's estimate from the measured speeds: about 4 µs against 13 µs per action and environment; not measured directly). A with MJX's Warp implementation might match or beat B but could not be run (tracer error), so it stays unmeasured.

### Step 8 — decision (2026-12-15)

Antoine chooses option B: MuJoCo Warp + PyTorch + RSL-RL (D-021, D-022, D-023 in `architecture.md`). Follow-up tasks added to the backlog: scoping revision (`/kit:cadrage`), lesson 00 on the new stack (renamed), install guide and `check_setup.py` for the new stack (PyTorch index restricted, `pip-audit`), port of the biped (milestone 2); lessons 01 and 02 updated (PPO by hand in PyTorch, then RSL-RL). Removed from the backlog: "Choose the reinforcement learning library for later (D-014)", settled.

### Second review (`/kit:validate`, 2026-12-15)

Code review of the task by `kit:critique`; Antoine's answers and what was done:

1. Criterion checked at different training budgets (A 20 M, B 50 M) → **accepted by Antoine**, not rerun; limit written in the conclusion.
2. Proofs quoted in the sheet missing from `results/` → rerun (under 5 minutes) and kept: `zero_copy.txt`, `mjx_gap.txt` (same numbers, last digit of two gaps differs: 7.62e-3 against 7.61e-3, 9.56e-3 against 9.55e-3), `test_env_match.txt`, `a_mjx_warp_error.txt`, `jax_thor_test_packages_before.txt` and `_after.txt` (identical). Not kept: the two short trial runs of steps 4 and 5 (95.7 s; about 32 000 steps/s) and the first B update alone on the GPU (about 56 000 steps/s): quoted from the console, said so in `choix-pile/README.md`.
3. B's `.npz` holds the actor only, not the full D-005 format → D-005 and D-021 say "actor only"; full export is a criterion of the port task.
4. Two logs come from an earlier version of the scripts (`bench_warp.txt` printed the whole system memory; `b_log_seed*.txt` silenced every overflow warning) → noted in `choix-pile/README.md`.
5. Value-loss weight not listed → checked in RSL-RL's code (twice A's weight), added to the differences.
6. Scoping contradicts D-021 to D-023 → **accepted by Antoine** until the scoping revision (next task, priority high).
7. Install command of step 1 → warning written next to it.
8. `tasks.md`: lesson 00 stays in progress (paused, it will be modified, not replaced; Antoine); stale references to D-008, D-014, D-015 fixed.
9. Minor: the three option A copies merged into one (`a/train_biped_a.py`, switches `TORCH_INIT` and `MJX_IMPL`, French comments kept from the original, said in its header); venv paths presented as examples; `biped_warp.py` checks the real `.npz` name before refusing to overwrite, `train_biped_a.py` refuses an existing `POLICY_OUT`; four sentences of the sheet corrected.
- 2027-01-01, before the repository becomes public: in three raw outputs of `results/` (`a_mjx_warp_error.txt`, `jax_thor_test_packages_before.txt` and `_after.txt`), the folders of the Jetson are replaced by `<repository>` and `<clone of mujoco_playground>` (rules.md: no machine-specific path); nothing else changed in them.
