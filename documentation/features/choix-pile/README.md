# Stack choice experiment: scripts and logs

Scripts and logs of the measured comparison in [`../choix-pile.md`](../choix-pile.md) (2026-12-15, Jetson AGX Thor), kept so the measures can be replayed (EQ-04) and the option B prototype can serve the port of the biped. These are experiment files, not lesson code: they are not run by the test suite.

| File | Venv | What it does |
|---|---|---|
| `a/train_biped_a.py` | JAX | Option A: copy of `scripts/train_biped.py` (French comments kept from the original); writes the policy to `$POLICY_OUT` (refused if it exists) instead of overwriting `scripts/biped_policy.npz`, prints the JAX peak memory. `TORCH_INIT=1`: PyTorch's default initialization (the test that explained the learning gap). `MJX_IMPL=warp`: MJX's Warp implementation, fails with `UnexpectedTracerError` |
| `b/biped_warp.py` | PyTorch | Option B: the biped in MuJoCo Warp, seen by PyTorch, trained with RSL-RL's PPO; refuses to overwrite an existing `--out` |
| `b/zero_copy.py` | PyTorch | MuJoCo Warp arrays shared with PyTorch without copy, compared with native MuJoCo |
| `b/mjx_gap.py` | JAX | The same gap for MJX, as a reference |
| `b/env_a_ref.py`, `b/env_a_ref.npz` | JAX | Records option A's environment on 60 fixed actions |
| `b/test_env_match.py` | PyTorch | pytest: option B's environment matches option A on those actions |
| `bench_mjx.py` (argument `jax` or `warp`), `bench_warp.py` | JAX / PyTorch | Physics speed of the biped at 1 to 8 192 environments (`SIZES`, `LS` variables) |
| `evaluate.py` | either | Common evaluator: native MuJoCo, 10 episodes, seeds 0 to 9, deterministic policy; falls, length, speed, return |
| `results/` | — | Logs and outputs of the runs quoted in the sheet (exceptions below) |

The logs were cleaned before being copied: Warp's "Module … load" lines and repeated line-search warnings removed (counted at the end of the file), local paths replaced by `~` and `<experiment folder>`. The trained policies (`.npz`) were not kept; `biped_warp.py` exports the actor only (enough for `evaluate.py`, not for `scripts/train_biped.py`'s `load_policy`).

Two "venvs" are used: one with JAX (the author's is `~/venvs/jax_thor_test`) and one with PyTorch, MuJoCo Warp and RSL-RL (the author's is `~/venvs/warp_torch`, install command in the sheet, step 1); the paths below are examples.

Not in `results/`: the two short trial runs of steps 4 and 5 and the first B update alone on the GPU (numbers quoted from the console). Two logs come from an earlier version of the scripts: `bench_warp.txt` printed the memory of the whole system (now: Warp's memory pool, see `bench_warp_ls10.txt`), and `b_log_seed1.txt` to `b_log_seed3.txt` silenced every MuJoCo Warp overflow warning (now: only the line search); the 5 M-step check `b_log_overflow_check.txt`, run with the current setting, printed no overflow. The checks rerun from this folder on 2026-12-15 (`zero_copy.txt`, `mjx_gap.txt`, `test_env_match.txt`, `a_mjx_warp_error.txt`, package lists) give the sheet's numbers (two gaps differ in their last digit).

Examples, from this folder:

```bash
POLICY_OUT=/tmp/a_seed1.npz XLA_PYTHON_CLIENT_PREALLOCATE=false ~/venvs/jax_thor_test/bin/python a/train_biped_a.py --train --steps 50000000 --seed 1
~/venvs/warp_torch/bin/python b/biped_warp.py --steps 50000000 --seed 1 --out /tmp/b_seed1.npz
~/venvs/warp_torch/bin/python evaluate.py /tmp/a_seed1.npz /tmp/b_seed1.npz
```
