# Rules — read before any change

## Strictly forbidden

- Writing code without reading `documentation/pilotage/tasks.md` (risk of working outside the scope).
- Duplicating logic: check that no existing function already does it.
- Writing a secret (password, key, token) in the code or in `documentation/`.
- Overwriting `jax-examples/biped/biped_policy.npz` (starting a JAX training run) without the owner's agreement: it is the only copy of that policy.
- Writing in a lesson a number, a curve or a GIF that does not come from a real run (RM-08 in `cadrage.md`).
- Publishing a lesson drafted by the AI without Antoine's review and approval.
- Adding a paid service or a dependency on an online service (zero budget).
- Writing a machine-specific path in versioned code or documentation.

## Mandatory

- Respect the quality requirements of `documentation/cadrage.md` (`EQ-`) in every change.
- Tick the steps in `documentation/pilotage/tasks.md` as you go, not at the end.
- Record every non-trivial architecture decision in `documentation/architecture.md` (Decisions).
- Update `documentation/context.md` if a global behaviour changes.
- Commits follow the "Git workflow" section below.
- Each learning experiment has its sheet in `features/`: goal, settings (full command, seed), duration, measured results, conclusion.
- **Language**: everything in the repository is in English (README, lessons, code comments, script messages, commit messages, `documentation/`). Only the AI configuration (`AGENTS.md`, `CLAUDE.md`, `.claude/`, `documentation/garde-fous.json`, `documentation/capteurs.json`) stays in French, like the conversations with Claude (decision D-019). Headings keep the French keywords the kit plugin looks for, in parentheses.
- A lesson lives in its own folder `lessons/NN-name/` and depends on no other lesson (D-009). A lesson is frozen from v1.0 on, then as soon as it is published: only a bug, missing or additional information (such as a lock file made again in a new tested environment) or a security update can change it, and the change is reported in the lesson (RM-02).
- Each lesson has its dependency files with exact versions, per platform if needed (D-011), and its tests in `lessons/NN/tests/`: quick ones before each commit, heavy ones at the end of a milestone.
- A test of the lessons never requires a change in an earlier, frozen lesson when a new lesson is added: it compares a lesson with the earlier ones only (found at the validation of the section *Setup*, 2026-12-31).
- A figure from a run whose episodes start at random, without a seed, is given with the fact that it changes from one run to the other (found with the example of Stable-Baselines3 of lesson 00, 2026-12-31).
- Each new technical term of a lesson is added to `GLOSSARY.md` (RM-06).
- A command given in a lesson page never writes into the reference files of the lesson (`results/`, `policies/`, `policy.npz`) nor next to the weights kept in `documentation/`: its output goes into `checkpoints/`, by default or with `--out checkpoints/…`. Check it in a copy of the lesson without `checkpoints/` (found at the validation of lesson 02, 2026-12-30; the scripts of lessons 01 and 02 now make a missing output folder, 2027-01-01). `tests/test_lesson_commands.py` checks the commands of the pages and of the scripts' messages, from lesson 01 on. Exception, lesson 00, published before this rule: its scripts `04_`, `05_` and `07_` write their outputs into its `results/`, as its page says (`results/speed.csv` gets the times of each run); kept as it is, decided by Antoine on 2026-12-31 (`features/verification-jetson.md`).
- The root `README.md` is the GitHub landing page. It stays short (decided on 2026-12-16): every lesson has one row in the table of its "Lessons" section (number, title with a link once the lesson exists, what the reader learns, state: Available, In progress or Planned). The details (why, real outputs and results, files to read) live in the page it links to: the lesson's `README.md`, `INSTALL.md` or `tests/README.md`. `tests/test_readme.py` checks the table and the links.
- In lesson 02, the observation, the reward, the fall and the starts are written once, in the rule functions of `biped_env.py`, used by the GPU batch and by the window: never write a second copy of a rule. A new term of the reward is a setting of `RewardSettings`, off by default (D-042, D-046), measured before and after with the same seed (EQ-05). `MjxBiped` and `NativeBiped` of `jax-examples/biped/train_biped.py` are no longer maintained (D-047).
- `lessons/01-…/ppo.py` and `lessons/02-…/ppo.py` stay the same code, apart from `HIDDEN`, the comments and the messages (root test `test_the_lessons_share_the_same_ppo`): a change goes into both, measured on both robots.
- A paper cited in a lesson is read in full first (D-049): Antoine downloads its PDF into `documentation/pilotage/inbox/papers/`, outside git (its license is not ours), and the assistant reads it there; the assistant does not fetch web pages (`WebFetch` is denied in `.claude/settings.json`).

## Git workflow (Organisation git)

Commit conventions are checked by the git hook `.githooks/commit-msg`, for everyone, once enabled in the clone (`git config core.hooksPath .githooks`, see `dev.md`). It is never bypassed (`--no-verify`) and only edited by hand.

- Hosting: GitHub (`metr0rider/humanoid_robot_experiment`)
- Main branch: `main` — not protected
- Way of working: directly on the main branch
- Commit messages: Conventional Commits — `<type>(<scope>): <description>`, description in English in the imperative ("add", "fix"), 72 characters at most, a body that says why, a `Ref:` line to the sheet and the requirements
- Branch names: free (not checked)
- Allowed types: those of the kit (`feat fix docs style refactor perf test build ci chore revert`)
- Suggested scopes: `models`, `pendulum`, `biped`, `ppo`, `pilotage`
- Before each commit: a second git hook, `.githooks/pre-commit`, runs ruff and the quick tests (D-028; not for an automatic merge commit, see `dev.md`); same rules as `commit-msg`: never bypassed, only edited by hand
- Continuous integration: none; the `pre-commit` hook replaces it for ruff and the quick tests. The tests of MuJoCo Warp on the GPU are heavy ones, run by hand at the end of a milestone

## Environments and deployment

- Environments: local (Jetson, and an x86 PC for checks); publication on GitHub
- Delivery: at the end of a milestone that publishes a version (milestone 2 has none, D-048), security audit of the lessons' packages (`dev.md`, "Security audit", D-027), then push to `main`, tag `v*` (`v0.1`, `v1.0`, `v1.1`…) and GitHub Release; done by Antoine (the AI does not push, supervised profile)
- Rollback: go back to the previous tag
- No deployment to a real robot (outside the first version)

## Readability — the project must stay maintainable without AI

A developer who discovers the project must be able to find their way alone, with `documentation/architecture.md` and `documentation/features/`, without an AI.
- **Explicit names** (variables, functions, files, classes): they say what the thing is or does. No obscure abbreviations.
- **Short functions**, one responsibility each; return early rather than stacking nested `if`s.
- **Simple over clever**: no tricks, no abstraction "for later", no dependency for ten lines.
- **Follow the style of the existing code** (organization, naming, English comments) rather than introducing a new one.
- **Comments explain why**, not what: a non-obvious physical or numerical choice, a workaround, a surprising choice.
  Exception, lesson code (`lessons/`): it is written to be learned from, so its comments also explain what the code does, line by line where needed, including the Python syntax a beginner may not know (decided with Antoine, 2026-12-16).
- **No dead code**, duplicated logic, or TODO without a matching task.
- Final test: does someone who opens this file for the first time understand what it does in two minutes?

## Source of truth

The MJCF models in `models/` are the original robots; the lessons have their own copies. `jax-examples/biped/train_biped.py` (not maintained, D-047) also reads `models/bipede.xml`, through `JOINT_NAMES`, `ACTION_DIM`, `OBS_DIM`, `RESET_JOINTS`, `TARGET_HEIGHT`, and through `load_model()`, which replaces the integrator and the solver iterations.

After any change to a file in `models/`, from the root of the repository:

1. Check that the model loads: `python -c "import mujoco; m = mujoco.MjModel.from_xml_path('models/bipede.xml'); print(m.nq, m.nv, m.nu)"` (use the changed file).
2. For `bipede.xml`: change lesson 02's copy the same way, as below. The JAX example is not maintained: its constants are not updated (D-047).

Lesson 02 has its own copy, `lessons/02-biped-walking/biped.xml`, with the solver settings of D-003 written in it (D-009); its constants and the default settings of the reward and of the fall (`RewardSettings`, `FallSettings`, D-042) are at the top of `biped_env.py`. `tests/test_lesson_models.py` checks that it still moves as `models/bipede.xml`: change both, or say in the lesson what differs. After a change: `python -m pytest -m heavy lessons/02-biped-walking` and `python -m pytest -m heavy tests/test_lesson_models.py` (the comparison with `models/bipede.xml`, run with the quick tests too), then a short training, `python lessons/02-biped-walking/biped.py train --steps 2000000`, with no diverged simulation in the log.

## AI autonomy (Autonomie de l'IA)

Enforced by Claude Code at project level (`.claude/settings.json`, versioned). Any other AI follows these rules the same way.

- Profile: supervised ("encadré")
- Writing: project folder only
- Reading: project folder only (plus the files of the kit plugin); never the credential folders
- Project files: changed with agreement, every time
- Commands: with agreement, every time
- Git: read-only (status, log, diff); the owner makes the commits — shared history is never rewritten
- Dependencies: forbidden (installing and downloading are done by the owner)
- Deployment: not applicable

## Guardrails (rules that must never be broken)

The rules that no session may break are declared in `documentation/garde-fous.json`: protected files and forbidden commands, each with its reason. With Claude Code, the kit plugin **refuses** the action before it happens; any other AI and any person must respect them the same way.

This file is only edited by hand, by a person: an AI proposes a rule, it does not write it.

## Scope

Each task has a scope in `documentation/pilotage/tasks.md`. A change outside the scope that seems necessary:
1. report it in the answer;
2. create a task (`/kit:bug` or `/kit:feature`);
3. continue the current task without drifting.
