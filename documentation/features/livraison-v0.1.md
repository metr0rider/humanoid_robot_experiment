# Delivery: v0.1

**Status**: ✅ Ready on 2026-12-17; published by Antoine (see Publication)
**Milestone**: 1 — Foundations + lesson 00
**Requirements covered**: EF-01, EF-02, EF-03, EF-06 (lesson 00)

First published version: the whole repository, with no earlier tag known. What it brings to readers is in [`CHANGELOG.md`](../../CHANGELOG.md).

## Checks (2026-12-17, Jetson AGX Thor)

In a fresh clone of `23cbfb2`, with the `warp_torch` environment:

| Check | Result |
|---|---|
| Ruff | `All checks passed!` |
| Quick tests | `80 passed, 1 deselected` |
| Heavy tests | `1 passed` |
| `check_setup.py` | ends with `OK` |
| Seven scripts of lesson 00 | all end with 0; curve and GIF identical to the published ones, speeds within about 2 % |
| Secrets (patterns searched in the files and the history) | none found |

Limits:
- `warp_torch` has the versions of `requirements-jetson.txt`, plus other packages (RSL-RL among others). A complete new installation was not made again for this delivery; the last ones are in `install-guide.md` and `dependances.md`.
- Tested on one machine, the Jetson AGX Thor (D-018).

## Security audit (EQ-03)

Run by Antoine on 2026-12-17 with `pip-audit` 2.10.1 (`dev.md`, "Security audit"), on the 54 packages of `lessons/00-mujoco-warp-pytorch-basics/requirements-jetson-lock.txt`: `No known vulnerabilities found`. No decision needed.

## Independent review

The reviewer read the whole repository, with attention to how the parts fit together. No secret, no flaw that can be exploited, no broken step.

| No. | Point | Answer |
|---|---|---|
| 1 | Antoine's Gmail address is in 23 of the 24 commits and becomes public | **Accepted by Antoine**: it is also the contact address of their GitHub page (D-031) |
| 2 | The README of the tagged version said that `v0.1` was being prepared | Fixed |
| 3 | The biped's policy is in the repository, against D-013, and the README said it walks | **Kept, decided by Antoine** (D-029); measured result in the README |
| 4 | The guide cloned `main`, the work in progress | Fixed: `--branch v0.1` (D-030) |
| 5 | `scripts/train_biped.py`: in French, with paths of the author's machine | Header translated and paths removed; the README says that the rest is in French until the port |
| 5b | French names in `models/pendule_motorise.xml`, French messages in the hook `commit-msg` | Not changed. The model: backlog, lesson 01. The hook comes from the kit and is only edited by hand |
| 6 | `context.md` described deleted scripts | Fixed |
| 7 | Lesson 00: 5 245 steps per second instead of 5 236 | Fixed, reported in the lesson (RM-02) |
| 8 | `INSTALL.md`: disk space perhaps too small with `pip`, L4T R38 not mentioned | Fixed: 12 GB announced as a precaution, not measured; R38 is JetPack 7.0 |
| 9 | Lesson 00: "none of their policies fell" hid that the MuJoCo Warp ones had trained 50 million steps, not 20 | Fixed, reported in the lesson (RM-02) |
| 10 | `.claude/settings.json` allows `git diff` without asking; some of its options can read or write outside the repository | **Risk accepted by Antoine on 2026-12-17**: low, not tried |

## Publication

Antoine made the commit and the tag `v0.1` (`e8a3497`) on 2026-12-17, and decided the same day that **the repository stays private until `v1.0`** (D-032). Until then, only people with access can open the links and run the clone command of the guide.

Rollback: delete the release and go back to the previous tag. Once the repository is public, it can be made private again, but what was read or copied stays public.
