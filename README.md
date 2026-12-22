# humanoid_robot_experiment

A step-by-step tutorial, written as I learn, on how to train a robot in simulation with reinforcement learning. It starts with a simple pendulum and goes up to a two-legged robot that learns to walk in 2D; humanoid robots are the long-term aim. It is written for complete beginners: no prior knowledge of reinforcement learning, of MuJoCo (the physics simulator) or of PyTorch (the library for neural networks) is expected. Each lesson explains what I wanted to do, how I did it, and what came out of it.

![A blue bar with a red ball at its end swings above a grey floor, on a light blue sky.](lessons/00-mujoco-warp-pytorch-basics/results/pendulum.gif)

*The pendulum of lesson 00, simulated and drawn with MuJoCo.*

> **Status**: work in progress. The installation guide and lesson 00 are available; lessons 01 and 02 come next. The latest published version is [`v0.1`](https://github.com/metr0rider/humanoid_robot_experiment/releases/tag/v0.1), the one the installation guide installs; [`CHANGELOG.md`](CHANGELOG.md) says what each version brings. The `main` branch holds the work in progress.

## Lessons

| No. | Lesson | What you learn | State |
|---|---|---|---|
| 00 | [MuJoCo, MuJoCo Warp and PyTorch basics, on a pendulum](lessons/00-mujoco-warp-pytorch-basics/README.md) | Discover the tools: describe a robot, simulate it, check the result against a computation by hand, then simulate thousands of pendulums at once on the GPU | Available |
| 01 | [Introduction to reinforcement learning](lessons/01-reinforcement-learning-pendulum/README.md) | Understand how a robot learns by trial and error: a motorized pendulum trained with PPO, a learning algorithm written by hand | In progress |
| 02 | [A 2D biped learns to walk](lessons/02-biped-walking/README.md) | Put it all together: the robot model, the reward, the training, and how to measure whether the robot really walks | In progress |
| Later | More complex robots and tasks | Chosen along the way | Planned |

New words are explained where they first appear, and gathered in the [glossary](GLOSSARY.md).

## Where to start

**You only want to read.** Open [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md). You need neither a GPU nor any installation: every lesson shows its explanations, its code and its results.

**You also want to run the code.** You need a machine with an **NVIDIA GPU**. The guide covers the NVIDIA Jetson with JetPack 7.x for now (the project is developed on a Jetson AGX Thor); Linux PCs and WSL2 on Windows will be covered later.

1. Follow the installation guide, [`INSTALL.md`](INSTALL.md): it installs PyTorch, MuJoCo, MuJoCo Warp and Warp with the exact versions the tutorial was tested with.
2. Check the result with [`check_setup.py`](check_setup.py), from the root of the repository:

   ```bash
   python check_setup.py
   ```

   It must end with a line starting with `OK`. If it says `FAILED`, look up the message in the guide's [troubleshooting section](INSTALL.md#7-troubleshooting).
3. Open lesson 00, install its few extra packages as its page says, and run its scripts as you read.

## Earlier experiments

Before the tutorial, I trained a 2D biped to move forward with PPO written by hand in JAX: [`jax-examples/biped/train_biped.py`](jax-examples/biped/train_biped.py), with its models in [`models/`](models/). Over 10 trials of 16 s, the policy kept with it (`jax-examples/biped/biped_policy.npz`) moves at 0.63 m/s on average and falls once; its legs move together, they never cross (measured on 2026-12-18). The comments and messages of this script are in French. Its port to MuJoCo Warp and PyTorch is lesson 02, whose robot alternates its feet; [a measured comparison](documentation/features/choix-pile.md) explains this choice of tools. It needs its own JAX environment, not the one of `INSTALL.md`: see [`jax-examples/`](jax-examples/README.md), which also keeps the other JAX code.

## Going behind the scenes

- [`lessons/README.md`](lessons/README.md): how a lesson is organized.
- [`tests/README.md`](tests/README.md): what the automatic tests check, and how to run them.
- [`documentation/`](documentation/README.md): how the project is managed (scoping, decisions, experiments, tasks).

## Credits

This project is made with Claude, an AI assistant by Anthropic, which takes part in all of it: the architecture as well as the code, the tests and the text. A lesson is made in this order:

1. **Research, by me.** I read how others have approached the subject, and choose the approaches I want to try.
2. **Building the system, together.** Claude and I both bring ideas for the architecture, agree on a plan, then build the system jointly: robot models, code and tests.
3. **Exploring it, with Claude's help.** I study the generated system, run it on the Jetson, try what it can do, and change how it works.
4. **Writing the lesson.** Claude writes a first draft; I review and edit it before it is published.

The project management files come from the kit-projet template by Moïse Ali: see [`third-party-notices.md`](third-party-notices.md).

## License

[MIT](LICENSE), for the whole repository: code, text, images, GIFs, robot models and trained policies. You can reuse and change all of it, as long as you keep the copyright notice and the text of the license. The files that come from other projects keep their own license, listed in [`third-party-notices.md`](third-party-notices.md).
