# State of the art: teaching a humanoid robot to walk

> Draft for the scoping and for lesson 02 (decided by Antoine on 2026-12-22: these papers will be used in lesson 02).
> Literature search made on 2026-12-22 with a web search engine (16 queries). Only abstracts and excerpts were read, not the full papers: every number below is the authors' claim, to check in the paper before it is cited in a lesson. Papers whose content was not read at all are marked "(title only)".

## Summary

1. **The choices of lesson 02 are those of the literature**: PPO on thousands of robots in parallel on the GPU (Rudin 2021), the mirror loss (Yu, Turk, Liu 2018; our D-045), rewards for the time a foot is in the air and for a target speed, and several gaits from one reward with settings (Siekmann 2021; our gallery, D-046). The lesson can say so and cite them.
2. **Leads for the next milestones**: a terrain curriculum (lesson on uneven ground), a step clock compared with no clock, an energy weight that changes during the training (straighter legs), adversarial motion priors (AMP) for a more human walk, teacher and student, fast off-policy methods (FastSAC, FastTD3).
3. **Transfer to a real robot** (randomized dynamics, history of observations) is outside the scope, everything stays in simulation: at most a "Going further" section.

## 1. Before learning: model-based methods

| Paper | What it does | Link for the tutorial |
|---|---|---|
| Kajita et al., 2003, "Biped walking pattern generation by using preview control of zero-moment point" — [PDF](https://people.csail.mit.edu/katiebyl/kb/DW2008/papers_of_tangential_interest/kajita03.pdf) | The robot is a "cart on a table"; a preview controller plans the walk from the steps ahead and corrects the ZMP error of the simple model. Shown in simulation on spiral stairs. Long the most used method; works on flat ground with small disturbances | Introduction: what reinforcement learning replaces (a precise model of the robot) |
| Wieber, linear MPC for humanoids — [PDF](https://www.cs.cmu.edu/~cga/ew/wieber-humanoids.pdf) | Improves the ZMP preview control with model predictive control, to resist strong pushes | Same |
| "Centroidal Trajectory Generation and Stabilization based on Preview Control for Humanoid Multi-contact Motion", 2025 — [arXiv 2505.23499](https://arxiv.org/html/2505.23499v1) | Preview control instead of MPC, to lower the cost of computation | Same |
| "Capture Steps: Robust Walking for Humanoid Robots" — [arXiv 2011.02793](https://arxiv.org/pdf/2011.02793) | (title only) Model-based robust walking by choosing where to step | Same |
| "Zero Dynamics, Pendulum Models, and Angular Momentum in Feedback Control of Bipedal Locomotion" — [arXiv 2105.08170](https://arxiv.org/pdf/2105.08170) | (title only) Pendulum models and hybrid zero dynamics for feedback control of a biped | Same |
| "Predictive Whole-Body Control of Humanoid Robot Locomotion" — [arXiv 2004.07699](https://arxiv.org/pdf/2004.07699) | (title only) Whole-body predictive control of a humanoid | Same |
| "Human-Inspired Gait and Jumping Motion Generation for Bipedal Robots Using Model Predictive Control", 2025 — [PMC11763276](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11763276/) | MPC for walking and jumping; recalls that hybrid zero dynamics (HZD) and deep RL are the two successful families | Same |
| Humanoid robotics seminar, TU Darmstadt (J. Johannson) — [PDF](https://www.ias.informatik.tu-darmstadt.de/uploads/Teaching/HumanoidRoboticsSeminar/hr_joshua_johannson.pdf) | (title only) Student review of model-based walking | Background |

## 2. The beginnings of reinforcement learning for walking

| Paper | What it does | Link for the tutorial |
|---|---|---|
| Heess et al., 2017 (DeepMind), "Emergence of Locomotion Behaviours in Rich Environments" — [arXiv 1707.02286](https://arxiv.org/abs/1707.02286) | The only reward is to move forward; varied terrains of growing difficulty (a curriculum) are enough for running, jumping, crouching and turning to appear. A scalable policy gradient (distributed PPO) | Lesson 02: what a reward that only asks for speed gives (our robot of the port, too fast); later, a curriculum |
| Yu, Turk, Liu, 2018 (SIGGRAPH), "Learning Symmetric and Low-Energy Locomotion" — [arXiv 1801.08093](https://arxiv.org/abs/1801.08093), [project page](https://faculty.cc.gatech.edu/~turk/paper_pages/2018_symmetric_locomotion/index.html) | A mirror symmetry loss added to the objective of PPO, not to the reward: paired limbs must not learn different strategies. Without it, learning takes more trials and the gait is asymmetric. A curriculum of assisting forces that fade away allows a high energy penalty. Biped, humanoid, quadruped, hexapod, without motion capture | **Lesson 02: the source of our mirror loss (D-045)**, and of the limp seen without it |
| Abdolhosseini et al., 2019 (MIG), "On Learning Symmetric Locomotion" — [PDF](https://www.cs.ubc.ca/~van/papers/2019-MIG-symmetry/2019-MIG-symmetry.pdf) | Compares several ways of bringing symmetry into deep RL: the loss of Yu 2018, data duplication (mirrored samples), symmetric networks | Lesson 02: our mirrored starts (`mirror_share`) and the loss, compared |
| "Teach Biped Robots to Walk via Gait Principles and Reinforcement Learning with Adversarial Critics", 2019 — [arXiv 1910.10194](https://arxiv.org/abs/1910.10194) | Roboschool Walker2d, a **planar biped like ours**; adds gait rewards: double support, gait cycle, crossing of the feet | Lesson 02: gait rewards on a 2D biped |
| "Bipedal Walking Robot using Deep Deterministic Policy Gradient", 2018 — [arXiv 1807.05924](https://arxiv.org/abs/1807.05924) | Planar biped in Gazebo with DDPG; with a shaped reward, faster walking and even a run at 0.83 m/s | Lesson 02: another algorithm on a planar biped |
| Schumacher et al., 2023-2025, "Natural and Robust Walking using Reinforcement Learning without Demonstrations in High-Dimensional Musculoskeletal Models" (iScience 2025, "Emergence of natural and robust bipedal walking by learning from biologically plausible objectives") — [arXiv 2309.02976](https://arxiv.org/abs/2309.02976), [PMC12002607](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002607/) | A natural, energy-efficient walk emerges without demonstrations when the weight of the energy changes during the training; notes that most RL work ignores energy or only penalizes the actions | Lesson 02, "Going further": straighter legs once the walk is learned (left for later in the gallery) |
| Planar biped with motion priors and deep RL, 2025 — [arXiv 2511.17387](https://arxiv.org/abs/2511.17387v1) | (title only) A 7-joint planar biped, imitation of motion priors combined with deep RL | Lesson 02: planar biped |
| Q. Sun, "Reinforcement Learning for Humanoid Locomotion", TU Darmstadt seminar — [PDF](https://www.ias.informatik.tu-darmstadt.de/uploads/Teaching/HumanoidRoboticsSeminar/hr_qiao_sun.pdf) | (title only) Student review of RL for humanoid walking | Background |

## 3. Thousands of robots in parallel on the GPU

| Paper | What it does | Link for the tutorial |
|---|---|---|
| Rudin, Hoeller, Reist, Hutter, CoRL 2021, "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning" — [arXiv 2109.11978](https://arxiv.org/abs/2109.11978) | Thousands of robots in Isaac Gym on one GPU: the ANYmal quadruped walks on flat ground in under 4 minutes, on uneven ground in 20; a game-like terrain curriculum; transferred to the real robot. Its code became `legged_gym` and RSL-RL | **Lesson 02: the same principle as our 1 024 bipeds in MuJoCo Warp**; lesson 03 uses RSL-RL |
| Zakka et al., 2025, "MuJoCo Playground" — [arXiv 2502.08844](https://arxiv.org/abs/2502.08844), [site](https://playground.mujoco.org/), [technical report](https://playground.mujoco.org/assets/playground_technical_report.pdf) | Open-source robot learning built on MJX: joystick walking of the Berkeley Humanoid, Unitree G1 and Booster T1, transferred zero-shot to the real robots. Version 1.0 moves from JAX to PyTorch and supports MuJoCo Warp | **The reference closest to our stack (D-021)**; its humanoid environments are an example to cite |
| Seo, Abbeel et al., 2025 (Amazon FAR), "Learning Sim-to-Real Humanoid Locomotion in 15 Minutes" — [arXiv 2512.01996](https://arxiv.org/abs/2512.01996) | Off-policy recipes, FastSAC and FastTD3, instead of PPO: a humanoid walk in about 15 minutes on one RTX 4090, transferred to the G1 and the T1 with strong randomization | Later lesson: another family of algorithms |
| Booster Gym, 2025 — [arXiv 2506.15132](https://arxiv.org/abs/2506.15132), [site](https://booster-gym.github.io) | Open-source pipeline from training to deployment (Isaac Gym, randomization, reward design), on the Booster T1: walking in every direction, push recovery, rough ground | Example of a complete open framework |
| Gu et al., 2024, "Humanoid-Gym: Reinforcement Learning for Humanoid Robot with Zero-Shot Sim2Real Transfer" — [arXiv 2404.05695](https://arxiv.org/abs/2404.05695) | Isaac Gym training checked in MuJoCo (sim-to-sim) before the real robot, on two humanoids of different sizes, with a specific reward | Lesson 02: comparing two engines, as our `--compare` between MuJoCo Warp and native MuJoCo |

## 4. Designing the reward

| Paper | What it does | Link for the tutorial |
|---|---|---|
| Siekmann, Godse, Fern, Hurst, ICRA 2021, "Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward Composition" — [arXiv 2011.01387](https://arxiv.org/abs/2011.01387) | One reward made of periodic costs on the forces and speeds of the feet, with simple settings: standing, walking, hopping, running, skipping on Cassie; one policy switches between the gaits | **Lesson 02: the closest to our gallery**, five behaviours from one reward with settings |
| van Marum et al., 2024 (Digit), "Revisiting Reward Design and Evaluation for Robust Humanoid Standing and Walking" — [arXiv 2404.19173](https://arxiv.org/abs/2404.19173) | Compares a step clock (imposed rhythm) with a reward "one foot on the ground" (no clock); the second gives a "stompy" walk that costs energy; proposes evaluation protocols | Lesson 02: our reward has no clock; compare with our protocol RM-03 |
| "Learning Perceptive Bipedal Locomotion over Irregular Terrain", 2023 — [arXiv 2304.07236](https://arxiv.org/abs/2304.07236) | Starts with a clock reward, then moves to a reward of the time each foot is in the air: a fixed rhythm suits rough ground poorly | Lesson 02: our `lift_points` and `step_lift`; later, uneven ground |
| "Learning Bipedal Walking for Humanoids with Current Feedback", 2023 — [arXiv 2303.03724](https://arxiv.org/abs/2303.03724) | (title only) Bipedal walking learned with the current of the motors as feedback | Background |
| "A Gait Driven Reinforcement Learning Framework for Humanoid Robots", 2025 — [arXiv 2506.08416](https://arxiv.org/abs/2506.08416v2) | (title only) Builds on the periodic rewards of Siekmann 2021 for humanoids | Lesson 02, with Siekmann |
| Menlo / Asimov, 2025, "Teaching a humanoid to walk" (company write-up) — [article](https://menlo.ai/research/teaching-a-humanoid-to-walk), [reward design guide](https://docs.asimov.inc/guides/locomotion-training/reinforcement-learning-reward-design) | No clock, so that the robot finds the gait that suits its body; a bonus of +0.5 per second of a foot in the air against shuffling | Lesson 02: shuffling, the fault of our walk tries |
| "Deep Reinforcement Learning for Real-World Humanoid Robot Locomotion Control with Automatic Reward Learning", Research — [DOI 10.34133/research.1123](https://spj.science.org/doi/10.34133/research.1123) | The weights of the reward are learned automatically; trained in Isaac Lab, transferred to a real G1 without fine-tuning | "Going further": instead of tuning by hand as in the gallery |
| "TactileStep: Sole Tactile Learning for Regulating Foot-Terrain Interaction in Humanoid Locomotion", 2026 — [arXiv 2609.28959](https://arxiv.org/abs/2609.28959) | Replaces the fixed gait clock with four gait phases, with touch sensors under the feet | Background |

## 5. Imitating human motion

| Paper | What it does | Link for the tutorial |
|---|---|---|
| Peng et al., 2018, DeepMimic | Follows a motion capture frame by frame, with a task reward; needs the phase of the reference; can hurt stability on a body unlike a human's | "Going further" |
| Peng et al., 2021 (ACM TOG), "AMP: Adversarial Motion Priors" — [eScholarship](https://escholarship.org/content/qt9rh2t6tt/qt9rh2t6tt.pdf?t=qx5y2k) | A discriminator judges whether the motion looks like the examples; reward = task + style; natural walks and runs | Later lesson: a more human walk |
| Escontrela, Peng et al., 2022, "Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions" — [PDF](https://xbpeng.github.io/projects/AMP_Locomotion/AMP_Locomotion_2022.pdf), [ar5iv](https://ar5iv.labs.arxiv.org/html/2203.15103) | AMP instead of a hand-made reward for legged walking | Lesson 02: the alternative to the many terms of our reward |
| "HumanMimic: Learning Natural Locomotion and Transitions for Humanoid Robot via Wasserstein Adversarial Imitation" — [arXiv 2309.14225](https://arxiv.org/html/2309.14225v4) | Wasserstein variant of AMP on a full-size humanoid; smooth changes of gait when the speed command changes | Later lesson |
| "Natural Humanoid Robot Locomotion with Generative Motion Prior", 2025 — [arXiv 2503.09015](https://arxiv.org/abs/2503.09015) | Notes that adversarial training is unstable and its style reward hard to read; uses a generative prior instead | Later lesson |
| "Learning to Walk in Costume: Adversarial Motion Priors for Aesthetically Constrained Humanoids", 2025 — [arXiv 2509.05581](https://arxiv.org/abs/2509.05581) | (title only) AMP for a humanoid whose look limits its motion | Background |
| "DAMP: Humanoid Locomotion via Denoised Belief Learning and Adversarial Motion Priors", 2026 — [arXiv 2610.11505](https://arxiv.org/abs/2610.11505) | (excerpt only) Combined reward task + style with AMP | Background |
| "ADP: Adversarial Dynamics Priors for Physically Grounded Humanoid Locomotion", 2026 — [arXiv 2607.03454](https://arxiv.org/abs/2607.03454) | Kinematic priors do not regularize forces and contacts: adds a prior on the dynamics | Background |
| "Learning Roller-Skating Motions of Humanoid Robots Based on Adversarial Motion Priors", 2026 — [arXiv 2607.10815](https://arxiv.org/abs/2607.10815) | (title only) AMP for roller skating | Background |
| "Kinodynamic Motion Retargeting for Humanoid Locomotion via Multi-Contact Whole-Body Trajectory Optimization", 2026 — [arXiv 2603.09956](https://arxiv.org/abs/2603.09956) | (title only) Adapting human motion to the robot by optimization | Background |
| He et al., RSS 2025, "ASAP: Aligning Simulation and Real-World Physics for Learning Agile Humanoid Whole-Body Skills" — [arXiv 2502.01143](https://arxiv.org/abs/2502.01143), [code](https://github.com/LeCAR-Lab/ASAP) | Tracking of retargeted human motion in simulation, then a "delta action" model learned on real data corrects the simulator; agile skills on the G1 | "Going further" |
| Liao et al., 2025, "BeyondMimic: From Motion Tracking to Versatile Humanoid Control via Guided Diffusion" — [arXiv 2508.08241](https://arxiv.org/abs/2508.08241) | Tracking policies for jumping spins, sprints, cartwheels on a real humanoid, distilled into a diffusion controller guided by simple costs | "Going further" |
| "Fast Motion Retargeting Pipeline for Scalable Humanoid Robot Learning", 2026 — [arXiv 2610.28470](https://arxiv.org/abs/2610.28470) | (title only) | Background |
| "From Language to Locomotion: Retargeting-free Humanoid Control via Motion Latent Guidance", 2025 — [arXiv 2510.14952](https://arxiv.org/abs/2510.14952) | (title only) | Background |
| "BFM-Zero: A Promptable Behavioral Foundation Model for Humanoid Control Using Unsupervised Reinforcement Learning", 2025 — [arXiv 2511.04131](https://arxiv.org/abs/2511.04131) | One model for several behaviours of a real G1, motion tracking and recovery from pushes | Background |

## 6. From simulation to the real robot

| Paper | What it does | Link for the tutorial |
|---|---|---|
| Lee, Hwangbo, Wellhausen, Koltun, Hutter, Science Robotics 2020, "Learning quadrupedal locomotion over challenging terrain" — [arXiv 2010.11251](https://arxiv.org/abs/2010.11251) | Teacher and student: the teacher sees hidden information (terrain, contacts), the student imitates it with the sensors of the real robot only; adaptive terrain curriculum; ANYmal in mud, snow, water | "Going further" |
| Radosavovic et al., Science Robotics 2024, "Real-World Humanoid Locomotion with Reinforcement Learning" — [arXiv 2303.03381](https://arxiv.org/abs/2303.03381) | A causal transformer reads the history of observations and actions; trained on thousands of randomized environments (dynamics, terrain, delays), it walks outdoors on Digit zero-shot | "Going further" |
| Radosavovic et al., 2024, "Learning Humanoid Locomotion over Challenging Terrain" — [arXiv 2410.03654](https://arxiv.org/abs/2410.03654) | Sequence model pretrained on flat-ground walks, then fine-tuned with RL on uneven ground; Digit walks 4 miles of trails and steep streets | Later lesson on uneven ground |
| Li, Peng, Abbeel, Levine, Berseth, Sreenath, IJRR 2024, "Reinforcement Learning for Versatile, Dynamic, and Robust Bipedal Locomotion Control" — [arXiv 2401.16889](https://arxiv.org/abs/2401.16889) | Short and long histories of the robot; Cassie stands, walks, runs a 400 m and jumps; randomized tasks give robustness | Lesson 02: varied behaviours, as the gallery; later lesson on jumping |
| Berkeley Humanoid, 2024 — [PDF](https://hybrid-robotics.berkeley.edu/publications/Berkeley_Humanoid.pdf) | A low-cost mid-size humanoid with a small sim-to-real gap; a simple RL controller with light randomization, trained in Isaac Lab | Background |
| "Humanoid Parkour Learning", 2024 — [arXiv 2406.10759](https://arxiv.org/abs/2406.10759) | Parkour policy distilled and copied onto a Unitree H1 with a depth camera, zero-shot | Background |
| "PolySim: Bridging the Sim-to-Real Gap for Humanoid Control via Multi-Simulator Dynamics Randomization", 2025 — [arXiv 2510.01708](https://arxiv.org/abs/2510.01708) | Training in several simulators at once, deployed on a G1 without fine-tuning | Background |
| "Zero-Tracker: Enabling Zero-Shot Cross-Embodiment Humanoid Whole-Body Tracking via Dual-Space Jacobian Transformers", 2026 — [arXiv 2612.05294](https://arxiv.org/abs/2612.05294) | Trained only on other robots, a frozen policy runs a G1 at 50 Hz | Background |
| "FORGE: Feasible Online Reduced-Order Reference Generation and Whole-Body Execution for Agile Humanoid Locomotion", 2026 — [arXiv 2610.37974](https://arxiv.org/abs/2610.37974) | One policy for varied speed commands, without tuning on the hardware | Background |
| "Sim-to-Real Learning for Humanoid Box Loco-Manipulation", 2023 — [arXiv 2310.03191](https://arxiv.org/abs/2310.03191) | First learned controller carrying a box on a real humanoid (Digit) | Later lesson on the arm that grasps |
| "Kinematics-Aware Multi-Policy Reinforcement Learning for Force-Capable Humanoid Loco-Manipulation", 2025 — [arXiv 2511.21169](https://arxiv.org/abs/2511.21169) | (title only) | Later lesson on the arm |
| "SteadyTray: Learning Object Balancing Tasks in Humanoid Tray Transport via Residual Reinforcement Learning", 2026 — [arXiv 2603.10306](https://arxiv.org/abs/2603.10306) | (title only) | Background |
| "DexIC: Dexterous Humanoid Agile Object Interaction Control and Skill Composition via World Models", 2026 — [arXiv 2612.01123](https://arxiv.org/abs/2612.01123) | (title only) | Background |
| Tan et al., 2018, "Sim-to-Real: Learning Agile Locomotion For Quadruped Robots" — [arXiv 1804.10332](https://arxiv.org/abs/1804.10332) | (title only) Randomization of the physics to transfer a quadruped walk to the real robot | Background |
| "Sim-to-Real Transfer for Mobile Robots with Reinforcement Learning: from NVIDIA Isaac Sim to Gazebo and Real ROS 2 Robots", 2025 — [arXiv 2501.02902](https://arxiv.org/abs/2501.02902) | (title only) Wheeled robots, not legged | Out of scope |

## 7. Reviews

| Paper | What it does |
|---|---|
| "Humanoid Locomotion and Manipulation: Current Progress and Challenges in Control, Planning, and Learning", 2025 — [arXiv 2501.02116](https://arxiv.org/html/2501.02116v1) | Model-based planning and control, then learning (RL, imitation); training in simulation and transfer is now the main method. The best starting point |
| "Reinforcement Learning For Quadrupedal Locomotion: Current Advancements And Future Perspectives", 2024 — [arXiv 2410.10438](https://arxiv.org/abs/2410.10438) | Review for quadrupeds; credits Lee 2020 with the first teacher-student walk |
| "Recent Approaches for Perceptive Legged Locomotion", 2022 — [arXiv 2209.10118](https://arxiv.org/abs/2209.10118) | (title only) Review of walking with perception |

## Not found in this search

DeepLoco (Peng et al., 2017) and the original DeepMimic page did not come up; a search by title is needed before citing them.
