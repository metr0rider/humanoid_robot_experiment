# Lesson 01 — Introduction to reinforcement learning, on a motorized pendulum

**This lesson is being written.** Its code is ready, its explanations come later. To start the tutorial, read [lesson 00](../00-mujoco-warp-pytorch-basics/README.md).

## Goal

Understand how a robot learns by trial and error. Here the robot is a pendulum with a motor. It hangs down at the start, and must swing up and stay upright. Nobody tells it how: it tries, receives a score, and improves.

## Concepts

Being written.

## The robot

The pendulum of lesson 00, with a motor at its pivot: [`motorized_pendulum.xml`](motorized_pendulum.xml). The motor is too weak to lift the ball in one go. The pendulum has to swing back and forth first, like a child on a swing.

## Results

Nobody showed this movement to the pendulum: it found it by itself. One thing helped: during the training, it starts from any position, sometimes already close to the top, so it meets every situation from the beginning. The results below are measured from the bottom only.

![Animation of the trained pendulum: hanging at first, it swings left and right, higher each time, then stops upright and stays there](results/swing_up.gif)

With the weights given in this folder, the pendulum gets upright and stays there in 10 episodes out of 10, then in 100 others out of 100. It needs 3.7 seconds on average, and 5.0 seconds at most ([all the figures](results/evaluation.txt)). The training took 101 seconds on an NVIDIA Jetson AGX Thor.

To try it, once the [installation](../../INSTALL.md) is done, from this folder:

```bash
python pendulum.py render    # watch the trained pendulum in a window
python pendulum.py train     # train it again yourself
python evaluate.py           # measure the result
python pendulum.py -h        # all the options
```

## Going further

Being written.
