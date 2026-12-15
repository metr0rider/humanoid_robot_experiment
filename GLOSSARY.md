# Glossary

The technical terms of the tutorial, for a reader who is new to them. Each lesson defines a term where it first uses it, then adds it here. The tutorial is tested on an NVIDIA Jetson; terms specific to it are marked *(Jetson only)*. Terms are sorted alphabetically; link to a term with its anchor; from a lesson, for example: `[jit](../../GLOSSARY.md#jit)`.

Format of an entry (checked by `tests/test_lessons_structure.py`): a `### Term` heading, a definition of one or two sentences, then a line `First used in: …`.

### CUDA

NVIDIA's platform for running general computations on its GPUs. JAX uses it, through a plugin, to run its computations on the GPU. On a Jetson it comes with JetPack; on a PC, with the NVIDIA driver and the CUDA libraries installed by JAX.

First used in: [`INSTALL.md`](INSTALL.md)

### EGL

An interface that lets a program draw with the GPU without any window or screen. MuJoCo uses it to render images of a simulation, also over SSH.

First used in: [`README.md`](README.md), step 2

### GPU

Graphics Processing Unit: a processor with thousands of small cores that run the same operation on many values at once. It is what makes thousands of simulations in parallel possible.

First used in: [`README.md`](README.md)

### JAX

A Python library for numerical computing, similar to NumPy, that can compile computations and run them on the GPU. MJX and the learning code of the tutorial are written with it.

First used in: [`README.md`](README.md)

### JetPack

*(Jetson only)* NVIDIA's software package for Jetson boards: the operating system, the GPU driver and CUDA. Its version decides which CUDA version is available. A PC has no JetPack: it uses the NVIDIA driver instead.

First used in: [`INSTALL.md`](INSTALL.md)

### jit

Short for "just-in-time compilation". In JAX, `jax.jit` turns a Python function into fast code for the GPU the first time it is called; later calls reuse that compiled code.

First used in: [`README.md`](README.md), step 2

### MJX

MuJoCo rewritten in JAX. It runs the same physics as MuJoCo, but on the GPU and for many copies of a model at once.

First used in: [`README.md`](README.md)

### MuJoCo

A physics engine, the program that computes how bodies, joints and motors of a robot move over time. "MuJoCo" stands for Multi-Joint dynamics with Contact.

First used in: [`README.md`](README.md)

### Offscreen rendering

Drawing an image of a simulation in memory instead of in a window on screen. The lessons use it to produce their images and GIFs.

First used in: [`README.md`](README.md), step 2

### Virtual environment

A private folder of Python packages for one project. It keeps the project's exact versions apart from the rest of the system, and can be deleted without breaking anything.

First used in: [`README.md`](README.md)

### vmap

Short for "vectorizing map". In JAX, `jax.vmap` turns a function written for one example into a function that handles a whole batch at once, in parallel.

First used in: [`README.md`](README.md), step 2
