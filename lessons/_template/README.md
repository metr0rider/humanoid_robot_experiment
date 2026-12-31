# Lesson NN — Title

<!-- Template of a lesson. Copy this folder to lessons/NN-name/, then replace
every comment with the lesson's text. Sections marked "if it applies" can be
deleted; the five others are mandatory (checked by tests/test_lessons_structure.py).
Define each technical term where it first appears, and add it to GLOSSARY.md. -->

## Goal

<!-- What the reader will know or be able to do at the end, in two or three
sentences, and what they need to know before starting. -->

## Setup

<!-- Right after Goal. First, in bold, "The same environment as lessons NN and
NN" (every earlier lesson whose requirements-jetson.txt has the same packages
at the same versions; comments do not count; later ones may be named too, as
lesson 00 does; the earlier lessons are frozen and are not changed) or "Its
own environment". Its own environment goes in another folder than
~/venvs/humanoid, such as ~/venvs/humanoid-NN: in the same folder, its
pip install -r would change the versions of the other lessons. Then the
commands to set up the environment, as in lesson 00, with
"pip install -r lessons/NN-name/requirements-jetson.txt" and a link to
INSTALL.md for the explanations. tests/test_lesson_setup.py checks the
sentence and the pip install -r. -->

## Concepts

<!-- The new ideas of the lesson, explained for a beginner, one subsection
each, with short pieces of code from this folder. -->

## The robot

<!-- If it applies: the model simulated (bodies, joints, motors), with a link
to its MJCF file in this folder. -->

## The environment

<!-- If it applies: what the agent observes, what it controls, how it is
rewarded, when an episode ends. -->

## Training

<!-- If it applies: the command to run, the main settings, the seed, the
real duration on the Jetson, and how to use the provided policy instead. -->

## Results

<!-- Numbers, curves and GIFs from real runs only, each with its command and
seed, and an alt text for each image. Write the important results as text too.
The versions are those of requirements-jetson.txt; also make
requirements-jetson-lock.txt in the tested environment (lessons/README.md).
A fix made after publication is reported at the end of this section, under
"Changes since the first version". -->

## What went wrong

<!-- If it applies: the attempts that failed, what they showed, and what was
changed. -->

## Going further

<!-- Ideas to try, links to read, and what the next lesson brings. -->

## References

<!-- If it applies: the papers a method of the lesson comes from, one line
each: authors, year, title, link, and what the paper brings to the lesson.
For arXiv, give its number and the version read, such as v2, printed in the
left margin of the first page; for another paper, give its journal or
conference.
Each number or claim taken from a paper is checked in the full paper, not in
its abstract. Papers to read further go in "Going further", not here. -->
