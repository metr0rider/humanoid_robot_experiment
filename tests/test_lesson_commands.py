"""The commands given to the reader never write into the reference files of a lesson.

Nor do they use a file outside the lesson (D-009): a lesson uses only the files
of its own folder, and without --out the scripts write their results next to
the weights they read, so weights taken elsewhere would also receive outputs.

rules.md: "A command given in a lesson page never writes into the reference
files of the lesson (results/, policies/, policy.npz) […]: its output goes into
checkpoints/". A reader who runs such a command with other versions of
matplotlib or Pillow would change the pictures of a frozen lesson without
knowing it. The commands are read in the page of each lesson (README.md) and in
the messages of its scripts (*.py), which also give commands to type. Lesson 00
is left out: it was published before the rule, and its scripts write into its
results/, as its page says (the exception of rules.md, decided by Antoine on
2026-12-31).

Each lesson is checked alone, never against another one: a new lesson changes
nothing for the earlier, frozen ones. As in test_lessons_structure.py, the check
is a function that returns the problems found, tried on the real lessons and on
bad samples.
"""

import re
from pathlib import Path

import pytest

from test_lessons_structure import LESSONS, lesson_folders

EXCEPTIONS = {"00-mujoco-warp-pytorch-basics"}  # rules.md, the exception of lesson 00
REFERENCE = ("results/", "policies/", "policy.npz")
# A command: "python <script>.py" and its options, up to the end of the code, the
# line or the string that holds it. A "\" at the end of a line goes on with the next one.
COMMAND = re.compile(r"python3? [\w./-]+\.py(?:\\\n|[^`\n\"'])*")


def commands(text: str) -> list[str]:
    """Every command "python <script>.py …" written in a text, on one line each."""
    return [" ".join(found.replace("\\\n", " ").split()) for found in COMMAND.findall(text)]


def option(command: str, name: str) -> str | None:
    """The value of an option of a command ("--out x.png" → "x.png"), or None; "./x" is "x"."""
    found = re.search(rf"(?:^| ){name}[ =](\S+)", command)
    return found.group(1).removeprefix("./") if found else None


def outside_the_lesson(command: str) -> str | None:
    """A path of the command that leaves the folder of the lesson ("../…" or "/…"), or None."""
    for word in command.split()[2:]:  # after "python <script>.py"
        path = word.split("=", 1)[-1]  # --weights=x as --weights x
        if path.startswith(("../", "/")) or "/../" in path:
            return path
    return None


def writes_into_reference(command: str) -> str | None:
    """Why the command writes into a reference file, or None if it does not."""
    out = option(command, "--out")
    if out is not None:
        return f"--out {out}" if out.startswith(REFERENCE) else None
    log = option(command, "--log")
    if "plot.py" in command and log is not None and log.startswith(REFERENCE):
        # plot.py draws the picture next to the log it reads, without --out.
        return f"--log {log} without --out"
    return None


def command_problems(name: str, files: dict[str, str]) -> list[str]:
    """The commands of a lesson (its files: name → text) that write into its reference files."""
    problems = []
    for file, text in files.items():
        for command in commands(text):
            reason = writes_into_reference(command)
            if reason:
                problems.append(f"{name}/{file}: `{command}` writes into a reference file ({reason})")
            elsewhere = outside_the_lesson(command)
            if elsewhere:
                problems.append(f"{name}/{file}: `{command}` uses a file outside its lesson ({elsewhere})")
    return problems


def lesson_files(lesson: Path) -> dict[str, str]:
    """The page and the scripts of a lesson, where its commands are written."""
    files = {"README.md": (lesson / "README.md").read_text(encoding="utf-8")}
    for script in sorted(lesson.glob("*.py")):
        files[script.name] = script.read_text(encoding="utf-8")
    return files


def test_the_lessons_give_no_command_that_writes_into_their_reference_files():
    problems = []
    for lesson in lesson_folders(LESSONS):
        if lesson.name not in EXCEPTIONS:
            problems += command_problems(lesson.name, lesson_files(lesson))
    assert not problems, "\n".join(problems)


def test_the_check_reads_the_lessons():
    # Without lessons, or without commands in them, the test above would pass for nothing.
    checked = [lesson for lesson in lesson_folders(LESSONS) if lesson.name not in EXCEPTIONS]
    assert checked and all(commands((lesson / "README.md").read_text(encoding="utf-8")) for lesson in checked)
    assert LESSONS.is_dir()


@pytest.mark.parametrize("text, reason", [
    ("`python make_gif.py --weights policy.npz --out results/swing_up.gif`", "--out results/swing_up.gif"),
    ("```bash\npython draw_angles.py --out results/angles.png\n```", "--out results/angles.png"),
    ("`python plot.py --log results/walk.csv`", "--log results/walk.csv without --out"),
    ('sys.exit("or draw it: python plot.py --log results/training.csv")', "--log results/training.csv"),
    ("```bash\npython biped.py train --preset walk \\\n    --out policies/walk.npz\n```", "--out policies/walk.npz"),
    ("`python pendulum.py train --out policy.npz`", "--out policy.npz"),
    ("`python3 plot.py --out=results/x.png`", "--out results/x.png"),
    ("`python plot.py --out ./results/x.png`", "--out results/x.png"),
    ("`python make_gif.py --weights ../../documentation/glide/seed1.npz`", "outside its lesson (../../documentation"),
    ("`python evaluate.py --weights=/home/me/walk.npz`", "outside its lesson (/home/me/walk.npz)"),
    ("`python plot.py --log results/../../02-biped-walking/walk.csv --out checkpoints/x.png`", "outside its lesson"),
])
def test_a_command_that_writes_into_a_reference_file_is_reported(text, reason):
    problems = command_problems("01-sample", {"README.md": text})
    assert len(problems) == 1 and reason in problems[0], problems


@pytest.mark.parametrize("text", [
    "`python make_gif.py --weights policy.npz --out checkpoints/swing_up.gif`",
    "`python plot.py --log results/walk.csv --out checkpoints/walk.training.png`",
    "`python evaluate.py --weights policies/walk.npz --behaviour walk`",  # reads policies/, writes nothing there
    "`python plot.py`",
    "The picture of this page is `results/training.png`.",
])
def test_a_command_that_writes_elsewhere_is_accepted(text):
    assert command_problems("01-sample", {"README.md": text}) == []
