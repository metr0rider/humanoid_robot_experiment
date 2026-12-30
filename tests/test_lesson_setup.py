"""Tests of the section *Setup* of every lesson.

The section says whether the lesson runs in the same environment as other
lessons, and gives the commands to set it up. Two things can become false
without anyone noticing:
- "the same environment as lesson 01": true only while both lessons ask for
  the same packages at the same versions in their requirements-jetson.txt
  (their comments may differ);
- the commands: they repeat those of INSTALL.md (the virtual environment,
  PyTorch from its own index), and must install the requirements of their own
  lesson.
As in test_lessons_structure.py, the checks are functions that return the
problems found, tried on the real lessons and on bad samples.
"""

import re
from pathlib import Path

from test_lessons_structure import DIRECT_FILE, LESSONS, ROOT, lesson_folders, read_pins

INSTALL = ROOT / "INSTALL.md"
SETUP = "Setup"
SAME = re.compile(r"\*\*The same environment as lessons? (\d\d(?:(?:, | and )\d\d)*)\*\*")
OWN = "**Its own environment**"
CHECK = "python check_setup.py"


def section(text: str, heading: str) -> str:
    """The text of one level-2 section, from its heading to the next one ('' if it is missing)."""
    match = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, flags=re.MULTILINE | re.DOTALL)
    return match.group(1) if match else ""


def code_lines(text: str) -> list[str]:
    """The lines of the code blocks of a Markdown text, without their comments."""
    lines, in_code = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif in_code:
            line = re.sub(r"(^|\s)#.*", "", line).strip()
            if line:
                lines.append(line)
    return lines


def install_commands(install: str) -> list[str]:
    """The commands of INSTALL.md that make the environment: steps 3 and 4, without git clone, cd and the checks."""
    commands = []
    for step in ("3", "4"):
        heading = next(line[3:] for line in install.splitlines() if line.startswith(f"## {step}. "))
        commands += [line for line in code_lines(section(install, heading))
                     if not line.startswith(("git ", "cd ", "sudo ", "pip list"))]
    return commands


def same_environment(lesson: Path, lessons: Path) -> list[str]:
    """The numbers of the other lessons whose requirements ask for the same packages, at the same versions."""
    pins = read_pins(lesson / DIRECT_FILE)[0]
    return [other.name[:2] for other in lesson_folders(lessons)
            if other != lesson and (other / DIRECT_FILE).is_file() and read_pins(other / DIRECT_FILE)[0] == pins]


def setup_problems(lesson: Path, lessons: Path, install: str) -> list[str]:
    """What is false or missing in the section *Setup* of one lesson (empty list: all good)."""
    text = section((lesson / "README.md").read_text(), SETUP)
    if not text:
        return [f"{lesson.name}: the section '## {SETUP}' is missing"]
    problems = []
    same = same_environment(lesson, lessons)
    said = SAME.search(text)
    if said:
        named = re.findall(r"\d\d", said.group(1))
        if named != same:
            expected = f"the same environment as {', '.join(same)}" if same else OWN
            problems.append(f"{lesson.name}: '{SETUP}' names lessons {', '.join(named)}, "
                            f"but the same requirements are those of: {expected}")
    elif OWN in text:
        if same:
            problems.append(f"{lesson.name}: '{SETUP}' says its own environment, "
                            f"but lessons {', '.join(same)} ask for the same packages")
    else:
        problems.append(f"{lesson.name}: '{SETUP}' must say '**The same environment as lessons …**' or '{OWN}'")
    commands = code_lines(text)
    for command in install_commands(install):
        if command not in commands:
            problems.append(f"{lesson.name}: '{SETUP}' lacks the command of INSTALL.md: {command}")
    own = f"pip install -r lessons/{lesson.name}/{DIRECT_FILE}"
    if own not in commands:
        problems.append(f"{lesson.name}: '{SETUP}' must install its own packages: {own}")
    for command in commands:
        if command.startswith("pip install -r") and command != own:
            problems.append(f"{lesson.name}: '{SETUP}' installs another file: {command}")
    if CHECK not in commands:
        problems.append(f"{lesson.name}: '{SETUP}' must end with the check: {CHECK}")
    return problems


def test_every_lesson_says_how_to_set_up_its_environment():
    install = INSTALL.read_text()
    problems = [p for lesson in lesson_folders(LESSONS) for p in setup_problems(lesson, LESSONS, install)]
    assert not problems, "\n".join(problems)


def test_the_commands_of_install_are_found():
    commands = install_commands(INSTALL.read_text())
    assert any(c.startswith("python3 -m venv ") for c in commands)
    assert any(c.startswith("pip install --index-url ") and "torch==" in c for c in commands)


# --- Bad samples: the checks must catch them ------------------------------

INSTALL_SAMPLE = """## 3. Get the code

```bash
git clone https://example.org/repo.git
cd repo
python3 -m venv ~/venvs/humanoid
source ~/venvs/humanoid/bin/activate
```

## 4. Install PyTorch

```bash
pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
```

## 5. Other packages
"""


def setup_text(name: str, sentence: str, torch: str = "torch==2.15.0", extra: str = "") -> str:
    return f"""## Setup

{sentence}: the same packages.

```bash
python3 -m venv ~/venvs/humanoid
source ~/venvs/humanoid/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu132 {torch}
pip install -r lessons/{name}/requirements-jetson.txt   # the packages of the lesson
{extra}python check_setup.py
```

## Concepts
"""


def make_lessons(tmp_path: Path, versions: dict[str, str], sentences: dict[str, str], **options) -> Path:
    lessons = tmp_path / "lessons"
    for name, numpy in versions.items():
        folder = lessons / name
        folder.mkdir(parents=True)
        (folder / DIRECT_FILE).write_text(f"# comment of {name}\nnumpy=={numpy}\n")
        (folder / "README.md").write_text("# Lesson\n\n## Goal\n\nText.\n\n" + setup_text(name, sentences[name], **options))
    return lessons


def test_lessons_with_the_same_packages_say_so(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4", "02-c": "2.5.4"},
                           {"00-a": "**The same environment as lessons 01 and 02**",
                            "01-b": "**The same environment as lessons 00 and 02**",
                            "02-c": "**The same environment as lessons 00 and 01**"})
    assert [p for lesson in lesson_folders(lessons) for p in setup_problems(lesson, lessons, INSTALL_SAMPLE)] == []


def test_a_lesson_with_other_versions_says_its_own(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.6.0"},
                           {"00-a": OWN, "01-b": OWN})
    assert [p for lesson in lesson_folders(lessons) for p in setup_problems(lesson, lessons, INSTALL_SAMPLE)] == []


def test_naming_a_lesson_with_other_versions_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.6.0"},
                           {"00-a": "**The same environment as lesson 01**", "01-b": OWN})
    assert setup_problems(lessons / "00-a", lessons, INSTALL_SAMPLE) == [
        f"00-a: 'Setup' names lessons 01, but the same requirements are those of: {OWN}"]


def test_saying_its_own_when_another_lesson_is_the_same_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4"},
                           {"00-a": OWN, "01-b": "**The same environment as lesson 00**"})
    assert setup_problems(lessons / "00-a", lessons, INSTALL_SAMPLE) == [
        "00-a: 'Setup' says its own environment, but lessons 01 ask for the same packages"]


def test_a_command_unlike_install_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4"}, {"00-a": OWN}, torch="torch==2.14.0")
    assert setup_problems(lessons / "00-a", lessons, INSTALL_SAMPLE) == [
        "00-a: 'Setup' lacks the command of INSTALL.md: "
        "pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0"]


def test_installing_the_file_of_another_lesson_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4"}, {"00-a": OWN},
                           extra="pip install -r lessons/01-b/requirements-jetson.txt\n")
    assert setup_problems(lessons / "00-a", lessons, INSTALL_SAMPLE) == [
        "00-a: 'Setup' installs another file: pip install -r lessons/01-b/requirements-jetson.txt"]


def test_a_missing_section_or_sentence_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4"}, {"00-a": "Same as the others", "01-b": OWN})
    (lessons / "01-b" / "README.md").write_text("# Lesson\n\n## Goal\n\nText.\n")
    assert setup_problems(lessons / "00-a", lessons, INSTALL_SAMPLE) == [
        f"00-a: 'Setup' must say '**The same environment as lessons …**' or '{OWN}'"]
    assert setup_problems(lessons / "01-b", lessons, INSTALL_SAMPLE) == ["01-b: the section '## Setup' is missing"]
