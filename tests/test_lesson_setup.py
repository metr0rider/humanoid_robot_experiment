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

import pytest

from test_lessons_structure import DIRECT_FILE, LESSONS, ROOT, lesson_folders, read_pins

INSTALL = ROOT / "INSTALL.md"
SETUP = "Setup"
SAME = re.compile(r"\*\*The same environment as lessons? (\d\d(?:(?:, | and )\d\d)*)\*\*")
OWN = "**Its own environment**"
CHECK = "python check_setup.py"
VENV = "python3 -m venv "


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
        heading = next((line[3:] for line in install.splitlines() if line.startswith(f"## {step}. ")), None)
        if heading is None:
            raise ValueError(f"INSTALL.md has no step '## {step}. …': the commands of the environment are not found")
        commands += [line for line in code_lines(section(install, heading))
                     if not line.startswith(("git ", "cd ", "sudo ", "pip list"))]
    return commands


def requirements(lesson: Path) -> dict[str, str] | None:
    """The packages of a lesson as {name: version}, or None without its file."""
    file = lesson / DIRECT_FILE
    return read_pins(file)[0] if file.is_file() else None


def same_environment(lesson: Path, lessons: Path) -> list[str]:
    """The numbers of the other lessons whose requirements ask for the same packages, at the same versions."""
    pins = requirements(lesson)
    return [other.name[:2] for other in lesson_folders(lessons)
            if other != lesson and pins is not None and requirements(other) == pins]


def venv_folder(commands: list[str]) -> str | None:
    """The folder of the virtual environment that the commands make (python3 -m venv <folder>)."""
    return next((c.removeprefix(VENV) for c in commands if c.startswith(VENV)), None)


def expected_commands(install: str, folder: str, torch: str | None) -> list[str]:
    """The commands of INSTALL.md, in their order, for the folder and the torch of one lesson.

    A lesson with its own environment makes it in its own folder, and takes the
    torch of its own requirements from PyTorch's index (lesson 03 may need
    another one); the others are copied as they are.
    """
    expected = []
    for command in install_commands(install):
        if command.startswith(VENV):
            command = VENV + folder
        elif command.startswith("source ") and command.endswith("/bin/activate"):
            command = f"source {folder}/bin/activate"
        elif torch and command.startswith("pip install --index-url ") and "torch==" in command:
            command = re.sub(r"torch==\S+", f"torch=={torch}", command)
        expected.append(command)
    return expected


def setup_problems(lesson: Path, lessons: Path, install: str) -> list[str]:
    """What is false or missing in the section *Setup* of one lesson (empty list: all good)."""
    text = section((lesson / "README.md").read_text(), SETUP)
    if not text:
        return [f"{lesson.name}: the section '## {SETUP}' is missing"]
    problems = []
    pins = requirements(lesson)
    if pins is None:
        problems.append(f"{lesson.name}: {DIRECT_FILE} is missing, the environment cannot be compared")
    same = same_environment(lesson, lessons)
    said = SAME.search(text)
    if pins is None:
        pass
    elif said:
        named = re.findall(r"\d\d", said.group(1))
        if sorted(named) != same:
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
    folder = venv_folder(commands)
    if folder is None:
        return problems + [f"{lesson.name}: '{SETUP}' must make a virtual environment: {VENV}<folder>"]
    # The same packages live in the same folder; other packages, in another one.
    for other in lesson_folders(lessons):
        other_folder = venv_folder(code_lines(section((other / "README.md").read_text(), SETUP))) \
            if other != lesson and (other / "README.md").is_file() else None
        if other_folder is None or pins is None or requirements(other) is None:
            continue  # nothing to compare: its own problems are reported for it
        if other.name[:2] in same and other_folder != folder:
            problems.append(f"{lesson.name}: '{SETUP}' makes its environment in {folder}, but lesson "
                            f"{other.name[:2]}, with the same packages, in {other_folder}")
        elif other.name[:2] not in same and other_folder == folder:
            problems.append(f"{lesson.name}: '{SETUP}' makes its environment in {folder}, "
                            f"as lesson {other.name[:2]}, whose packages differ")
    own = f"pip install -r lessons/{lesson.name}/{DIRECT_FILE}"
    in_order = expected_commands(install, folder, (pins or {}).get("torch")) + [own]
    for command in in_order[:-1]:
        if command not in commands:
            problems.append(f"{lesson.name}: '{SETUP}' lacks the command: {command}")
    if own not in commands:
        problems.append(f"{lesson.name}: '{SETUP}' must install its own packages: {own}")
    for command in commands:
        if command.startswith("pip install -r") and command != own:
            problems.append(f"{lesson.name}: '{SETUP}' installs another file: {command}")
    # PyTorch from its index before the packages of the lesson, or pip takes torch from PyPI.
    found = [command for command in in_order if command in commands]
    for before, after in zip(found, found[1:]):
        if commands.index(after) < commands.index(before):
            problems.append(f"{lesson.name}: '{SETUP}' gives '{after}' before '{before}'")
            break
    if not commands or commands[-1] != CHECK:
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


def setup_text(name: str, sentence: str, torch: str = "torch==2.15.0", extra: str = "",
               venv: str = "~/venvs/humanoid") -> str:
    return f"""## Setup

{sentence}: the same packages.

```bash
python3 -m venv {venv}
source {venv}/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu132 {torch}
pip install -r lessons/{name}/requirements-jetson.txt   # the packages of the lesson
{extra}python check_setup.py
```

## Concepts
"""


def make_lessons(tmp_path: Path, versions: dict[str, str], sentences: dict[str, str],
                 venvs: dict[str, str] | None = None, torches: dict[str, str] | None = None,
                 **options) -> Path:
    """Lessons with one package each (numpy at the version given), and torch too if asked."""
    lessons = tmp_path / "lessons"
    for name, numpy in versions.items():
        folder = lessons / name
        folder.mkdir(parents=True)
        requirements = f"# comment of {name}\nnumpy=={numpy}\n"
        if torches and name in torches:
            requirements += f"torch=={torches[name]}\n"
            options = {**options, "torch": f"torch=={torches[name]}"}
        (folder / DIRECT_FILE).write_text(requirements)
        venv = {"venv": venvs[name]} if venvs and name in venvs else {}
        (folder / "README.md").write_text(
            "# Lesson\n\n## Goal\n\nText.\n\n" + setup_text(name, sentences[name], **options, **venv))
    return lessons


def all_problems(lessons: Path) -> list[str]:
    return [p for lesson in lesson_folders(lessons) for p in setup_problems(lesson, lessons, INSTALL_SAMPLE)]


def test_lessons_with_the_same_packages_say_so(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4", "02-c": "2.5.4"},
                           {"00-a": "**The same environment as lessons 01 and 02**",
                            "01-b": "**The same environment as lessons 00 and 02**",
                            "02-c": "**The same environment as lessons 00 and 01**"})
    assert all_problems(lessons) == []


def test_the_lessons_named_may_come_in_any_order(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4", "02-c": "2.5.4"},
                           {"00-a": "**The same environment as lessons 02 and 01**",
                            "01-b": "**The same environment as lessons 00 and 02**",
                            "02-c": "**The same environment as lessons 00 and 01**"})
    assert all_problems(lessons) == []


def test_a_lesson_with_other_versions_says_its_own(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.6.0"}, {"00-a": OWN, "01-b": OWN},
                           venvs={"01-b": "~/venvs/humanoid-01"})
    assert all_problems(lessons) == []


def test_a_lesson_with_its_own_environment_and_torch_is_accepted(tmp_path):
    # Lesson 03 may need RSL-RL and another torch: its own folder, its own torch.
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4", "02-c": "2.6.0"},
                           {"00-a": "**The same environment as lesson 01**",
                            "01-b": "**The same environment as lesson 00**", "02-c": OWN},
                           venvs={"02-c": "~/venvs/humanoid-02"}, torches={"02-c": "2.16.0"})
    assert all_problems(lessons) == []


def test_its_own_environment_in_the_folder_of_another_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.6.0"}, {"00-a": OWN, "01-b": OWN})
    assert setup_problems(lessons / "01-b", lessons, INSTALL_SAMPLE) == [
        "01-b: 'Setup' makes its environment in ~/venvs/humanoid, as lesson 00, whose packages differ"]


def test_the_same_environment_in_another_folder_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4"},
                           {"00-a": "**The same environment as lesson 01**",
                            "01-b": "**The same environment as lesson 00**"},
                           venvs={"01-b": "~/venvs/other"})
    assert setup_problems(lessons / "01-b", lessons, INSTALL_SAMPLE) == [
        "01-b: 'Setup' makes its environment in ~/venvs/other, but lesson 00, with the same packages, "
        "in ~/venvs/humanoid"]


def test_naming_a_lesson_with_other_versions_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.6.0"},
                           {"00-a": "**The same environment as lesson 01**", "01-b": OWN},
                           venvs={"01-b": "~/venvs/humanoid-01"})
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
        "00-a: 'Setup' lacks the command: "
        "pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0"]


def test_a_torch_unlike_the_requirements_of_the_lesson_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4"}, {"00-a": OWN}, torches={"00-a": "2.16.0"})
    (lessons / "00-a" / "README.md").write_text(
        "# Lesson\n\n## Goal\n\nText.\n\n" + setup_text("00-a", OWN, torch="torch==2.15.0"))
    assert setup_problems(lessons / "00-a", lessons, INSTALL_SAMPLE) == [
        "00-a: 'Setup' lacks the command: "
        "pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.16.0"]


def test_a_lesson_without_a_virtual_environment_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4"}, {"00-a": OWN})
    readme = lessons / "00-a" / "README.md"
    readme.write_text(readme.read_text().replace("python3 -m venv ~/venvs/humanoid\n", ""))
    assert setup_problems(lessons / "00-a", lessons, INSTALL_SAMPLE) == [
        "00-a: 'Setup' must make a virtual environment: python3 -m venv <folder>"]


def test_the_packages_before_pytorch_are_reported(tmp_path):
    # pip install -r first would take torch from PyPI, maybe without CUDA.
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4"}, {"00-a": OWN})
    readme = lessons / "00-a" / "README.md"
    torch = "pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0\n"
    readme.write_text(readme.read_text().replace(torch, "").replace("python check_setup.py", torch + "python check_setup.py"))
    assert setup_problems(lessons / "00-a", lessons, INSTALL_SAMPLE) == [
        "00-a: 'Setup' gives 'pip install -r lessons/00-a/requirements-jetson.txt' before "
        "'pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0'"]


def test_a_check_that_is_not_last_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4"}, {"00-a": OWN})
    readme = lessons / "00-a" / "README.md"
    readme.write_text(readme.read_text().replace("python check_setup.py\n", "python check_setup.py\npython lesson.py\n"))
    assert setup_problems(lessons / "00-a", lessons, INSTALL_SAMPLE) == [
        "00-a: 'Setup' must end with the check: python check_setup.py"]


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


def test_a_lesson_without_requirements_is_reported_not_a_crash(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4"},
                           {"00-a": "**The same environment as lesson 01**",
                            "01-b": "**The same environment as lesson 00**"})
    (lessons / "01-b" / DIRECT_FILE).unlink()
    assert setup_problems(lessons / "01-b", lessons, INSTALL_SAMPLE) == [
        f"01-b: {DIRECT_FILE} is missing, the environment cannot be compared"]
    assert setup_problems(lessons / "00-a", lessons, INSTALL_SAMPLE) == [
        f"00-a: 'Setup' names lessons 01, but the same requirements are those of: {OWN}"]


def test_an_install_guide_without_its_step_gives_a_clear_message():
    with pytest.raises(ValueError, match=r"INSTALL.md has no step '## 4\. …'"):
        install_commands(INSTALL_SAMPLE.replace("## 4. Install PyTorch", "## Install PyTorch"))
