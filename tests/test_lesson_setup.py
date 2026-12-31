"""Tests of the section *Setup* of every lesson.

The section says whether the lesson runs in the same environment as other
lessons, and gives the commands to set it up. Two things are checked, because
they become false without anyone noticing when a version changes:
- "the same environment as lesson 01": true only while both lessons ask for
  the same packages at the same versions in their requirements-jetson.txt
  (their comments may differ); every earlier lesson with the same packages is
  named, a later one may be left out (the earlier lessons are frozen);
- the section installs the requirements of its own lesson, and of no other.
The other commands are not checked: the lesson copies them from INSTALL.md.
As in test_lessons_structure.py, the checks are functions that return the
problems found, tried on the real lessons and on bad samples.
"""

import re
from pathlib import Path

from test_lessons_structure import DIRECT_FILE, LESSONS, lesson_folders, read_pins

SETUP = "Setup"
SAME = re.compile(r"\*\*The same environment as lessons? (\d\d(?:(?:, | and )\d\d)*)\*\*")
OWN = "**Its own environment**"


def section(text: str, heading: str) -> str:
    """The text of one level-2 section, from its heading to the next one ('' if it is missing).

    As in test_lessons_structure.py, <!-- comments --> are left out, and a line
    "## …" inside a code block is code, not a heading.
    """
    lines, inside, in_code = [], False, False
    for line in re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif not in_code and line.startswith("## "):
            if inside:
                break
            inside = line[3:].strip() == heading
            continue
        if inside:
            lines.append(line)
    return "\n".join(lines)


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


def requirements(lesson: Path) -> dict[str, str] | None:
    """The packages of a lesson as {name: version}, or None without its file."""
    file = lesson / DIRECT_FILE
    return read_pins(file)[0] if file.is_file() else None


def same_environment(lesson: Path, lessons: Path) -> list[str]:
    """The numbers of the other lessons whose requirements ask for the same packages, at the same versions."""
    pins = requirements(lesson)
    return [other.name[:2] for other in lesson_folders(lessons)
            if other != lesson and pins is not None and requirements(other) == pins]


def setup_problems(lesson: Path, lessons: Path) -> list[str]:
    """What is false or missing in the section *Setup* of one lesson (empty list: all good).

    Every lesson named must ask for the same packages, and every earlier lesson
    that does must be named. A later lesson need not be: lessons are frozen once
    published (RM-02), so a new lesson with the same packages names the earlier
    ones and changes none of them.
    """
    if not (lesson / "README.md").is_file():
        return [f"{lesson.name}: README.md is missing"]
    text = section((lesson / "README.md").read_text(), SETUP)
    if not text:
        return [f"{lesson.name}: the section '## {SETUP}' is missing"]
    problems = []
    said = SAME.search(text)
    if requirements(lesson) is None:
        problems.append(f"{lesson.name}: {DIRECT_FILE} is missing, the environment cannot be compared")
    elif said or OWN in text:
        same = same_environment(lesson, lessons)
        named = re.findall(r"\d\d", said.group(1)) if said else []
        problems += [f"{lesson.name}: '{SETUP}' names lesson {number}, whose packages are not the same"
                     for number in named if number not in same]
        earlier = [number for number in same if number < lesson.name[:2] and number not in named]
        if earlier and said:
            problems.append(f"{lesson.name}: '{SETUP}' must also name lessons {', '.join(earlier)}, "
                            "which ask for the same packages")
        elif earlier:
            problems.append(f"{lesson.name}: '{SETUP}' says its own environment, "
                            f"but lessons {', '.join(earlier)} ask for the same packages")
    else:
        problems.append(f"{lesson.name}: '{SETUP}' must say '**The same environment as lessons …**' or '{OWN}'")
    commands = code_lines(text)
    own = f"pip install -r lessons/{lesson.name}/{DIRECT_FILE}"
    if own not in commands:
        problems.append(f"{lesson.name}: '{SETUP}' must install its own packages: {own}")
    for command in commands:
        if command.startswith("pip install -r") and command != own:
            problems.append(f"{lesson.name}: '{SETUP}' installs another file: {command}")
    return problems


def test_every_lesson_says_how_to_set_up_its_environment():
    problems = [p for lesson in lesson_folders(LESSONS) for p in setup_problems(lesson, LESSONS)]
    assert not problems, "\n".join(problems)


# --- Bad samples: the checks must catch them ------------------------------


def setup_text(name: str, sentence: str, extra: str = "") -> str:
    return f"""## Setup

{sentence}: the same packages.

```bash
python3 -m venv ~/venvs/humanoid
source ~/venvs/humanoid/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
pip install -r lessons/{name}/requirements-jetson.txt   # the packages of the lesson
{extra}python check_setup.py
```

## Concepts
"""


def make_lessons(tmp_path: Path, versions: dict[str, str], sentences: dict[str, str], **options) -> Path:
    """Lessons with one package each, numpy at the version given."""
    lessons = tmp_path / "lessons"
    for name, numpy in versions.items():
        folder = lessons / name
        folder.mkdir(parents=True)
        (folder / DIRECT_FILE).write_text(f"# comment of {name}\nnumpy=={numpy}\n")
        (folder / "README.md").write_text(
            "# Lesson\n\n## Goal\n\nText.\n\n" + setup_text(name, sentences[name], **options))
    return lessons


def all_problems(lessons: Path) -> list[str]:
    return [p for lesson in lesson_folders(lessons) for p in setup_problems(lesson, lessons)]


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
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.6.0"}, {"00-a": OWN, "01-b": OWN})
    assert all_problems(lessons) == []


def test_naming_a_lesson_with_other_versions_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.6.0"},
                           {"00-a": "**The same environment as lesson 01**", "01-b": OWN})
    assert setup_problems(lessons / "00-a", lessons) == [
        "00-a: 'Setup' names lesson 01, whose packages are not the same"]


def test_saying_its_own_when_an_earlier_lesson_is_the_same_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4"},
                           {"00-a": "**The same environment as lesson 01**", "01-b": OWN})
    assert setup_problems(lessons / "01-b", lessons) == [
        "01-b: 'Setup' says its own environment, but lessons 00 ask for the same packages"]


def test_a_later_lesson_with_the_same_packages_changes_no_earlier_one(tmp_path):
    # Lessons 00 and 01 are frozen once published (RM-02): a lesson 02 with the
    # same packages names them, and they stay as they are.
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4", "02-c": "2.5.4"},
                           {"00-a": "**The same environment as lesson 01**",
                            "01-b": "**The same environment as lesson 00**",
                            "02-c": "**The same environment as lessons 00 and 01**"})
    assert all_problems(lessons) == []
    lessons = make_lessons(tmp_path / "own", {"00-a": "2.5.4", "01-b": "2.5.4"},
                           {"00-a": OWN, "01-b": "**The same environment as lesson 00**"})
    assert all_problems(lessons) == []


def test_forgetting_an_earlier_lesson_with_the_same_packages_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4", "02-c": "2.5.4"},
                           {"00-a": "**The same environment as lessons 01 and 02**",
                            "01-b": "**The same environment as lessons 00 and 02**",
                            "02-c": "**The same environment as lesson 01**"})
    assert setup_problems(lessons / "02-c", lessons) == [
        "02-c: 'Setup' must also name lessons 00, which ask for the same packages"]


def test_installing_the_file_of_another_lesson_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4"}, {"00-a": OWN},
                           extra="pip install -r lessons/01-b/requirements-jetson.txt\n")
    assert setup_problems(lessons / "00-a", lessons) == [
        "00-a: 'Setup' installs another file: pip install -r lessons/01-b/requirements-jetson.txt"]


def test_a_lesson_that_does_not_install_its_packages_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4"}, {"00-a": OWN})
    readme = lessons / "00-a" / "README.md"
    readme.write_text(readme.read_text().replace("pip install -r lessons/00-a/requirements-jetson.txt", ""))
    assert setup_problems(lessons / "00-a", lessons) == [
        "00-a: 'Setup' must install its own packages: pip install -r lessons/00-a/requirements-jetson.txt"]


def test_a_missing_section_or_sentence_is_reported(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4"}, {"00-a": "Same as the others", "01-b": OWN})
    (lessons / "01-b" / "README.md").write_text("# Lesson\n\n## Goal\n\nText.\n")
    assert setup_problems(lessons / "00-a", lessons) == [
        f"00-a: 'Setup' must say '**The same environment as lessons …**' or '{OWN}'"]
    assert setup_problems(lessons / "01-b", lessons) == ["01-b: the section '## Setup' is missing"]


def test_a_lesson_without_requirements_is_reported_not_a_crash(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4", "01-b": "2.5.4"},
                           {"00-a": "**The same environment as lesson 01**",
                            "01-b": "**The same environment as lesson 00**"})
    (lessons / "01-b" / DIRECT_FILE).unlink()
    assert setup_problems(lessons / "01-b", lessons) == [
        f"01-b: {DIRECT_FILE} is missing, the environment cannot be compared"]
    assert setup_problems(lessons / "00-a", lessons) == [
        "00-a: 'Setup' names lesson 01, whose packages are not the same"]


def test_a_lesson_without_readme_is_reported_not_a_crash(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4"}, {"00-a": OWN})
    (lessons / "00-a" / "README.md").unlink()
    assert setup_problems(lessons / "00-a", lessons) == ["00-a: README.md is missing"]


def test_a_heading_inside_the_code_does_not_end_the_section(tmp_path):
    # Inside a code block, "## …" is a line of code (here a comment), not a heading.
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4"}, {"00-a": OWN}, extra="## a note\n")
    assert setup_problems(lessons / "00-a", lessons) == []


def test_a_command_inside_an_html_comment_does_not_count(tmp_path):
    lessons = make_lessons(tmp_path, {"00-a": "2.5.4"}, {"00-a": OWN})
    readme = lessons / "00-a" / "README.md"
    hidden = "<!--\n```bash\npip install -r lessons/01-b/requirements-jetson.txt\n```\n-->\n\n## Concepts"
    readme.write_text(readme.read_text().replace("## Concepts", hidden))
    assert setup_problems(lessons / "00-a", lessons) == []
