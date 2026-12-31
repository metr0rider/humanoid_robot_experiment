"""Tests of the rules every lesson and the glossary follow.

RM-01: every lesson has the mandatory sections, *Setup* right after *Goal*
(revised on 2026-12-30); *References* is one of the optional sections (D-049). D-009: every
lesson folder is named NN-name. D-020: every lesson has its own pytest.ini. D-011, EQ-03: every
lesson lists its exact package versions. RM-06: GLOSSARY.md has one well-formed
entry per term, sorted.
The checks are functions that return the problems found, so that they can be
tried on the real files and on bad samples made in a temporary folder.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LESSONS = ROOT / "lessons"
GLOSSARY = ROOT / "GLOSSARY.md"

MANDATORY_SECTIONS = ["Goal", "Setup", "Concepts", "Results", "Going further"]
OPTIONAL_SECTIONS = ["The robot", "The environment", "Training", "What went wrong", "References"]
LESSON_NAME = re.compile(r"\d\d-[a-z0-9]+(-[a-z0-9]+)*")
FIRST_USED = "First used in: "
# The packages a lesson asks for, and every package of the environment it was
# tested in (the first ones and all those pip added for them).
DIRECT_FILE = "requirements-jetson.txt"
LOCK_FILE = "requirements-jetson-lock.txt"
# setuptools before this version has known vulnerabilities (GHSA-xmj3-9gf7-h52w
# is fixed in 84.1.0). torch brings an older one from PyTorch's index.
SAFE_SETUPTOOLS = "84.1.0"
# One package with one exact version: name==1.2.3 (name[option]==1.2.3 too).
PINNED = re.compile(r"([A-Za-z0-9][\w.-]*)(?:\[[\w,-]+\])?==([\w.+!-]+)")


def visible_lines(text: str) -> list[str]:
    """The lines of a Markdown text, without code blocks and <!-- comments -->.

    A heading written inside an example of code, or inside a comment of the
    template, is not a real section of the page.
    """
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    lines, in_code = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif not in_code:
            lines.append(line)
    return lines


def sections_of(readme: Path) -> list[str]:
    """The level-2 headings (## …) of a Markdown file."""
    return [line[3:].strip() for line in visible_lines(readme.read_text()) if line.startswith("## ")]


def lesson_problems(lesson: Path) -> list[str]:
    """What breaks the rules in one lesson folder (empty list: all good)."""
    problems = []
    if not LESSON_NAME.fullmatch(lesson.name):
        problems.append(f"{lesson.name}: folder name must be NN-name, for example 00-mujoco-warp-pytorch-basics")
    readme = lesson / "README.md"
    if not readme.is_file():
        return problems + [f"{lesson.name}: README.md is missing"]
    sections = sections_of(readme)
    for section in MANDATORY_SECTIONS:
        if section not in sections:
            problems.append(f"{lesson.name}: mandatory section '## {section}' is missing")
    # The reader sets up the environment before anything else (RM-01).
    if "Goal" in sections and "Setup" in sections and sections.index("Setup") != sections.index("Goal") + 1:
        problems.append(f"{lesson.name}: '## Setup' must come right after '## Goal'")
    if not (lesson / "pytest.ini").is_file():
        problems.append(f"{lesson.name}: pytest.ini is missing (copy it from lessons/_template/)")
    return problems


def lesson_folders(lessons: Path) -> list[Path]:
    """Every lesson folder; folders starting with '_' (the template) are not lessons."""
    return sorted(p for p in lessons.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))


def release(version: str) -> tuple[int, ...]:
    """The numbers of a version, to compare two of them: "84.2.1" gives (84, 2, 1)."""
    return tuple(int(number) for number in re.findall(r"\d+", version.split("+")[0]))


def read_pins(file: Path) -> tuple[dict[str, str], list[str]]:
    """The packages of a dependency file as {name: version}, and its problems.

    Names are compared as pip does: PyOpenGL and pyopengl, or typing_extensions
    and typing-extensions, are the same package.
    """
    pins, problems = {}, []
    name_of_file = f"{file.parent.name}/{file.name}"
    for number, line in enumerate(file.read_text().splitlines(), start=1):
        line = re.sub(r"(^|\s)#.*", "", line).strip()  # without its comment
        if not line:
            continue
        match = PINNED.fullmatch(line)
        if not match:
            problems.append(
                f"{name_of_file}, line {number}: '{line}' is not a package with an exact version (name==version)"
            )
            continue
        name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
        if name in pins:
            problems.append(f"{name_of_file}, line {number}: {name} is listed twice")
        pins[name] = match.group(2)
    if not pins:
        problems.append(f"{name_of_file}: no package is listed")
    return pins, problems


def dependency_problems(lesson: Path) -> list[str]:
    """What is wrong in the dependency files of one lesson (empty list: all good)."""
    missing = [name for name in (DIRECT_FILE, LOCK_FILE) if not (lesson / name).is_file()]
    problems = [f"{lesson.name}: {name} is missing" for name in missing]
    direct, lock = {}, {}
    if DIRECT_FILE not in missing:
        direct, found = read_pins(lesson / DIRECT_FILE)
        problems += found
        if "torch" in direct and "setuptools" not in direct:
            problems.append(f"{lesson.name}: {DIRECT_FILE} has torch but does not pin setuptools")
        elif "setuptools" in direct and release(direct["setuptools"]) < release(SAFE_SETUPTOOLS):
            problems.append(
                f"{lesson.name}: setuptools {direct['setuptools']} has known vulnerabilities, {SAFE_SETUPTOOLS} or later is needed"
            )
    if LOCK_FILE not in missing:
        lock, found = read_pins(lesson / LOCK_FILE)
        problems += found
    if direct and lock:
        if set(lock) <= set(direct):
            problems.append(
                f"{lesson.name}: {LOCK_FILE} adds no package to {DIRECT_FILE}: it must list the whole environment"
            )
        for name, version in direct.items():
            if name not in lock:
                problems.append(f"{lesson.name}: {name} is not in {LOCK_FILE}")
            # 2.15.0+cu132 is version 2.15.0, built for CUDA 13.2.
            elif lock[name].split("+")[0] != version.split("+")[0]:
                problems.append(f"{lesson.name}: {name} is {version} in {DIRECT_FILE} but {lock[name]} in {LOCK_FILE}")
    return problems


def glossary_problems(text: str) -> list[str]:
    """What breaks the glossary format (empty list: all good)."""
    problems = []
    parts = re.split(r"^### ", "\n".join(visible_lines(text)), flags=re.MULTILINE)
    entries = parts[1:]
    if not entries:
        return ["the glossary has no entry (### Term)"]
    terms = []
    for entry in entries:
        term, _, body = entry.partition("\n")
        term = term.strip()
        terms.append(term)
        # The entry ends at the next heading of any level (for example "## …").
        body = re.split(r"^#", body, maxsplit=1, flags=re.MULTILINE)[0]
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        definition = [line for line in lines if not line.startswith(FIRST_USED)]
        if not definition:
            problems.append(f"'{term}': the definition is missing")
        if not any(line.startswith(FIRST_USED) and len(line) > len(FIRST_USED) for line in lines):
            problems.append(f"'{term}': the line '{FIRST_USED}…' is missing")
    expected = sorted(terms, key=str.lower)
    if terms != expected:
        problems.append(f"terms are not in alphabetical order: expected {expected}")
    duplicates = {term for term in terms if [t.lower() for t in terms].count(term.lower()) > 1}
    if duplicates:
        problems.append(f"terms listed twice: {sorted(duplicates)}")
    return problems


# --- The real files -------------------------------------------------------


def test_template_has_every_section():
    sections = sections_of(LESSONS / "_template" / "README.md")
    assert sorted(sections) == sorted(MANDATORY_SECTIONS + OPTIONAL_SECTIONS)
    assert lesson_problems(LESSONS / "_template") == [
        "_template: folder name must be NN-name, for example 00-mujoco-warp-pytorch-basics"
    ]  # only its name differs from a real lesson


def test_template_is_kept_by_git():
    # The template must be committed: a rule of .gitignore once hid it.
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git clone")
    ignored = [
        str(path.relative_to(ROOT))
        for path in (LESSONS / "_template").iterdir()
        if subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=ROOT).returncode == 0
    ]
    assert ignored == []


def test_every_lesson_follows_the_rules():
    # One test for all lessons, so that it also passes (with nothing to check)
    # before the first lesson exists; the message names each faulty lesson.
    problems = [problem for lesson in lesson_folders(LESSONS) for problem in lesson_problems(lesson)]
    assert problems == []


def test_every_lesson_has_correct_dependency_files():
    problems = [p for lesson in lesson_folders(LESSONS) for p in dependency_problems(lesson)]
    assert not problems, "\n".join(problems)


def test_glossary_is_well_formed_and_sorted():
    assert glossary_problems(GLOSSARY.read_text()) == []


# --- Bad samples: the checks must catch them ------------------------------


def make_lesson(lessons: Path, name: str, sections: list[str], extra: str = "") -> Path:
    lesson = lessons / name
    lesson.mkdir(parents=True)
    text = "# Lesson\n\n" + "".join(f"## {section}\n\nText.\n\n" for section in sections) + extra
    (lesson / "README.md").write_text(text)
    (lesson / "pytest.ini").write_text("[pytest]\n")
    return lesson


def test_a_good_lesson_has_no_problem(tmp_path):
    lesson = make_lesson(tmp_path, "00-good-lesson", MANDATORY_SECTIONS)
    assert lesson_problems(lesson) == []


def test_a_lesson_with_references_has_no_problem(tmp_path):
    lesson = make_lesson(tmp_path, "00-with-references", MANDATORY_SECTIONS + ["References"])
    assert lesson_problems(lesson) == []


def test_a_missing_section_is_reported_with_the_lesson_name(tmp_path):
    lesson = make_lesson(tmp_path, "01-no-results", ["Goal", "Setup", "Concepts", "Going further"])
    assert lesson_problems(lesson) == ["01-no-results: mandatory section '## Results' is missing"]


def test_a_lesson_without_setup_is_reported(tmp_path):
    lesson = make_lesson(tmp_path, "05-no-setup", ["Goal", "Concepts", "Results", "Going further"])
    assert lesson_problems(lesson) == ["05-no-setup: mandatory section '## Setup' is missing"]


def test_setup_away_from_goal_is_reported(tmp_path):
    sections = ["Goal", "Concepts", "Setup", "Results", "Going further"]
    lesson = make_lesson(tmp_path, "06-setup-late", sections)
    assert lesson_problems(lesson) == ["06-setup-late: '## Setup' must come right after '## Goal'"]


def test_a_badly_named_folder_is_reported(tmp_path):
    lesson = make_lesson(tmp_path, "lesson-two", MANDATORY_SECTIONS)
    assert lesson_problems(lesson) == [
        "lesson-two: folder name must be NN-name, for example 00-mujoco-warp-pytorch-basics"
    ]


def test_a_lesson_without_readme_is_reported(tmp_path):
    (tmp_path / "02-empty").mkdir()
    assert lesson_problems(tmp_path / "02-empty") == ["02-empty: README.md is missing"]


def test_a_lesson_without_pytest_settings_is_reported(tmp_path):
    lesson = make_lesson(tmp_path, "03-no-settings", MANDATORY_SECTIONS)
    (lesson / "pytest.ini").unlink()
    assert lesson_problems(lesson) == [
        "03-no-settings: pytest.ini is missing (copy it from lessons/_template/)"
    ]


def test_a_section_only_in_code_or_comment_does_not_count(tmp_path):
    hidden = "```markdown\n## Results\n```\n\n<!--\n## Results\n-->\n"
    lesson = make_lesson(tmp_path, "04-hidden", ["Goal", "Setup", "Concepts", "Going further"], hidden)
    assert lesson_problems(lesson) == ["04-hidden: mandatory section '## Results' is missing"]


def test_the_template_folder_is_not_taken_for_a_lesson(tmp_path):
    (tmp_path / "_template").mkdir()
    make_lesson(tmp_path, "00-first", MANDATORY_SECTIONS)
    assert [p.name for p in lesson_folders(tmp_path)] == ["00-first"]


DIRECT = "# Install torch first.\ntorch==2.15.0\nPyOpenGL==3.1.10  # images\nsetuptools==84.2.1\n"
LOCK = "torch==2.15.0+cu132\npyopengl==3.1.10\nsetuptools==84.2.1\ntyping_extensions==4.16.0\n"


def make_dependencies(tmp_path: Path, direct: str = DIRECT, lock: str = LOCK) -> Path:
    """A lesson folder 00-first with the two dependency files."""
    lesson = tmp_path / "00-first"
    lesson.mkdir()
    (lesson / DIRECT_FILE).write_text(direct)
    (lesson / LOCK_FILE).write_text(lock)
    return lesson


def test_good_dependency_files_have_no_problem(tmp_path):
    assert dependency_problems(make_dependencies(tmp_path)) == []


def test_a_lesson_without_dependency_files_is_reported(tmp_path):
    (tmp_path / "00-first").mkdir()
    assert dependency_problems(tmp_path / "00-first") == [
        "00-first: requirements-jetson.txt is missing",
        "00-first: requirements-jetson-lock.txt is missing",
    ]


@pytest.mark.parametrize("line", ["numpy", "numpy>=2.5", "numpy==2.*", "--extra-index-url https://example.org"])
def test_a_package_not_pinned_is_reported(tmp_path, line):
    lesson = make_dependencies(tmp_path, lock=LOCK + line + "\n")
    assert dependency_problems(lesson) == [
        f"00-first/requirements-jetson-lock.txt, line 5: '{line}' is not a package with an exact version (name==version)"
    ]


def test_the_two_dependency_files_must_agree(tmp_path):
    lesson = make_dependencies(tmp_path, lock="torch==2.14.0+cu132\nsetuptools==84.2.1\nzipp==4.1.2\n")
    assert dependency_problems(lesson) == [
        "00-first: torch is 2.15.0 in requirements-jetson.txt but 2.14.0+cu132 in requirements-jetson-lock.txt",
        "00-first: pyopengl is not in requirements-jetson-lock.txt",
    ]


def test_torch_without_setuptools_is_reported(tmp_path):
    lesson = make_dependencies(tmp_path, direct=DIRECT.replace("setuptools==84.2.1\n", ""))
    assert dependency_problems(lesson) == [
        "00-first: requirements-jetson.txt has torch but does not pin setuptools"
    ]


def test_a_vulnerable_setuptools_is_reported(tmp_path):
    old = [text.replace("setuptools==84.2.1", "setuptools==78.1.0") for text in (DIRECT, LOCK)]
    assert dependency_problems(make_dependencies(tmp_path, *old)) == [
        "00-first: setuptools 78.1.0 has known vulnerabilities, 84.1.0 or later is needed"
    ]


def test_a_lock_file_copied_from_the_direct_one_is_reported(tmp_path):
    assert dependency_problems(make_dependencies(tmp_path, lock=DIRECT)) == [
        "00-first: requirements-jetson-lock.txt adds no package to requirements-jetson.txt: it must list the whole environment"
    ]


def test_a_package_listed_twice_is_reported(tmp_path):
    lesson = make_dependencies(tmp_path, lock=LOCK + "typing-extensions==4.0.0\n")
    assert dependency_problems(lesson) == [
        "00-first/requirements-jetson-lock.txt, line 5: typing-extensions is listed twice"
    ]


def test_empty_dependency_files_are_reported(tmp_path):
    assert dependency_problems(make_dependencies(tmp_path, direct="# later\n", lock="")) == [
        "00-first/requirements-jetson.txt: no package is listed",
        "00-first/requirements-jetson-lock.txt: no package is listed",
    ]


ENTRY = "### {term}\n\nA definition.\n\nFirst used in: lesson 00\n\n"


def test_glossary_order_ignores_case():
    text = ENTRY.format(term="JAX") + ENTRY.format(term="jit") + ENTRY.format(term="MJX")
    assert glossary_problems(text) == []


def test_glossary_out_of_order_is_reported():
    text = ENTRY.format(term="MJX") + ENTRY.format(term="JAX")
    assert glossary_problems(text) == ["terms are not in alphabetical order: expected ['JAX', 'MJX']"]


def test_glossary_entry_without_definition_or_first_use_is_reported():
    text = "### GPU\n\nFirst used in: lesson 00\n\n### JAX\n\nA library.\n\n"
    assert glossary_problems(text) == [
        "'GPU': the definition is missing",
        "'JAX': the line 'First used in: …' is missing",
    ]


def test_glossary_entry_ends_at_the_next_heading():
    text = "### GPU\n\n## Notes\n\nNot a definition.\n\nFirst used in: lesson 00\n"
    assert glossary_problems(text) == [
        "'GPU': the definition is missing",
        "'GPU': the line 'First used in: …' is missing",
    ]


def test_glossary_duplicate_term_is_reported():
    text = ENTRY.format(term="JAX") + ENTRY.format(term="jax")
    assert glossary_problems(text) == ["terms listed twice: ['JAX', 'jax']"]
