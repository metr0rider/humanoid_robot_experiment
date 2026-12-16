"""Tests of the rules every lesson and the glossary follow.

RM-01: every lesson has the mandatory sections. D-009: every lesson folder is
named NN-name. D-020: every lesson has its own pytest.ini. RM-06: GLOSSARY.md
has one well-formed entry per term, sorted.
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

MANDATORY_SECTIONS = ["Goal", "Concepts", "Results", "Going further"]
OPTIONAL_SECTIONS = ["The robot", "The environment", "Training", "What went wrong"]
LESSON_NAME = re.compile(r"\d\d-[a-z0-9]+(-[a-z0-9]+)*")
FIRST_USED = "First used in: "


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
    if not (lesson / "pytest.ini").is_file():
        problems.append(f"{lesson.name}: pytest.ini is missing (copy it from lessons/_template/)")
    return problems


def lesson_folders(lessons: Path) -> list[Path]:
    """Every lesson folder; folders starting with '_' (the template) are not lessons."""
    return sorted(p for p in lessons.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))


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


def test_a_missing_section_is_reported_with_the_lesson_name(tmp_path):
    lesson = make_lesson(tmp_path, "01-no-results", ["Goal", "Concepts", "Going further"])
    assert lesson_problems(lesson) == ["01-no-results: mandatory section '## Results' is missing"]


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
    lesson = make_lesson(tmp_path, "04-hidden", ["Goal", "Concepts", "Going further"], hidden)
    assert lesson_problems(lesson) == ["04-hidden: mandatory section '## Results' is missing"]


def test_the_template_folder_is_not_taken_for_a_lesson(tmp_path):
    (tmp_path / "_template").mkdir()
    make_lesson(tmp_path, "00-first", MANDATORY_SECTIONS)
    assert [p.name for p in lesson_folders(tmp_path)] == ["00-first"]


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
