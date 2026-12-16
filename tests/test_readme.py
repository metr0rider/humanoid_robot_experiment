"""Tests of the README, the front page of the tutorial (EF-01).

The README gives the table of contents of the lessons: a "## Lessons" section
with a table, one row per lesson, whose first cell is the lesson number. These
tests check that every lesson folder has its row, that every local link and
image of the README leads somewhere, and that every image has an alt text
(EQ-13). Links to websites are not checked here (that would need the network):
they are clicked by hand before a release.

As in test_lessons_structure.py, each check is a function that returns the
problems found (empty list: all good), so that it can be tried on the real
repository and on bad samples made in a temporary folder.
"""

import re
from pathlib import Path

from test_lessons_structure import lesson_folders, visible_lines

ROOT = Path(__file__).resolve().parent.parent
CONTENTS_HEADING = "## Lessons"
STATES = ("Available", "In progress", "Planned")
# A Markdown link [text](target) or image ![alt](target). The target stops at a
# space, so that a title after it ("…" in quotes) is left out.
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)[^)]*\)")


def links_of(text: str) -> list[tuple[bool, str, str]]:
    """The links of a Markdown text, outside code: (is an image, text, target)."""
    found = []
    for line in visible_lines(text):
        line = re.sub(r"`[^`]*`", "", line)  # `code` written in a sentence is not a link
        found += [(bang == "!", label, target) for bang, label, target in LINK.findall(line)]
    return found


def anchor_of(heading: str) -> str:
    """The anchor GitHub gives a heading: lowercase, punctuation removed, spaces as dashes."""
    heading = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return heading.replace(" ", "-")


def anchors_of(page: Path) -> set[str]:
    """Every anchor of a Markdown page; a repeated heading gets -1, -2… as on GitHub."""
    anchors, seen = set(), {}
    for line in visible_lines(page.read_text()):
        match = re.match(r"#{1,6} (.+)", line)
        if match:
            anchor = anchor_of(match.group(1))
            count = seen.get(anchor, 0)
            anchors.add(anchor if count == 0 else f"{anchor}-{count}")
            seen[anchor] = count + 1
    return anchors


def contents_rows(text: str) -> list[list[str]]:
    """The rows of the table of contents, each as its list of cells, header excluded."""
    lines = visible_lines(text)
    if CONTENTS_HEADING not in [line.strip() for line in lines]:
        return []
    start = [line.strip() for line in lines].index(CONTENTS_HEADING) + 1
    rows = []
    for line in lines[start:]:
        if line.startswith("## "):
            break  # the next section begins
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    # The first row is the header, the second the |---| line under it.
    return rows[2:]


def contents_problems(root: Path) -> list[str]:
    """What is wrong in the table of contents of root/README.md (empty list: all good)."""
    text = (root / "README.md").read_text()
    rows = contents_rows(text)
    if not rows:
        return [f"the README has no '{CONTENTS_HEADING}' section with a table of the lessons"]
    problems = []
    folders = {lesson.name[:2]: lesson.name for lesson in lesson_folders(root / "lessons")}
    numbers = [cells[0] for cells in rows]
    for number, name in folders.items():
        if number not in numbers:
            problems.append(f"lesson {name} is not in the contents of the README")
    for number in sorted(set(numbers)):
        if numbers.count(number) > 1:
            problems.append(f"row '{number}' is in the contents {numbers.count(number)} times")
    for cells in rows:
        number, state = cells[0], cells[-1]
        targets = [target for _, _, target in links_of(" ".join(cells))]
        if state not in STATES:
            problems.append(f"row '{number}': the state must be one of {', '.join(STATES)}, not '{state}'")
        if number in folders:
            page = f"lessons/{folders[number]}/README.md"
            if page not in targets:
                problems.append(f"row '{number}' has no link to {page}")
            if state == "Planned":
                problems.append(f"row '{number}' is Planned, but {folders[number]} exists")
        elif state == "Available":
            problems.append(f"row '{number}' is Available, but the lesson has no folder")
        elif targets:
            problems.append(f"row '{number}' has a link, but the lesson has no folder")
    return problems


def link_problems(root: Path) -> list[str]:
    """The local links and images of root/README.md that lead nowhere (empty list: all good)."""
    readme = root / "README.md"
    problems = []
    for _, _, target in links_of(readme.read_text()):
        if re.match(r"[a-z]+:", target):
            continue  # https:, mailto:…: a website, not a file of the repository
        path, _, anchor = target.partition("#")
        page = (root / path) if path else readme
        if not page.exists():
            problems.append(f"link to a missing file: {target}")
        elif anchor and page.suffix == ".md" and anchor not in anchors_of(page):
            problems.append(f"link to a missing heading: {target}")
    return problems


def image_problems(root: Path) -> list[str]:
    """The images of root/README.md without an alt text (empty list: all good)."""
    return [
        f"image without alt text: {target}"
        for is_image, label, target in links_of((root / "README.md").read_text())
        if is_image and not label.strip()
    ]


# --- The real README ------------------------------------------------------


def test_every_lesson_folder_is_in_the_contents():
    assert contents_problems(ROOT) == []


def test_readme_local_links_exist():
    assert link_problems(ROOT) == []


def test_readme_images_have_alt_text():
    assert image_problems(ROOT) == []


def test_readme_points_to_the_install_guide_and_the_check():
    targets = [target for _, _, target in links_of((ROOT / "README.md").read_text())]
    assert any(target.startswith("INSTALL.md") for target in targets)
    assert "check_setup.py" in targets


# --- Samples in a temporary folder ----------------------------------------

CONTENTS = """# Sample

## Lessons

| No. | Lesson | What you learn | State |
|---|---|---|---|
{rows}

## Next section
"""
ROW_00 = "| 00 | [Basics](lessons/00-basics/README.md) | A pendulum | Available |"
ROW_01 = "| 01 | Reinforcement learning | PPO by hand | Planned |"


def make_repo(root: Path, rows: list[str], lessons=("00-basics",), extra: str = "") -> Path:
    """A small repository: README.md with the given contents rows, and lesson folders."""
    for name in lessons:
        (root / "lessons" / name).mkdir(parents=True)
        (root / "lessons" / name / "README.md").write_text("# Lesson\n")
    (root / "lessons" / "_template").mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text(CONTENTS.format(rows="\n".join(rows)) + extra)
    return root


def test_a_good_readme_has_no_problem(tmp_path):
    make_repo(tmp_path, [ROW_00, ROW_01])
    assert contents_problems(tmp_path) == []
    assert link_problems(tmp_path) == []
    assert image_problems(tmp_path) == []


def test_a_planned_lesson_without_folder_is_accepted(tmp_path):
    make_repo(tmp_path, [ROW_00, ROW_01, "| Later | Harder robots | More | Planned |"])
    assert contents_problems(tmp_path) == []


def test_a_lesson_missing_from_the_contents_is_reported(tmp_path):
    make_repo(tmp_path, [ROW_00], lessons=("00-basics", "03-new-lesson"))
    assert contents_problems(tmp_path) == ["lesson 03-new-lesson is not in the contents of the README"]


def test_a_readme_without_contents_is_reported(tmp_path):
    make_repo(tmp_path, [ROW_00])
    (tmp_path / "README.md").write_text("# Sample\n\nNo table of contents.\n")
    assert contents_problems(tmp_path) == [
        "the README has no '## Lessons' section with a table of the lessons"
    ]


def test_an_available_lesson_without_link_is_reported(tmp_path):
    make_repo(tmp_path, ["| 00 | Basics | A pendulum | Available |"])
    assert contents_problems(tmp_path) == ["row '00' has no link to lessons/00-basics/README.md"]


def test_an_available_lesson_without_folder_is_reported(tmp_path):
    make_repo(tmp_path, [ROW_00, "| 01 | Reinforcement learning | PPO | Available |"])
    assert contents_problems(tmp_path) == ["row '01' is Available, but the lesson has no folder"]


def test_a_planned_lesson_with_a_link_is_reported(tmp_path):
    make_repo(tmp_path, [ROW_00, "| 01 | [RL](lessons/01-rl/README.md) | PPO | Planned |"])
    assert contents_problems(tmp_path) == ["row '01' has a link, but the lesson has no folder"]


def test_an_existing_lesson_marked_planned_is_reported(tmp_path):
    make_repo(tmp_path, [ROW_00.replace("Available", "Planned")])
    assert contents_problems(tmp_path) == ["row '00' is Planned, but 00-basics exists"]


def test_a_lesson_listed_twice_is_reported(tmp_path):
    make_repo(tmp_path, [ROW_00, ROW_00])
    assert contents_problems(tmp_path) == ["row '00' is in the contents 2 times"]


def test_an_unknown_state_is_reported(tmp_path):
    make_repo(tmp_path, [ROW_00, "| 01 | Reinforcement learning | PPO | Soon |"])
    assert contents_problems(tmp_path) == [
        "row '01': the state must be one of Available, In progress, Planned, not 'Soon'"
    ]


def test_a_link_to_a_missing_file_is_reported(tmp_path):
    make_repo(tmp_path, [ROW_00], extra="See [the guide](INSTALL.md).\n")
    assert link_problems(tmp_path) == ["link to a missing file: INSTALL.md"]


def test_a_link_to_a_missing_heading_is_reported(tmp_path):
    make_repo(tmp_path, [ROW_00], extra="See [it](GUIDE.md#7-troubleshooting) and [ok](GUIDE.md#1-system).\n")
    (tmp_path / "GUIDE.md").write_text("# Guide\n\n## 1. System\n\n## 7. Trouble shooting\n")
    assert link_problems(tmp_path) == ["link to a missing heading: GUIDE.md#7-troubleshooting"]


def test_a_link_inside_code_is_ignored(tmp_path):
    extra = "```markdown\n[x](missing.md)\n```\n\nWrite `[x](missing.md)` for a link.\n"
    make_repo(tmp_path, [ROW_00], extra=extra)
    assert link_problems(tmp_path) == []


def test_links_to_websites_are_not_checked(tmp_path):
    make_repo(tmp_path, [ROW_00], extra="[MuJoCo](https://mujoco.org) and [mail](mailto:a@b.c)\n")
    assert link_problems(tmp_path) == []


def test_an_image_without_alt_text_is_reported(tmp_path):
    make_repo(tmp_path, [ROW_00], extra="![](lessons/00-basics/README.md)\n![A pendulum](lessons/00-basics/README.md)\n")
    assert image_problems(tmp_path) == ["image without alt text: lessons/00-basics/README.md"]


def test_github_anchors():
    assert anchor_of("7. Troubleshooting") == "7-troubleshooting"
    assert anchor_of("Step 3 — Lesson 00: MuJoCo, MuJoCo Warp and PyTorch basics, on a pendulum") == (
        "step-3--lesson-00-mujoco-mujoco-warp-and-pytorch-basics-on-a-pendulum"
    )
