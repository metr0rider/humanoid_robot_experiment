"""The pieces of code shown in README.md are those of the files of this folder.

A Python block of the page that starts with the line "# From <file>:", or an
XML block that starts with "<!-- From <file>: -->", is a piece copied from
that file of the lesson. Each of its lines must be found in
the file, in the same order, one after the other; the piece may be less
indented than in the file (a method shown alone). A line "..." alone marks
lines left out: the parts before and after it are looked for one after the
other. So a later fix of the code cannot leave the text behind.
"""

import re
from pathlib import Path

LESSON = Path(__file__).resolve().parent.parent
# The first line of a copied piece: Python, then XML.
FROM = re.compile(r"# From (\S+):|<!-- From (\S+): -->")
LANGUAGES = ("```python", "```xml")
LEFT_OUT = "..."


def code_blocks(text: str) -> list[list[str]]:
    """The lines of each ```python and ```xml block of a Markdown text."""
    blocks, block = [], None
    for line in text.splitlines():
        if block is None and line.strip() in LANGUAGES:
            block = []
        elif block is not None and line.strip() == "```":
            blocks.append(block)
            block = None
        elif block is not None:
            block.append(line)
    return blocks


def find_part(part: list[str], lines: list[str], start: int) -> int | None:
    """Where the part begins in the lines, from `start` on, with the same extra indent for all; or None.

    The part may itself be indented: after a "...", a method keeps its place
    inside its class.
    """
    own = len(part[0]) - len(part[0].lstrip())
    for first in range(start, len(lines) - len(part) + 1):
        in_file = len(lines[first]) - len(lines[first].lstrip())
        if in_file < own:
            continue
        extra = lines[first][: in_file - own]
        if all((lines[first + i].rstrip() == (extra + line).rstrip()) if line.strip() else not lines[first + i].strip()
               for i, line in enumerate(part)):
            return first
    return None


def code_problems(readme: Path, folder: Path) -> list[str]:
    """The pieces of code of the page that are not in their file (empty list: all good)."""
    problems = []
    for number, block in enumerate(code_blocks(readme.read_text()), start=1):
        match = FROM.fullmatch(block[0].strip()) if block else None
        if match is None:
            continue  # not a copied piece: an example of its own
        name = match.group(1) or match.group(2)
        source = folder / name
        if not source.is_file():
            problems.append(f"block {number}: {name} is not a file of the lesson")
            continue
        lines = source.read_text().splitlines()
        parts, part = [], []
        for line in block[1:]:
            if line.strip() == LEFT_OUT:
                parts.append(part)
                part = []
            else:
                part.append(line)
        parts.append(part)
        position = 0
        for part in filter(None, parts):
            found = find_part(part, lines, position)
            if found is None:
                problems.append(f"block {number}: these lines are not in {name} (in this order): {part[0].strip()!r}…")
                break
            position = found + len(part)
    return problems


# --- The real page -------------------------------------------------------------


def test_the_pieces_of_code_of_the_page_are_in_their_files():
    assert code_problems(LESSON / "README.md", LESSON) == []


# --- Samples: the check must catch a piece left behind -------------------------

SOURCE = """\
def reward(angle):
    \"\"\"The score of one action.\"\"\"
    upright = math.cos(angle)

    return upright


def other():
    return 1
"""


def check(tmp_path, block: str) -> list[str]:
    (tmp_path / "env.py").write_text(SOURCE)
    readme = tmp_path / "README.md"
    readme.write_text(f"# Lesson\n\nText.\n\n```python\n{block}```\n\nMore text.\n")
    return code_problems(readme, tmp_path)


def test_a_piece_copied_exactly_has_no_problem(tmp_path):
    assert check(tmp_path, '# From env.py:\ndef reward(angle):\n    """The score of one action."""\n'
                           "    upright = math.cos(angle)\n\n    return upright\n") == []


def test_lines_left_out_without_dots_are_reported(tmp_path):
    # The docstring is left out, but no "..." says so: these are not the lines of the file.
    assert check(tmp_path, "# From env.py:\ndef reward(angle):\n    upright = math.cos(angle)\n") == [
        "block 1: these lines are not in env.py (in this order): 'def reward(angle):'…"
    ]


def test_a_piece_less_indented_and_with_lines_left_out(tmp_path):
    assert check(tmp_path, "# From env.py:\nupright = math.cos(angle)\n...\nreturn upright\n") == []
    assert check(tmp_path, "# From env.py:\ndef reward(angle):\n...\ndef other():\n    return 1\n") == []


def test_a_part_after_dots_keeps_its_indent(tmp_path):
    assert check(tmp_path, "# From env.py:\ndef reward(angle):\n...\n    return upright\n") == []
    # More indented than in the file: not the lines of the file.
    assert check(tmp_path, "# From env.py:\ndef reward(angle):\n...\n        return upright\n") == [
        "block 1: these lines are not in env.py (in this order): 'return upright'…"
    ]


def test_a_piece_changed_in_its_file_is_reported(tmp_path):
    assert check(tmp_path, "# From env.py:\nupright = math.sin(angle)\n") == [
        "block 1: these lines are not in env.py (in this order): 'upright = math.sin(angle)'…"
    ]


def test_parts_in_the_wrong_order_are_reported(tmp_path):
    assert check(tmp_path, "# From env.py:\ndef other():\n...\ndef reward(angle):\n") == [
        "block 1: these lines are not in env.py (in this order): 'def reward(angle):'…"
    ]


def test_a_piece_from_a_missing_file_is_reported(tmp_path):
    assert check(tmp_path, "# From ppo.py:\nimport torch\n") == ["block 1: ppo.py is not a file of the lesson"]


def test_a_block_without_its_origin_is_not_checked(tmp_path):
    assert check(tmp_path, "x = 1 + 1  # an example of its own\n") == []


MODEL = """\
<mujoco>
  <worldbody>
    <body name="bar">
      <joint name="pivot" type="hinge"/>
    </body>
  </worldbody>
</mujoco>
"""


def check_xml(tmp_path, block: str) -> list[str]:
    (tmp_path / "model.xml").write_text(MODEL)
    readme = tmp_path / "README.md"
    readme.write_text(f"# Lesson\n\n```xml\n{block}```\n")
    return code_problems(readme, tmp_path)


def test_an_xml_piece_is_checked_too(tmp_path):
    assert check_xml(tmp_path, '<!-- From model.xml: -->\n<body name="bar">\n'
                               '  <joint name="pivot" type="hinge"/>\n</body>\n') == []
    assert check_xml(tmp_path, '<!-- From model.xml: -->\n<joint name="pivot" type="slide"/>\n') == [
        "block 1: these lines are not in model.xml (in this order): '<joint name=\"pivot\" type=\"slide\"/>'…"
    ]


def test_an_xml_block_without_its_origin_is_not_checked(tmp_path):
    assert check_xml(tmp_path, '<motor joint="other"/>\n') == []
