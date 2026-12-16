"""Tests that INSTALL.md and check_setup.py stay in step.

check_setup.py tells the reader to look at INSTALL.md when it fails. These
tests read every failure cause from the code of the script, and check that
each one has a troubleshooting entry in the guide. They also check that the
guide installs PyTorch from PyTorch's own index only. They only read text
files, so they run without PyTorch or a GPU.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GUIDE = ROOT / "INSTALL.md"
SCRIPT = ROOT / "check_setup.py"
TORCH_INDEX = "https://download.pytorch.org/whl/cu132"


def literal_start(node: ast.expr) -> str:
    """The text a message starts with, up to its first {placeholder}."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):  # an f-string
        text = ""
        for part in node.values:
            if not isinstance(part, ast.Constant):
                break
            text += part.value
        return text
    return ""


def cause_of(message: str) -> str:
    """The cause is the start of the message, before its details: " (", ":", "." or ","."""
    return re.split(r" \(|[:.,]", message, maxsplit=1)[0].strip()


def failure_causes() -> list[str]:
    """Every cause check_setup.py can print after "FAILED: ", read from its code.

    - each CheckFailed(...) call gives one cause, from its message;
    - each message written "FAILED: <text>" directly gives one too (the
      safety net for unexpected errors).
    Text in comments is ignored, since comments are not part of the code.
    """
    causes = []
    for node in ast.walk(ast.parse(SCRIPT.read_text())):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "CheckFailed" and node.args:
            causes.append(cause_of(literal_start(node.args[0])))
        elif isinstance(node, (ast.Constant, ast.JoinedStr)):
            start = literal_start(node)
            if start.startswith("FAILED: ") and len(start) > len("FAILED: "):
                causes.append(cause_of(start[len("FAILED: "):]))
    return sorted(set(causes))


def troubleshooting() -> str:
    return GUIDE.read_text().split("## 7. Troubleshooting", 1)[1]


def test_guide_exists_where_the_script_points():
    assert "INSTALL.md" in SCRIPT.read_text()
    assert GUIDE.is_file()


def test_the_causes_are_found_in_the_script():
    # Guards the reading itself: if it found nothing, the test below would
    # check nothing and pass.
    causes = failure_causes()
    assert len(causes) >= 10
    assert "" not in causes, "a CheckFailed message starts with a {placeholder}: start it with words"
    assert "PyTorch does not see any GPU" in causes
    assert "unexpected error" in causes


@pytest.mark.parametrize("cause", failure_causes())
def test_failure_cause_has_a_troubleshooting_entry(cause):
    assert f"`{cause}" in troubleshooting(), f"no troubleshooting entry in INSTALL.md for: {cause}"


def install_commands() -> list[str]:
    """Every `pip install ...` command of the guide, in code blocks or inline in the text.

    A command continued on the next line with a backslash is read as one line.
    """
    guide = re.sub(r"\\\n\s*", " ", GUIDE.read_text())
    return [command.strip() for command in re.findall(r"pip install[^`\n]*", guide)]


def installs_torch(command: str) -> bool:
    """True if the command asks for the package torch (torch, torch==2.15.0, torch>=2...)."""
    return any(re.fullmatch(r"torch([=<>!~].*)?", word) for word in command.split())


def test_torch_comes_from_pytorch_index_only():
    torch_commands = [command for command in install_commands() if installs_torch(command)]
    assert torch_commands, "the guide must install torch"
    for command in torch_commands:
        # The index of PyTorch replaces PyPI for this command, and the command
        # installs torch alone: no other package can come from that index.
        pattern = rf"pip install (--force-reinstall )?--index-url {re.escape(TORCH_INDEX)} torch==[\w.]+"
        assert re.fullmatch(pattern, command), command


def test_a_forced_reinstall_of_torch_is_followed_by_section_5():
    # --force-reinstall also reinstalls torch's dependencies from PyTorch's
    # index, among them an old setuptools with known vulnerabilities, which the
    # command of section 5 replaces: the guide must say to run it again.
    lines = [line for line in GUIDE.read_text().splitlines() if "--force-reinstall" in line]
    assert lines
    for line in lines:
        assert "section 5 again" in line, line


def test_no_command_mixes_two_package_indexes():
    # With an extra index (and above all with "unsafe-best-match"), a package of
    # the same name could come from either index: a dependency confusion risk.
    # The guide may explain these options; no command may use them.
    for command in install_commands():
        assert "--extra-index-url" not in command, command
        assert "unsafe-best-match" not in command, command


def test_the_hint_of_the_script_gives_the_command_of_the_guide():
    command = re.search(r"pip install --index-url \S+ torch==[\w.]+", SCRIPT.read_text()).group()
    assert command in GUIDE.read_text()
