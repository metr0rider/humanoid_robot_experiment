"""Lessons 01 and 02 use the same PPO.

Each lesson has its own copy of ppo.py (D-009). A correction made in one copy
and forgotten in the other would go unseen without this test.
"""

import ast
from pathlib import Path

LESSONS = Path(__file__).resolve().parent.parent / "lessons"


def code_of(lesson: str) -> str:
    """The code of ppo.py without its comments, texts and messages, nor the size of the networks."""
    tree = ast.parse((LESSONS / lesson / "ppo.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list):  # a string alone on its line is a docstring
            node.body = [line for line in body
                         if not (isinstance(line, ast.Expr) and isinstance(line.value, ast.Constant))]
        if isinstance(node, ast.Raise):  # the messages name the robot of the lesson
            node.exc = None
    tree.body = [line for line in tree.body
                 if not (isinstance(line, ast.Assign) and line.targets[0].id == "HIDDEN")]
    return ast.unparse(tree)


def test_the_lessons_share_the_same_ppo():
    pendulum, biped = code_of("01-reinforcement-learning-pendulum"), code_of("02-biped-walking")
    assert "def compute_advantages" in pendulum  # the comparison is not between two empty texts
    assert pendulum == biped
