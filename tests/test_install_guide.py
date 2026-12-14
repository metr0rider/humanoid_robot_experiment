"""Tests that INSTALL.md and check_setup.py stay in step.

check_setup.py tells the reader to look at INSTALL.md when it fails. These
tests make sure every failure cause it can print still exists in the script
and has a troubleshooting entry in the guide. They only read text files, so
they run without JAX or a GPU.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GUIDE = ROOT / "INSTALL.md"
SCRIPT = ROOT / "check_setup.py"

# The start of each FAILED message of check_setup.py. If a message changes in
# the script, update this list and the matching entry of INSTALL.md.
FAILURE_CAUSES = [
    "JAX is not installed",
    "MuJoCo or MJX is not installed",
    "MJX could not be imported",
    "JAX does not see any GPU",
    "JAX could not start its GPU backend",
    "Wrong JAX result on the GPU",
    "The JAX computation did not run on the GPU",
    "The MJX simulation produced NaN or infinite values",
    "The MJX simulation did not run on the GPU",
    "Offscreen rendering failed",
    "Offscreen rendering gave an image of the wrong size",
    "Offscreen rendering gave an empty image",
    "unexpected error",
]


def test_guide_exists_where_the_script_points():
    assert "INSTALL.md" in SCRIPT.read_text()
    assert GUIDE.is_file()


@pytest.mark.parametrize("cause", FAILURE_CAUSES)
def test_failure_cause_is_still_printed_by_the_script(cause):
    assert cause in SCRIPT.read_text()


@pytest.mark.parametrize("cause", FAILURE_CAUSES)
def test_failure_cause_has_a_troubleshooting_entry(cause):
    troubleshooting = GUIDE.read_text().split("## 7. Troubleshooting", 1)[1]
    assert f"`{cause}" in troubleshooting
