"""The package's suite collects from a copy of the package with nothing beside it."""

from __future__ import annotations

import shutil
from pathlib import Path

from fleet_testkit_nested_helpers import NestedRunner

PACKAGE = Path(__file__).resolve().parents[1]

OUTSIDE_IMPORT = """
import sweep_fixture_worktrees


def test_uses_a_module_from_outside_the_package():
    assert sweep_fixture_worktrees
"""


def _copy(tmp_path: Path) -> NestedRunner:
    copy = tmp_path / "standalone" / "fleet-testkit"
    shutil.copytree(
        PACKAGE,
        copy,
        ignore=shutil.ignore_patterns("__pycache__", ".venv", "*.egg-info"),
    )
    return NestedRunner(tmp_path, root=copy, src_dir=copy / "src")


def test_given_a_copy_of_the_package_alone_when_its_suite_is_collected_then_there_are_no_errors(
    tmp_path,
):
    runner = _copy(tmp_path)

    result = runner.run("--collect-only")

    assert result.returncode == 0, result.output
    assert "error" not in result.stdout.splitlines()[-1], result.stdout


def test_given_a_package_test_importing_a_module_from_outside_when_the_copy_is_collected_then_collection_fails_naming_it(
    tmp_path,
):
    runner = _copy(tmp_path)
    runner.write("tests/test_planted_outside_import.py", OUTSIDE_IMPORT)

    result = runner.run("--collect-only")

    assert result.returncode != 0, result.output
    assert "test_planted_outside_import.py" in result.output
    assert "No module named 'sweep_fixture_worktrees'" in result.output, result.output
