"""Blocking the main plugin is a loud startup failure wherever fleet-testkit is required.

``required_plugins`` counts a distribution as present when any of its entry points
loaded. fleet-testkit ships two, so ``-p no:fleet_testkit`` alone used to drop the
supervising plugin while ``fleet_testkit_temproot`` kept the requirement satisfied and
the run exited 0. Each case runs a real child pytest because entry-point loading is the
behaviour under test, in a scratch project that names no ``-p`` of its own.
"""

from __future__ import annotations

import pytest

BLOCK_MAIN = ("-p", "no:fleet_testkit")
BLOCK_BOTH = (*BLOCK_MAIN, "-p", "no:fleet_testkit_temproot")
REFUSAL = "the main fleet_testkit plugin is blocked"


@pytest.fixture
def scratch_project(pytester):
    pytester.makepyfile(test_sample="def test_one():\n    assert True\n")
    return pytester


@pytest.fixture
def requiring_project(scratch_project):
    scratch_project.makeini("[pytest]\nrequired_plugins = fleet-testkit\n")
    return scratch_project


@pytest.fixture
def child_pytest():
    def _run(project, *args):
        result = project.runpytest_subprocess("-p", "no:cacheprovider", *args)
        return result.ret, result.stdout.str() + result.stderr.str()

    return _run


def test_given_required_plugins_when_the_main_plugin_is_blocked_then_startup_fails_naming_both_escapes(
    requiring_project, child_pytest
):
    code, output = child_pytest(requiring_project, *BLOCK_MAIN)
    assert code == pytest.ExitCode.USAGE_ERROR, output
    assert REFUSAL in output, output
    assert "-o required_plugins=" in output, output
    assert "-p no:fleet_testkit -p no:fleet_testkit_temproot" in output, output
    assert "1 passed" not in output, output


def test_given_required_plugins_when_the_block_clears_required_plugins_then_the_run_passes(
    requiring_project, child_pytest
):
    code, output = child_pytest(
        requiring_project, *BLOCK_MAIN, "-o", "required_plugins="
    )
    assert code == pytest.ExitCode.OK, output
    assert "1 passed" in output, output


def test_given_required_plugins_when_both_entry_points_are_blocked_then_pytest_reports_the_missing_plugin(
    requiring_project, child_pytest
):
    code, output = child_pytest(requiring_project, *BLOCK_BOTH)
    assert code == pytest.ExitCode.USAGE_ERROR, output
    assert "Missing required plugins: fleet-testkit" in output, output
    assert REFUSAL not in output, output


def test_given_required_plugins_when_nothing_is_blocked_then_the_run_passes(
    requiring_project, child_pytest
):
    code, output = child_pytest(requiring_project)
    assert code == pytest.ExitCode.OK, output
    assert "1 passed" in output, output


def test_given_no_required_plugins_when_the_main_plugin_is_blocked_then_the_run_passes(
    scratch_project, child_pytest
):
    scratch_project.makeini("[pytest]\n")
    code, output = child_pytest(scratch_project, *BLOCK_MAIN)
    assert code == pytest.ExitCode.OK, output
    assert "1 passed" in output, output
