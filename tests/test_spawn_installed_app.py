"""A managed spawn refuses an installed macOS app unless the run opts in.

On macOS every exec of an installed app leaves a tile in the Dock's recent applications when
it quits, headless or not, and the suite's browser launches kept refilling the developer's Dock
with phantom Edge tiles. The "installed" targets
here are paths that do not exist, so a broken guard fails these tests with a spawn error
instead of launching anything.
"""

from __future__ import annotations

import os
import pwd
import sys
from pathlib import Path

import pytest
from fleet_testkit import spawn
from fleet_testkit.protocol import SupervisorError

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin", reason="the refusal exists only on macOS"
)

MISSING_APP = (
    "/Applications/Fleet Testkit Missing.app/Contents/MacOS/Fleet Testkit Missing"
)


@pytest.fixture(autouse=True)
def _no_opt_in(monkeypatch):
    monkeypatch.delenv(spawn.ENV_ALLOW_INSTALLED_APP, raising=False)


def test_given_an_installed_app_binary_when_a_test_spawns_it_then_it_is_refused_before_launch():
    with pytest.raises(
        spawn.InstalledAppLaunchRefused, match="Fleet Testkit Missing.app"
    ):
        spawn.run([MISSING_APP, "--headless"], timeout=30)


def test_given_a_symlink_to_an_installed_app_when_spawned_then_it_is_still_refused(
    tmp_path,
):
    link = tmp_path / "browser"
    link.symlink_to(MISSING_APP)

    with pytest.raises(spawn.InstalledAppLaunchRefused):
        spawn.run([str(link)], timeout=30)


def test_given_an_app_in_the_accounts_own_applications_when_spawned_then_it_is_refused(
    monkeypatch, tmp_path
):
    """~/Applications holds the CDP applets. HOME points elsewhere, as it does in most tests."""
    monkeypatch.setenv("HOME", str(tmp_path))
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    target = (
        real_home
        / "Applications"
        / "Fleet Testkit Missing.app"
        / "Contents"
        / "MacOS"
        / "x"
    )

    with pytest.raises(spawn.InstalledAppLaunchRefused):
        spawn.run([str(target)], timeout=30)


def test_given_a_bundle_built_in_the_tests_scratch_tree_when_spawned_then_it_runs(
    tmp_path,
):
    executable = tmp_path / "Built.app" / "Contents" / "MacOS" / "built"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\necho built-ran\n")
    executable.chmod(0o755)

    done = spawn.run([str(executable)], timeout=30)

    assert done.returncode == 0
    assert done.stdout.strip() == "built-ran"


def test_given_a_tool_an_installed_app_ships_outside_contents_macos_when_spawned_then_it_is_attempted():
    """Only Contents/MacOS is an app launch; the missing tool then fails in the supervisor."""
    tool = "/Applications/Fleet Testkit Missing.app/Contents/Developer/usr/bin/tool"

    with pytest.raises(SupervisorError):
        spawn.run([tool], timeout=30)


XCODE_GIT = Path("/Applications/Xcode.app/Contents/Developer/usr/bin/git")


@pytest.mark.skipif(not XCODE_GIT.is_file(), reason="Xcode's git is not installed")
def test_given_xcodes_git_which_a_git_hook_puts_first_on_path_when_spawned_then_it_runs():
    """The push gate's own tests run git this way; refusing it failed them (2026-10-24)."""
    done = spawn.run([str(XCODE_GIT), "--version"], timeout=60)

    assert done.returncode == 0
    assert done.stdout.startswith("git version")


def test_given_the_opt_in_when_an_installed_app_is_spawned_then_the_spawn_is_attempted(
    monkeypatch,
):
    """The opt-in lets the exec through: the missing binary then fails in the supervisor."""
    monkeypatch.setenv(spawn.ENV_ALLOW_INSTALLED_APP, "1")

    with pytest.raises(SupervisorError):
        spawn.run([MISSING_APP], timeout=30)
