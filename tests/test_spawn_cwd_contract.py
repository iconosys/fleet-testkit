"""The managed-spawn working-directory contract.

A relative ``cwd`` means the CALLER's directory at the moment of the call, exactly as it
does for ``subprocess.run``. The spawn request is serviced by a separate supervisor process
whose directory is whatever it was started from, so a relative path forwarded unchanged was
resolved against the wrong directory. A test that passed ``cwd="."`` while its own working
directory was a fixture repository then ran git in the directory the suite was launched
from: an attached checkout passed by accident, and the gap's detached candidate checkout
did not.

The test asserts the observable end, the directory the child reports, and never the spawn
message.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PRINT_CWD = "import os; print(os.getcwd())"


def test_given_a_relative_cwd_when_a_managed_child_prints_its_directory_then_it_is_the_callers_directory(
    managed_run, monkeypatch, tmp_path: Path
):
    elsewhere = tmp_path / "caller"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    result = managed_run([sys.executable, "-c", _PRINT_CWD], cwd=".")

    assert os.path.realpath(result.stdout.strip()) == os.path.realpath(elsewhere)


def test_given_a_nested_relative_cwd_when_a_managed_child_prints_its_directory_then_it_is_under_the_callers_directory(
    managed_run, monkeypatch, tmp_path: Path
):
    caller = tmp_path / "caller"
    (caller / "sub").mkdir(parents=True)
    monkeypatch.chdir(caller)

    result = managed_run([sys.executable, "-c", _PRINT_CWD], cwd="sub")

    assert os.path.realpath(result.stdout.strip()) == os.path.realpath(caller / "sub")


def test_given_an_absolute_cwd_when_a_managed_child_prints_its_directory_then_it_is_that_directory(
    managed_run, tmp_path: Path
):
    target = tmp_path / "target"
    target.mkdir()

    result = managed_run([sys.executable, "-c", _PRINT_CWD], cwd=target)

    assert os.path.realpath(result.stdout.strip()) == os.path.realpath(target)
