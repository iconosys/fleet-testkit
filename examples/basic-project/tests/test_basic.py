"""A project that uses fleet-testkit through its pytest entry point and nothing else."""

import os
from pathlib import Path

import pytest

from fleet_testkit import spawn


def test_given_a_managed_payload_when_the_test_reaps_it_then_its_group_is_gone(
    managed_spawn, tmp_path
):
    handle = managed_spawn(["sh", "-c", "sleep 30"])

    handle.reap()

    with pytest.raises(ProcessLookupError):
        os.killpg(handle.pgid, 0)
    record = os.environ.get("BASIC_PROJECT_TMP_RECORD")
    if record:
        Path(record).write_text(str(tmp_path), encoding="utf-8")


def test_given_a_short_command_when_run_through_the_kit_then_its_output_comes_back():
    result = spawn.run(["sh", "-c", "echo hello"], timeout=30, check=True)

    assert result.stdout.strip() == "hello"
