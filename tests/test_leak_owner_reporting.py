"""Leak summaries must identify the spawn owner through the real pytest plugin."""

import re
import sys

import pytest

from fleet_testkit_nested_helpers import wait_gone


pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX process groups only"
)


@pytest.mark.parametrize("crash", [False, True], ids=["teardown", "worker_lost"])
def test_given_xdist_leak_then_summary_names_registered_test_and_worker(
    nested, sentinel_source, crash
):
    nested.write(
        "test_sample.py",
        sentinel_source(
            """
def test_leaks():
    handle = spawn.popen([sys.executable, "-c", "import time; time.sleep(600)"])
    record(handle.pgid)
"""
            + ("    os.kill(os.getpid(), signal.SIGKILL)\n" if crash else ""),
            imports="import sys",
        ),
    )
    result = nested.run("-n", "2", "--max-worker-restart", "0")

    assert len(result.pgids) == 1, result.output
    pgid = result.pgids[0]
    assert wait_gone(pgid), result.output
    assert result.returncode == 1, result.output
    reason = "worker_lost" if crash else "teardown"
    summary = next(
        line for line in result.output.splitlines() if "leaked process group(s)" in line
    )
    # pytest can print the session-finish banner on the progress line.
    summary = "FLEET-TESTKIT:" + summary.split("FLEET-TESTKIT:", 1)[1]
    assert re.fullmatch(
        rf"FLEET-TESTKIT: reaped 1 leaked process group\(s\) this run: "
        rf"pgid={pgid} reason={reason} owner=test_sample.py::test_leaks \(gw[01]\)\. "
        r"The run is marked failed\.",
        summary,
    ), result.output


def test_given_spawn_outside_test_then_summary_says_owner_unknown(
    nested, sentinel_source
):
    nested.write(
        "test_sample.py",
        sentinel_source(
            """
handle = spawn.popen([sys.executable, "-c", "import time; time.sleep(600)"])
record(handle.pgid)

def test_payload_is_alive():
    assert handle.poll() is None
""",
            imports="import sys",
        ),
    )
    result = nested.run()

    assert len(result.pgids) == 1, result.output
    pgid = result.pgids[0]
    assert wait_gone(pgid), result.output
    assert result.returncode == 1, result.output
    assert (
        "FLEET-TESTKIT: reaped 1 leaked process group(s) this run: "
        f"pgid={pgid} reason=session_sweep owner unknown. The run is marked failed."
    ) in result.output
