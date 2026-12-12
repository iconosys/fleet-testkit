"""A managed timeout must keep the output that arrived before it fired.

`ManagedTimeout` carries `stdout`/`stderr`, so a caller's diagnostic on timeout is only
as good as that capture. Before the concurrent-drain fix, `communicate()` waited for the
payload to exit and only then read the pipes, so a payload that wrote more than one pipe
buffer (measured: exactly 64 KiB on macOS) blocked in `write()` while the test process
blocked in `wait()`. On the timeout path the visible symptom was not the deadlock but a
SILENTLY TRUNCATED exception: whatever the pipe happened to be holding, and nothing else.

WHY THIS ONE LIVES IN THE NESTED SUITE while its siblings are ordinary root-suite tests
(`tests/test_spawn_capture_capacity.py`). Firing a timeout in-process reaps the group with
`reason="timeout"`, which `supervisor.SANCTIONED_REASONS` deliberately excludes: the loud-reap rule
(Stale-orphan reconciliation semantics) chose reap + loud banner + red run over a silent
reap, and `test_supervisor_fault_injection.py` asserts exactly that. So ANY root-suite test
that times out a managed process colours the whole run red by design -- it cannot pass
where it stands, and "fix" it by sanctioning the reason and the loud-reap rule is reversed by the back
door. The nested harness is the shape the design already provides for a property whose
subject is the run's own verdict; both halves are asserted below, so the coupling is
visible here rather than rediscovered from a red run with three passing tests in it.
"""

from __future__ import annotations

import sys

import pytest

from fleet_testkit_nested_helpers import wait_gone

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX pipes and process groups only"
)

# Four times the measured 64 KiB pipe capacity. At or under one buffer the defect is
# invisible, because the payload's whole output fits without anyone reading it.
TOTAL = 4 * 64 * 1024

TIMES_OUT_AFTER_A_LARGE_WRITE = f'''
def test_timeout_keeps_every_byte_already_written():
    """Write four buffers, then sleep past the timeout and never exit."""
    payload = (
        "import sys, time\\n"
        "sys.stdout.write('O' * {TOTAL})\\n"
        "sys.stdout.flush()\\n"
        "time.sleep(600)\\n"
    )
    handle = spawn.popen([sys.executable, "-c", payload])
    record(handle.pgid)
    try:
        handle.communicate(timeout=5)
    except spawn.ManagedTimeout as exc:
        assert len(exc.stdout) == {TOTAL}, (
            "the timeout kept %d of the %d bytes the payload had already written"
            % (len(exc.stdout), {TOTAL})
        )
    else:
        raise AssertionError("the payload exited, so nothing timed out")
'''


def test_given_a_payload_past_the_pipe_capacity_when_it_times_out_then_output_survives(
    nested, sentinel_source
):
    """The bytes are recoverable only by a reader that ran WHILE the payload wrote.

    The payload never exits on its own, so a wait-then-read implementation has nothing to
    read from: it is still parked in `wait()` when the timeout fires, and by then the
    payload has been blocked in `write()` for the whole interval.
    """
    nested.ini(testkit_enabled="true")
    nested.write(
        "test_sample.py",
        sentinel_source(TIMES_OUT_AFTER_A_LARGE_WRITE, imports="import sys"),
    )
    result = nested.run()

    assert result.pgids, f"sample never spawned a payload\n{result.output}"
    # Reap first: the machine is safe regardless of the verdict.
    assert wait_gone(result.pgids[0]), (
        f"group {result.pgids[0]} survived its managed timeout\n{result.output}"
    )
    # The sample's own assertion is the subject. Asserting on the nested run's exit code
    # alone could not see it, because the loud-reap rule fails this run either way.
    assert "1 passed" in result.output, (
        f"the nested sample's capture assertion did not hold\n{result.output}"
    )
    # And the loud-reap rule half, stated here so the reason this test is nested stays falsifiable:
    # if a timeout ever stops colouring the run red, this file belongs in the root suite.
    assert (
        result.returncode != 0 and "reaped 1 leaked process group" in result.output
    ), (
        "a managed timeout no longer reports its reap per the loud-reap rule, so the constraint that "
        f"put this test in the nested harness is gone\n{result.output}"
    )


NAMES_THE_CHILD_IN_ITS_MESSAGE = """
def test_timeout_message_names_the_output_and_the_sleeper():
    payload = (
        "import sys, time\\n"
        "print('MARKER-OUT-7431', flush=True)\\n"
        "print('MARKER-ERR-7431', file=sys.stderr, flush=True)\\n"
        "time.sleep(600)\\n"
    )
    handle = spawn.popen([sys.executable, "-c", payload])
    record(handle.pgid)
    try:
        handle.communicate(timeout=3)
    except spawn.ManagedTimeout as exc:
        text = str(exc)
        assert "MARKER-OUT-7431" in text, text
        assert "MARKER-ERR-7431" in text, text
        assert "time.sleep(600)" in text and "state=S" in text, text
        assert "pid=%d " % handle.pid in text, text
    else:
        raise AssertionError("the payload exited, so nothing timed out")
"""


def test_given_a_payload_that_hangs_when_it_times_out_then_the_message_names_its_output_and_process(
    nested, sentinel_source
):
    """The failure text alone must say what the child wrote and what was still running."""
    nested.ini(testkit_enabled="true")
    nested.write(
        "test_sample.py",
        sentinel_source(NAMES_THE_CHILD_IN_ITS_MESSAGE, imports="import sys"),
    )
    result = nested.run()

    assert result.pgids, f"sample never spawned a payload\n{result.output}"
    assert wait_gone(result.pgids[0]), (
        f"group {result.pgids[0]} survived\n{result.output}"
    )
    assert "1 passed" in result.output, (
        f"the timeout message did not carry the diagnostics\n{result.output}"
    )
