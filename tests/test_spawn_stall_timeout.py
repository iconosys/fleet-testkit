"""A stall window still reaps a payload that hangs.

`stall_timeout` lets a slow but working payload run past any fixed budget, as long as it keeps
starting processes or writing output. The other half is that a payload which never returns is
still reaped once the window passes, long before the ceiling, and says that it stalled.

Nested for the reason `test_spawn_timeout_capture.py` gives: the reap that ends a hang is a
`reason="timeout"` reap, which the loud-reap rule makes colour the run red, so it cannot pass in the root suite.
"""

from __future__ import annotations

import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX pipes and process groups only"
)

HANGS_WITH_NO_PROGRESS = """
def test_a_hung_payload_is_reaped_at_its_stall_window():
    started = time.monotonic()
    try:
        spawn.run(
            ["bash", "-c", "echo started; sleep 600; :"],
            timeout=600,
            stall_timeout=3,
        )
    except spawn.ManagedStall as exc:
        elapsed = time.monotonic() - started
        text = str(exc)
        assert "made no progress for 3s" in text, text
        assert "started" in exc.stdout, text
        assert "sleep" in text, text
        assert elapsed < 120, "the ceiling fired, not the stall window: %.0fs" % elapsed
    else:
        raise AssertionError("the payload exited, so nothing stalled")
"""


def test_given_a_payload_that_never_returns_when_run_with_a_stall_window_then_it_fails_as_stalled(
    nested, sentinel_source
):
    """A hang is a run with no new process and no new output; the window reaps it."""
    nested.ini(testkit_enabled="true")
    nested.write("test_sample.py", sentinel_source(HANGS_WITH_NO_PROGRESS))
    result = nested.run()

    assert "1 passed" in result.output, (
        f"the stall window did not reap the hung payload\n{result.output}"
    )
    assert (
        result.returncode != 0 and "reaped 1 leaked process group" in result.output
    ), f"a stall reap no longer reports itself per the loud-reap rule\n{result.output}"
