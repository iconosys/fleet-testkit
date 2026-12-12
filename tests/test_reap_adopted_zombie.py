"""A group whose only member left is an exited, adopted child is not a leak.

The test owns its launcher's group and kills only the launcher, the way a test stands in
for a shell that started a long-lived child. The launcher's child then exits on its own. As
the subreaper the supervisor adopts it, and it stays a zombie in the group until the
supervisor's periodic wait of adopted children collects it. Teardown must collect it before
it decides whether anything was still alive. Otherwise that zombie reads as a live member and
a clean test is reported as a forced reap, which a supervisor slow to tick under load made
happen in a real suite.
"""

from __future__ import annotations

import sys

import pytest

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux subreaper and /proc"
)

EXITED_CHILD = """
CHILD = "import time; time.sleep(0.3)"
LAUNCHER = (
    "import pathlib, subprocess, sys, time\\n"
    "child = subprocess.Popen([sys.executable, '-c', sys.argv[2]])\\n"
    "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\\n"
    "time.sleep(60)\\n"
)


def _state(pid):
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as handle:
            return handle.read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return None


def test_kills_its_launcher_and_the_child_exits_on_its_own():
    marker = pathlib.Path(os.environ["TESTKIT_PGID_FILE"]).with_name("child.pid")
    handle = spawn.popen(
        [sys.executable, "-c", LAUNCHER, str(marker), CHILD], capture_output=False
    )
    record(handle.pgid)
    deadline = time.monotonic() + 30
    while not marker.exists() or not marker.read_text():
        assert time.monotonic() < deadline, "the launcher never started its child"
        time.sleep(0.01)
    child = int(marker.read_text())
    os.kill(handle.pid, signal.SIGKILL)
    handle.wait(timeout=10)
    while _state(child) not in ("Z", None):
        assert time.monotonic() < deadline, f"child {child} never exited"
        time.sleep(0.01)
"""


def test_given_an_exited_adopted_child_left_in_the_group_when_the_test_ends_then_nothing_is_reaped(
    nested, sentinel_source
):
    nested.write("test_sample.py", sentinel_source(EXITED_CHILD, imports="import sys"))
    result = nested.run()

    assert result.pgids, f"sample never spawned its launcher\n{result.output}"
    assert result.returncode == 0, (
        f"an exited child was reported as a leak\n{result.output}"
    )
    assert "reaped" not in result.output.lower(), result.output
