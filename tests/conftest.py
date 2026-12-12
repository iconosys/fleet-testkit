"""Harness for running nested sample suites under the guard.

Every fault-injection test here runs pytest *inside* pytest. That is deliberate:
the behaviours under test are "the worker died", "the controller died", and "the
run went red", none of which can be exercised from inside the run that has to
report the result. Sentinel payloads live only in the nested suite, so this
package's own suite never becomes a permanent leak.

Each nested run gets its own FLEET_TESTKIT_STATE_DIR, so no test can touch
the developer's real ledger or another test's incidents.
"""

from __future__ import annotations

import pytest

from fleet_testkit import scratch
from fleet_testkit_nested_helpers import NestedRunner


@pytest.fixture(autouse=True)
def isolated_state_dir(tmp_path, monkeypatch):
    """Point every test in this package at a private ledger, unconditionally.

    Not a nicety. A unit test here reached a code path that appends an ``incident``
    record, wrote it to the developer's REAL ledger, and every subsequent pytest run
    on the machine then aborted at startup with an open-incident UsageError -- the
    open-incident check doing exactly its job, against a fabricated incident. Relying
    on each test to remember the override is how that happened; ``nested`` still sets
    its own in the child environment, which this does not disturb.
    """
    state = tmp_path / "testkit-state"
    state.mkdir(exist_ok=True)
    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(state))


@pytest.fixture
def nested(tmp_path):
    runner = NestedRunner(tmp_path)
    try:
        yield runner
    finally:
        # The harness always leaves the machine clean, including after a
        # negative control that was *supposed* to leak.
        runner.cleanup()


@pytest.fixture
def sentinel_source():
    """Source for a nested test that spawns a managed sentinel and abandons it."""

    def _source(body: str, imports: str = "") -> str:
        return (
            "import os\n"
            "import pathlib\n"
            "import signal\n"
            "import subprocess\n"
            "import time\n"
            "\n"
            "from fleet_testkit import spawn\n"
            f"{imports}\n"
            "\n"
            "def record(pgid):\n"
            "    path = pathlib.Path(os.environ['TESTKIT_PGID_FILE'])\n"
            "    with open(path, 'a') as handle:\n"
            "        handle.write(str(pgid) + '\\n')\n"
            "        handle.flush()\n"
            "        os.fsync(handle.fileno())\n"
            "\n"
            f"{body}\n"
        )

    return _source


@pytest.fixture(autouse=True)
def _ignore_this_machine_scratch_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
):
    """Make this package's unit tests blind to the host's real scratch-root knob.

    Without this, every test that pins the default by patching ``tempfile.gettempdir``
    starts failing the moment the machine it runs on configures a scratch root -- the
    configured value legitimately outranks the patch. The failure would be the harness
    reporting a defect in itself for being correctly configured, so the knob is
    neutralised here and re-set explicitly by the tests that are about the knob.

    Scoped to this package deliberately. The repo-level suite keeps the real
    environment, because a run there is also the end-to-end evidence that the
    relocation reached the filesystem it was pointed at.
    """
    monkeypatch.delenv(scratch.ENV_ROOT, raising=False)
    monkeypatch.setenv(
        scratch.ENV_CONFIG_DIR, str(tmp_path_factory.mktemp("no-scratch-config"))
    )
