"""An ignored signal must leave a running pytest invocation usable.

Frozen regression: the defect crosses real signal and filesystem boundaries, so
an isolated child configures the actual lifecycle hooks and signals itself.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

from fleet_testkit import spawn

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX signal dispositions")

_CHILD = """
import os
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
from fleet_testkit import temproot

root = Path.cwd()
tempfile.tempdir = str(root)
signum = getattr(signal, sys.argv[1])
signal.signal(signum, signal.SIG_IGN)
config = SimpleNamespace(rootpath=root, option=SimpleNamespace(basetemp=None))
temproot.pytest_configure(config)
basetemp = temproot.managed_basetemp(config)
basetemp.mkdir()
fixture = basetemp / "still-running"
fixture.write_text("owned fixture")

os.kill(os.getpid(), signum)
assert signal.getsignal(signum) == signal.SIG_IGN
assert fixture.read_text() == "owned fixture", "ignored signal destroyed active fixtures"
print("continued with intact fixtures", flush=True)

session = SimpleNamespace(config=config, exitstatus=0)
list(temproot.pytest_sessionfinish(session, 0))
temproot.pytest_unconfigure(config)
assert not basetemp.parent.exists(), "normal session finish must still clean the run"
"""


@pytest.mark.parametrize("signal_name", ["SIGINT", "SIGTERM"])
def test_ignored_signal_keeps_active_fixtures_until_normal_finish(
    tmp_path: Path, signal_name: str
) -> None:
    env = dict(os.environ)
    env["TMPDIR"] = env["FLEET_TESTKIT_SCRATCH_ROOT"] = str(tmp_path)
    env["FLEET_TESTKIT_STATE_DIR"] = str(tmp_path / "state")
    result = spawn.run(
        [sys.executable, "-c", _CHILD, signal_name],
        cwd=tmp_path,
        env=env,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "continued with intact fixtures"
