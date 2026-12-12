"""Signal cleanup uses real child processes and only this test's scratch tree."""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from fleet_testkit import settings, temproot

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX signal exit status")

_CHILD = """
import json
import os
import signal
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from fleet_testkit import temproot

root = Path.cwd()
tempfile.tempdir = str(root)
mode = sys.argv[1]
if mode != "ignored":
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.default_int_handler)
config = SimpleNamespace(rootpath=root, option=SimpleNamespace(basetemp=None))
previous ={sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
if mode == "custom":
    def chained(signum, frame):
        assert not wrapper.exists()
        assert all(signal.getsignal(sig) is chained for sig in previous)
        os.write(1, b"chained\\n")
        raise SystemExit(73)
    for sig in previous:
        signal.signal(sig, chained)
elif mode == "ignored":
    for sig in previous:
        signal.signal(sig, signal.SIG_IGN)
    previous = {sig: signal.SIG_IGN for sig in previous}
elif mode == "worker":
    config.workerinput = {}

if mode == "thread":
    errors = []
    def configure():
        try:
            temproot.pytest_configure(config)
        except Exception as exc:
            errors.append(exc)
    thread = threading.Thread(target=configure)
    thread.start()
    thread.join()
    assert not errors, errors
else:
    temproot.pytest_configure(config)

if mode == "worker":
    assert config.option.basetemp is None
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())
    print("worker", flush=True)
    sys.exit(0)

wrapper = temproot.managed_basetemp(config).parent
(wrapper / "pytest").mkdir()
(wrapper / "pytest" / "small-fixture").write_text("owned")
if mode in ("live-owner", "dead-owner"):
    owner = wrapper / "owner.json"
    record = json.loads(owner.read_text())
    record["pid"] = os.getppid() if mode == "live-owner" else 2**30
    record["start_token"] = temproot.identity.start_token(record["pid"])
    temproot._write_owner(owner, record)
if mode == "fork":
    pid = os.fork()
    if pid:
        os.waitpid(pid, 0)
        print("fork-survived", flush=True)
        sys.stdin.readline()
        temproot.pytest_unconfigure(config)
        sys.exit(0)
    os.kill(os.getpid(), signal.SIGTERM)
    os._exit(99)

# The parent signals as soon as it reads this line, so it may land before a buffered
# print() has released the stdout lock, and a handler that prints would re-enter it.
# A raw write has no buffer lock to re-enter.
os.write(1, (str(wrapper) + "\\n").encode())
sys.stdin.readline()
if mode == "ignored":
    assert wrapper.exists()
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())
elif mode in ("thread", "unconfigure", "normal"):
    if mode == "normal":
        session = SimpleNamespace(config=config, exitstatus=0)
        hook = temproot.pytest_sessionfinish(session, 0)
        list(hook)
        assert not wrapper.exists()
    temproot.pytest_unconfigure(config)
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())
print("restored", flush=True)
"""


@contextmanager
def _child(tmp_path: Path, mode: str = "default"):
    env = dict(os.environ)
    env["TMPDIR"] = env["FLEET_TESTKIT_SCRATCH_ROOT"] = str(tmp_path)
    env["FLEET_TESTKIT_STATE_DIR"] = str(tmp_path / "state")
    proc = subprocess.Popen(  # fleet-testkit: allow -- signal target owned by this test
        [sys.executable, "-c", _CHILD, mode],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert select.select([proc.stdout], [], [], 10)[0], "child did not become ready"
        ready = proc.stdout.readline().strip()
        assert ready, proc.communicate(timeout=10)[1]
        yield proc, ready
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=10)


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signal_removes_only_the_owned_run(tmp_path: Path, signum: int) -> None:
    with _child(tmp_path) as (proc, ready):
        wrapper = Path(ready)
        assert wrapper.is_relative_to(tmp_path / settings.DEFAULT_MANAGED_FAMILY)
        assert json.loads((wrapper / "owner.json").read_text())["pid"] == proc.pid
        siblings = []
        for name, pid in (("live", os.getpid()), ("dead", 2**30)):
            sibling = wrapper.parent / f"run-{name}"
            sibling.mkdir()
            record = temproot._owner_record("sibling")
            record["pid"] = pid
            owner = json.dumps(record)
            (sibling / "owner.json").write_text(owner)
            siblings.append((sibling, owner))

        proc.send_signal(signum)
        _stdout, stderr = proc.communicate(timeout=10)

        assert proc.returncode == -signum, stderr
        assert not wrapper.exists(), "the signalled owner left its run tree behind"
        if signum == signal.SIGINT:
            assert "KeyboardInterrupt" in stderr
        for sibling, owner in siblings:
            assert (sibling / "owner.json").read_text() == owner


@pytest.mark.parametrize("mode", ["live-owner", "dead-owner"])
def test_signal_does_not_remove_a_wrapper_with_another_owner(tmp_path: Path, mode: str):
    with _child(tmp_path, mode) as (proc, ready):
        wrapper = Path(ready)
        before = (wrapper / "owner.json").read_bytes()
        proc.send_signal(signal.SIGTERM)
        _stdout, stderr = proc.communicate(timeout=10)
        assert proc.returncode == -signal.SIGTERM, stderr
        assert (wrapper / "owner.json").read_bytes() == before
        assert (wrapper / "pytest" / "small-fixture").read_text() == "owned"


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signal_chains_the_previous_callable_after_cleanup(tmp_path: Path, signum: int):
    with _child(tmp_path, "custom") as (proc, ready):
        proc.send_signal(signum)
        stdout, stderr = proc.communicate(timeout=10)
        assert proc.returncode == 73, stderr
        assert stdout.strip() == "chained"
        assert not Path(ready).exists()


@pytest.mark.parametrize("mode", ["thread", "unconfigure", "normal", "ignored"])
def test_original_handlers_are_preserved(tmp_path: Path, mode: str):
    with _child(tmp_path, mode) as (proc, ready):
        if mode == "ignored":
            proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(input="finish\n", timeout=10)
        assert proc.returncode == 0, stderr
        assert stdout.strip() == "restored"
        assert Path(ready).exists() == (mode in ("thread", "unconfigure", "ignored"))


def test_xdist_worker_keeps_the_controllers_handlers(tmp_path: Path):
    with _child(tmp_path, "worker") as (proc, ready):
        _stdout, stderr = proc.communicate(timeout=10)
        assert proc.returncode == 0, stderr
        assert ready == "worker"
        assert not (tmp_path / settings.DEFAULT_MANAGED_FAMILY).exists()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork inheritance")
def test_forked_child_cannot_remove_the_live_creators_wrapper(tmp_path: Path):
    with _child(tmp_path, "fork") as (proc, ready):
        assert ready == "fork-survived"
        [wrapper] = (tmp_path / settings.DEFAULT_MANAGED_FAMILY).glob("run-*")
        assert json.loads((wrapper / "owner.json").read_text())["pid"] == proc.pid
        assert (wrapper / "pytest" / "small-fixture").read_text() == "owned"
        _stdout, stderr = proc.communicate(input="finish\n", timeout=10)
        assert proc.returncode == 0, stderr
