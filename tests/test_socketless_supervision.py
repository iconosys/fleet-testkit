"""Real subprocess containment with the Linux sandbox's socket syscalls denied."""

from __future__ import annotations

import os
import platform
import sys
import textwrap

import pytest

from fleet_testkit_nested_helpers import wait_for_reap, wait_gone

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() not in {"x86_64", "aarch64"},
    reason="Linux seccomp syscall numbers and /proc fd transport",
)

# Install the actual kernel restriction in each nested interpreter, not a socket mock.
# Denials can only narrow the process's existing sandbox; nothing is granted here.
_DENY_SOCKETS = """
import ctypes
import errno
import platform

class Filter(ctypes.Structure):
    _fields_ = [('code', ctypes.c_ushort), ('jt', ctypes.c_ubyte),
                ('jf', ctypes.c_ubyte), ('k', ctypes.c_uint)]
class Program(ctypes.Structure):
    _fields_ = [('len', ctypes.c_ushort), ('filter', ctypes.POINTER(Filter))]

calls = {'x86_64': (49, 42, 53), 'aarch64': (200, 203, 199)}[platform.machine()]
instructions = [Filter(0x20, 0, 0, 0)]  # load syscall number
for call in calls:
    instructions += [Filter(0x15, 0, 1, call), Filter(0x06, 0, 0, 0x50000 | errno.EPERM)]
instructions += [Filter(0x06, 0, 0, 0x7fff0000)]  # allow everything else
filters = (Filter * len(instructions))(*instructions)
program = Program(len(filters), filters)
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(program), 0, 0):
    # sitecustomize exceptions are otherwise printed and ignored by Python.
    import os
    os._exit(91)
"""


@pytest.fixture
def socketless(nested, monkeypatch):
    nested.write("sitecustomize.py", textwrap.dedent(_DENY_SOCKETS))
    monkeypatch.setenv(
        "PYTHONPATH", str(nested.root) + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    return nested


def test_socketless_run_captures_stdio_and_supervisor_is_the_parent(socketless):
    socketless.write(
        "test_sample.py",
        textwrap.dedent("""
        import os
        import socket
        import sys
        import pytest
        from fleet_testkit import client, spawn

        def test_managed_stdio():
            with pytest.raises(PermissionError):
                socket.socketpair()
            lease = client.require_current()
            assert lease.supervisor_pid != os.getpid()
            code = 'import os,sys; print(os.getppid()); print(sys.stdin.read()); print("err",file=sys.stderr)'
            result = spawn.run([sys.executable, '-c', code], input='payload', timeout=10)
            assert result.stdout == str(lease.supervisor_pid) + '\\npayload\\n'
            assert result.stderr == 'err\\n'
            assert result.returncode == 0
        """),
    )
    result = socketless.run()
    assert result.returncode == 0, result.output
    assert "1 passed" in result.output
    assert socketless.ledger_records("run_close"), result.output


def test_socketless_workers_share_the_supervisor(socketless):
    socketless.write(
        "test_sample.py",
        textwrap.dedent("""
        import os
        import sys
        import pytest
        from fleet_testkit import client, spawn

        @pytest.mark.parametrize('value', range(4))
        def test_worker(value):
            assert os.environ['PYTEST_XDIST_WORKER'].startswith('gw')
            lease = client.require_current()
            result = spawn.run([sys.executable, '-c', 'import os; print(os.getppid())'], timeout=10)
            assert int(result.stdout) == lease.supervisor_pid
        """),
    )
    result = socketless.run("-n", "2")
    assert result.returncode == 0, result.output
    assert "4 passed" in result.output
    workers = socketless.ledger_records("lease_open")
    assert {r.get("worker_id") for r in workers if r.get("role") == "worker"} == {
        "gw0",
        "gw1",
    }
    assert len(socketless.ledger_records("run_open")) == 1


def test_socketless_controller_death_reaps_payload_and_preserves_sibling(
    socketless, sentinel_source, managed_spawn
):
    sibling = managed_spawn([sys.executable, "-c", "import time; time.sleep(60)"])
    socketless.write(
        "test_sample.py",
        sentinel_source("""
def test_holds_payload():
    handle = spawn.popen(['bash', '-c', 'while true; do sleep 1; done'])
    record(handle.pgid)
    time.sleep(60)
"""),
    )
    result = socketless.run(kill_after=10)
    assert result.returncode == -9, result.output
    assert result.pgids, result.output
    for pgid in result.pgids:
        assert wait_gone(pgid), f"payload {pgid} survived owner death"
        assert wait_for_reap(socketless, pgid, "run_lost"), socketless.ledger_records()
    assert sibling.poll() is None, "the unrelated sibling was reaped"
