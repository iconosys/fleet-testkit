"""A worker thread falls back to the process-wide lease.

The lease was bound in a ``threading.local`` only, so a managed spawn from a
``ThreadPoolExecutor`` worker raised ``no fleet-testkit lease is active`` while the main
thread of the same pytest process held one, and the lease migration had to leave every
such site raw. The fix binds the lease process-wide as well: a thread with no binding of
its own uses the process's lease, and the shared connection serialises its requests so
two threads cannot interleave frames.
"""

from __future__ import annotations

import concurrent.futures
import os
import sys
import threading
import time

import pytest

from fleet_testkit import client, spawn
from fleet_testkit.protocol import SupervisorError


def _in_worker(fn, *args):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(fn, *args).result(timeout=120)


def _this_nodeid() -> str:
    return os.environ["PYTEST_CURRENT_TEST"].split(" ")[0]


def test_given_no_thread_local_lease_when_a_worker_spawns_then_it_uses_the_process_lease():
    """Same lease object, same run, registered where a main-thread spawn is."""
    main_lease = client.require_current()

    def worker():
        # The worker holds no binding of its own; only the fallback can answer. The
        # payload blocks on stdin so it is provably LIVE while registration is read,
        # and exits on its own at communicate(), which closes stdin -- an explicit reap
        # here would count as a leaked group and fail the run loud.
        assert getattr(client._local, "lease", None) is None
        return spawn.popen(
            [sys.executable, "-c", "import sys; sys.stdin.read(); print('released')"],
            stdin_data="",
        )

    handle = _in_worker(worker)
    assert handle._lease is main_lease
    live = main_lease.owned_live(nodeid=_this_nodeid())
    assert handle.pid in {entry["pid"] for entry in live}, live
    out, _err = handle.communicate(timeout=60)
    assert handle.returncode == 0
    assert out.strip() == "released"
    assert handle.pid not in {
        entry["pid"] for entry in main_lease.owned_live(nodeid=_this_nodeid())
    }


def test_given_no_lease_anywhere_when_a_worker_spawns_then_the_lease_error_is_unchanged(
    monkeypatch,
):
    """With nothing bound in the process, the error is the old one."""
    monkeypatch.setattr(client, "_process_lease", None)

    def worker():
        with pytest.raises(SupervisorError, match="no fleet-testkit lease is active"):
            spawn.run([sys.executable, "-c", "pass"])
        return True

    assert _in_worker(worker)


def test_given_a_thread_local_lease_when_the_process_lease_is_absent_then_that_thread_still_spawns(
    monkeypatch,
):
    """The thread-local binding wins and is sufficient on its own, as before the fix."""
    monkeypatch.setattr(client, "_process_lease", None)
    result = spawn.run([sys.executable, "-c", "print('bound')"], timeout=60)
    assert result.returncode == 0
    assert result.stdout.strip() == "bound"


def test_given_many_workers_spawning_at_once_then_every_group_is_registered_and_reaped():
    """Concurrent fallback spawns neither lose a registration nor leave one live."""
    main_lease = client.require_current()
    count = 8
    barrier = threading.Barrier(count)

    def worker(index: int):
        barrier.wait(timeout=60)
        return spawn.run(
            [sys.executable, "-c", "import sys; print(sys.argv[1])", str(index)],
            timeout=120,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        results = list(pool.map(worker, range(count)))

    assert [result.returncode for result in results] == [0] * count
    assert sorted(result.stdout.strip() for result in results) == sorted(
        str(index) for index in range(count)
    )
    assert main_lease.owned_live(nodeid=_this_nodeid()) == []


def test_requests_on_one_lease_never_overlap_across_threads():
    """The mechanism behind the concurrency case: the shared connection admits one request at a time."""
    lease = object.__new__(client.LeaseClient)
    lease._lock = threading.RLock()
    in_flight = 0
    overlaps: list[dict] = []
    guard = threading.Lock()

    class FakeConn:
        def request(self, message, fds=None):
            nonlocal in_flight
            with guard:
                in_flight += 1
                if in_flight > 1:
                    overlaps.append(message)
            time.sleep(0.005)
            with guard:
                in_flight -= 1
            return {"ok": True, "op": message["op"]}

    lease.conn = FakeConn()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(lambda _index: lease.stats(), range(32)))

    assert overlaps == [], overlaps
    assert len(replies) == 32
