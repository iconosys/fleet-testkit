"""A request interrupted before its reply leaves the lease lost, never desynced.

Replies are matched to requests only by their order on the stream. A KeyboardInterrupt
inside a long ``wait`` used to leave that reply unread, so the next request on the lease
(the session sweep's ``reap``) read the ``wait`` reply as its own and raised
``KeyError: 'forced'``. Each test starts a real supervisor from this process and
interrupts a real ``wait`` with SIGALRM while the client blocks on the reply.
"""

from __future__ import annotations

import os
import signal
import sys
import time

import pytest
from fleet_testkit import client, policy
from fleet_testkit.protocol import ProtocolError

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX supervisor and SIGALRM only"
)

SHUTDOWN_BOUND = 60.0


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


@pytest.fixture
def lease(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(tmp_path / "state"))
    with policy.sanctioned():
        _run_id, sock_path = client.start_supervisor()
    held = client.LeaseClient(sock_path, role="run")
    try:
        yield held
    finally:
        held.close()
        deadline = time.monotonic() + SHUTDOWN_BOUND
        while sock_path.exists():
            assert time.monotonic() < deadline, "the supervisor never shut down"
            time.sleep(0.05)


def _interrupted_wait(lease) -> None:
    payload = lease.spawn(
        [sys.executable, "-c", "import time; time.sleep(30)"], env=dict(os.environ)
    )
    previous = signal.signal(signal.SIGALRM, _interrupt)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        with pytest.raises(KeyboardInterrupt):
            lease.wait(payload["handle_id"], timeout=2.0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def test_given_a_wait_interrupted_before_its_reply_when_the_sweep_reaps_then_it_reports_the_lease_lost(
    lease,
):
    _interrupted_wait(lease)

    with pytest.raises(ProtocolError, match="abandoned during 'wait'"):
        lease.reap(reason="session_sweep")


def test_given_an_abandoned_lease_when_closed_then_close_completes_without_raising(
    lease,
):
    _interrupted_wait(lease)

    lease.close()

    assert lease.closed
