"""Failure paths of real FIFO connections, without requiring a socket listener."""

from __future__ import annotations

import os
import sys
import textwrap

import pytest

from fleet_testkit.pipe_transport import PipeListener

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux pipe transport")


BROKEN_PEER = """
import pathlib
import sys
import threading
from fleet_testkit.pipe_transport import PipeListener, connect

path = pathlib.Path(sys.argv[1]) / 'rendezvous'
listener = PipeListener(path)
accepted = []
thread = threading.Thread(target=lambda: accepted.extend(listener.accept()))
thread.start()
conn = connect(path)
thread.join(5)
assert not thread.is_alive()
accepted[0].close()
listener.close()
try:
    conn.send({'bulk': 'x' * 1000000})
except BrokenPipeError:
    print('peer death detected')
else:
    raise AssertionError('writing to a dead peer succeeded')
finally:
    conn.close()
"""


def test_dead_supervisor_cannot_leave_a_large_request_blocked(managed_run, tmp_path):
    result = managed_run(
        [sys.executable, "-c", textwrap.dedent(BROKEN_PEER), str(tmp_path)], timeout=5
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "peer death detected\n"


def test_listener_cleans_client_killed_before_rendezvous(tmp_path):
    path = tmp_path / "rendezvous"
    listener = PipeListener(path)
    directory = path / ("a" * 32)
    directory.mkdir(mode=0o700)
    os.mkfifo(directory / "request", 0o600)
    os.mkfifo(directory / "reply", 0o600)
    try:
        fd = os.open(listener.path, os.O_WRONLY)
        try:
            os.write(fd, (directory.name + "\n").encode())
        finally:
            os.close(fd)
        assert listener.accept() == []
        assert not directory.exists()
    finally:
        listener.close()
    assert not path.exists()


def test_listener_retains_unexpected_contents_at_shutdown(tmp_path):
    path = tmp_path / "rendezvous"
    listener = PipeListener(path)
    directory = path / ("a" * 32)
    directory.mkdir(mode=0o700)
    evidence = directory / "unexpected"
    evidence.write_text("retain me")
    listener.close()
    assert evidence.read_text() == "retain me"


def test_sender_refuses_regular_file_descriptors_without_closing_them(tmp_path):
    from fleet_testkit.pipe_transport import PipeConn
    from fleet_testkit.protocol import ProtocolError

    os.mkfifo(tmp_path / "request", 0o600)
    os.mkfifo(tmp_path / "reply", 0o600)
    r, w = os.pipe()
    conn = PipeConn(r, w, tmp_path)
    try:
        with (tmp_path / "regular").open("w+b") as file:
            with pytest.raises(ProtocolError, match="only pipe and /dev/null"):
                conn.send({"op": "spawn"}, [file.fileno()])
            file.write(b"still open")
            file.seek(0)
            assert file.read() == b"still open"
    finally:
        conn.close()
