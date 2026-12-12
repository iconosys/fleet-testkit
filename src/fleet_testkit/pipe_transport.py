"""Linux socket-denied transport, retaining kernel EOF leases and the external parent.

Private named pipes provide rendezvous for independently exec'd xdist workers.
Anonymous stdio pipes are reopened through procfs while the requester holds them
until the spawn reply. This is deliberately limited to pipes and /dev/null: reopening
a regular file would lose shared-offset semantics, and reopening a socket cannot work.
Normal hosts continue to use AF_UNIX and SCM_RIGHTS without these restrictions.
"""

from __future__ import annotations

import json
import os
import select
import stat
import uuid
from pathlib import Path

from .protocol import MAX_FDS, Conn, ProtocolError


def _write(fd: int, data: bytes) -> None:
    while data:
        count = os.write(fd, data)
        data = data[count:]


def _open_fifo(path: Path, flags: int) -> int:
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISFIFO(os.fstat(fd).st_mode):
        os.close(fd)
        raise ProtocolError("pipe transport endpoint is not a FIFO")
    os.set_blocking(fd, True)
    return fd


def _remove_abandoned_rendezvous(directory: Path) -> None:
    """Only known FIFOs in this supervisor's private rendezvous directory may be removed."""
    found = directory.lstat()
    if not stat.S_ISDIR(found.st_mode) or found.st_uid != os.getuid():
        return
    contents = list(directory.iterdir())
    if any(
        p.name not in {"request", "reply"} or not stat.S_ISFIFO(p.lstat().st_mode)
        for p in contents
    ):
        return
    for path in contents:
        path.unlink()
    directory.rmdir()


class PipeConn(Conn):
    """The same request protocol over two pipes; only the owner holds a request writer."""

    def __init__(self, read_fd: int, write_fd: int, directory: Path):
        self.read_fd = read_fd
        self.write_fd = write_fd
        self.directory = directory
        self._buf = b""
        self._paths = {
            directory / name: (found.st_dev, found.st_ino)
            for name in ("request", "reply")
            for found in [(directory / name).lstat()]
        }

    def fileno(self) -> int:
        return self.read_fd

    def send(self, message: dict, fds: list[int] | None = None) -> None:
        import fcntl  # only used by the Linux fallback

        descriptors = []
        if len(fds or []) > MAX_FDS:
            raise ProtocolError("too many pipe transport descriptors")
        for fd in fds or []:
            found = os.fstat(fd)
            if not stat.S_ISFIFO(found.st_mode) and (found.st_dev, found.st_ino) != (
                os.stat(os.devnull).st_dev,
                os.stat(os.devnull).st_ino,
            ):
                raise ProtocolError(
                    "pipe transport supports only pipe and /dev/null descriptors"
                )
            descriptors.append(
                {
                    "pid": os.getpid(),
                    "fd": fd,
                    "dev": found.st_dev,
                    "ino": found.st_ino,
                    "flags": fcntl.fcntl(fd, fcntl.F_GETFL)
                    & (os.O_ACCMODE | os.O_NONBLOCK),
                }
            )
        frame = {**message, "_pipe_fds": descriptors}
        _write(self.write_fd, (json.dumps(frame, default=str) + "\n").encode())

    def recv(self) -> tuple[dict | None, list[int]]:
        while b"\n" not in self._buf:
            data = os.read(self.read_fd, 65536)
            if not data:
                return None, []
            self._buf += data
        line, _, self._buf = self._buf.partition(b"\n")
        message = json.loads(line)
        descriptors = message.pop("_pipe_fds", [])
        if len(descriptors) > MAX_FDS:
            raise ProtocolError("too many pipe transport descriptors")
        fds = []
        try:
            for entry in descriptors:
                pid, number = int(entry["pid"]), int(entry["fd"])
                flags = int(entry["flags"]) & (os.O_ACCMODE | os.O_NONBLOCK)
                fd = os.open(f"/proc/{pid}/fd/{number}", flags | os.O_NONBLOCK)
                fds.append(fd)
                found = os.fstat(fd)
                if (found.st_dev, found.st_ino) != (entry["dev"], entry["ino"]):
                    raise ProtocolError(
                        "pipe descriptor identity changed before transfer"
                    )
                if not stat.S_ISFIFO(found.st_mode) and (
                    found.st_dev,
                    found.st_ino,
                ) != (os.stat(os.devnull).st_dev, os.stat(os.devnull).st_ino):
                    raise ProtocolError(
                        "pipe transport supports only pipe and /dev/null descriptors"
                    )
                os.set_blocking(fd, not bool(flags & os.O_NONBLOCK))
            return message, fds
        except BaseException:
            for fd in fds:
                os.close(fd)
            raise

    def close(self) -> None:
        for name in ("read_fd", "write_fd"):
            fd = getattr(self, name)
            if fd is not None:
                os.close(fd)
                setattr(self, name, None)
        # Either peer may close first. Only remove the FIFO inodes this connection opened.
        for path, expected in self._paths.items():
            try:
                found = path.lstat()
                if (
                    stat.S_ISFIFO(found.st_mode)
                    and (found.st_dev, found.st_ino) == expected
                ):
                    path.unlink()
            except FileNotFoundError:
                pass
        try:
            self.directory.rmdir()  # refuses any unexpected contents
        except (FileNotFoundError, OSError):
            pass


class PipeListener:
    def __init__(self, path: Path):
        path.mkdir(mode=0o700)
        self.path = path / "connect"
        os.mkfifo(self.path, 0o600)
        self.fd = _open_fifo(self.path, os.O_RDWR)
        self.identity = os.fstat(self.fd)
        self._buf = b""

    def fileno(self) -> int:
        return self.fd

    def accept(self) -> list[PipeConn]:
        self._buf += os.read(self.fd, 4096)
        connections = []
        while b"\n" in self._buf:
            token, _, self._buf = self._buf.partition(b"\n")
            if len(token) != 32 or any(c not in b"0123456789abcdef" for c in token):
                continue
            directory = self.path.parent / token.decode("ascii")
            read_fd = write_fd = None
            conn = None
            try:
                read_fd = _open_fifo(directory / "request", os.O_RDONLY)
                # Nonblocking open: a client killed before rendezvous must never stall peers.
                write_fd = _open_fifo(directory / "reply", os.O_WRONLY)
                conn = PipeConn(read_fd, write_fd, directory)
                conn.send({"ok": True})  # writer exists; client may now read normally
                connections.append(conn)
            except OSError:
                if conn is not None:
                    conn.close()
                else:
                    for fd in (read_fd, write_fd):
                        if fd is not None:
                            os.close(fd)
                    if directory.exists():
                        _remove_abandoned_rendezvous(directory)
        return connections

    def close(self) -> None:
        os.close(self.fd)
        found = self.path.lstat()
        if stat.S_ISFIFO(found.st_mode) and (found.st_dev, found.st_ino) == (
            self.identity.st_dev,
            self.identity.st_ino,
        ):
            self.path.unlink()
        # A client can die between creating its FIFOs and announcing them. The
        # containing directory belongs to this run, and only exact protocol entries
        # are eligible; unexpected contents are retained for diagnosis.
        for path in self.path.parent.iterdir():
            if len(path.name) == 32 and all(c in "0123456789abcdef" for c in path.name):
                _remove_abandoned_rendezvous(path)
        try:
            self.path.parent.rmdir()
        except OSError:
            pass


def connect(path: Path) -> PipeConn:
    # The client uses the same uid/mode/symlink check as the socket rendezvous base.
    from .client import _refuse_unless_private

    _refuse_unless_private(path)
    directory = path / uuid.uuid4().hex
    directory.mkdir(mode=0o700)
    read_fd = write_fd = None
    conn = None
    try:
        for name in ("request", "reply"):
            os.mkfifo(directory / name, 0o600)
        read_fd = _open_fifo(directory / "reply", os.O_RDONLY)
        write_fd = _open_fifo(directory / "request", os.O_RDWR)
        conn = PipeConn(read_fd, write_fd, directory)
        # A single atomic write below PIPE_BUF lets many workers rendezvous safely.
        fd = os.open(path / "connect", os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        try:
            os.write(fd, (directory.name + "\n").encode())
        finally:
            os.close(fd)
        if not select.select([read_fd], [], [], 10)[0]:
            raise ProtocolError(
                "supervisor did not accept pipe lease within 10 seconds"
            )
        message, _ = conn.recv()
        if message != {"ok": True}:
            raise ProtocolError("supervisor closed before accepting pipe lease")
        # O_RDWR only bootstraps rendezvous without blocking on a reader. Once the
        # supervisor acknowledged its read end, drop our temporary reader: retaining
        # it would mask peer death and let a large write block forever on our own FIFO.
        conn.write_fd = _open_fifo(directory / "request", os.O_WRONLY)
        os.close(write_fd)
        return conn
    except BaseException:
        if conn is not None:
            conn.close()
        else:
            for fd in (read_fd, write_fd):
                if fd is not None:
                    os.close(fd)
            _remove_abandoned_rendezvous(directory)
        raise
