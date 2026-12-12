"""Client side of the lease protocol: start the supervisor, hold a lease.

The lease is an open IPC descriptor, not a heartbeat and not a pid file. If this process
is ``SIGKILL``ed, the kernel closes it, the supervisor sees EOF, and
cleanup happens with no cooperation from here — which is the only arrangement
that survives the failure mode that produced 80 orphans.
"""

from __future__ import annotations

import getpass
import json
import os
import re
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path

from .ledger import state_dir
from .protocol import Conn, SupervisorError

ENV_SOCKET = "FLEET_TESTKIT_SOCKET"
ENV_RUN_ID = "FLEET_TESTKIT_RUN_ID"

# Refuse a socket path at this many bytes or more. Deliberately below the real
# sun_path ceilings -- 104 on macOS, 108 on Linux -- so the check trips with margin
# on the tighter platform rather than at the exact limit of the looser one.
_MAX_SOCKET_PATH_BYTES = 100

_local = threading.local()

# The process-wide binding behind the thread-local one.
# The plugin binds the lease on the thread that ran `pytest_configure`; a test that
# drives spawns from a ThreadPoolExecutor worker therefore found no lease at all and the
# lease migration had to leave every such site raw. The thread is an implementation
# detail of the test, not a different owner, so a thread with no binding of its own
# uses the process's lease. `set_current` writes both; `current` reads the thread's
# first so an explicit per-thread binding (a nested run's own lease) still wins.
_process_lease: LeaseClient | None = None
_process_lease_lock = threading.Lock()


class SupervisorStartError(RuntimeError):
    pass


def runtime_dir(run_id: str) -> Path:
    return state_dir() / "runs" / run_id


def _socket_base() -> Path:
    """Per-user base directory for the supervisor socket.

    Deliberately NOT ``tempfile.gettempdir()`` on POSIX. On macOS that resolves to
    a long per-user ``/var/folders/.../T`` path, and ``sun_path`` is only 104 bytes
    there, so adopting it would reintroduce the very overflow that
    ``socket_path_for`` guards against below. ``/tmp`` is short and writable on
    every POSIX host, so POSIX keeps the original path verbatim.

    Windows has no ``os.getuid`` at all -- the attribute is absent, so the previous
    unconditional call raised ``AttributeError`` during pytest startup and the
    plugin aborted the whole run with "could not start its supervisor", making the
    suite uncollectable and blocking every push from that host. It also has no
    guaranteed ``/tmp``. There it uses the platform temp dir, which is already
    per-user, keyed by username for parity with the uid scoping.
    """
    getuid = getattr(os, "getuid", None)
    if getuid is not None:
        return Path("/tmp") / f"fpg-{getuid()}"
    try:
        user = getpass.getuser()
    except Exception:  # no pwd module and no USERNAME/USER in env
        user = ""
    safe_user = re.sub(r"[^A-Za-z0-9._-]", "_", user or "unknown")
    return Path(tempfile.gettempdir()) / f"fpg-{safe_user}"


def _refuse_unless_private(base: Path) -> None:
    """Refuse a socket directory another local user could have planted.

    ``mkdir(exist_ok=True)`` accepts a directory that already exists, and the
    supervisor runs whatever a connected peer asks it to spawn, so a ``/tmp/fpg-<uid>``
    created first by someone else would let them run commands as this user. ``lstat``
    so a symlink is refused rather than followed. Windows has no uid and no POSIX
    mode bits, and its base is already under the per-user temp dir, so it is skipped.
    """
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return
    st = os.lstat(base)
    if not stat.S_ISDIR(st.st_mode):
        problem = "is not a directory (a symlink is refused, not followed)"
    elif st.st_uid != getuid():
        problem = f"is owned by uid {st.st_uid}, not {getuid()}"
    elif stat.S_IMODE(st.st_mode) & 0o077:
        problem = f"has mode {stat.S_IMODE(st.st_mode):04o}, not 0700"
    else:
        return
    raise SupervisorStartError(
        f"supervisor socket directory {base} {problem}; refusing it because another "
        "local user could reach the supervisor through it"
    )


def socket_path_for(run_id: str) -> Path:
    """A socket path short enough for AF_UNIX.

    ``sockaddr_un.sun_path`` is 104 bytes on macOS and 108 on Linux, and the
    fleet's pytest tmp roots alone are longer than that. The socket therefore
    does NOT live beside the ledger: the ledger is durable state that tests
    redirect, while this is an ephemeral rendezvous point that only has to be
    short and unguessable.
    """
    override = os.environ.get("FLEET_TESTKIT_SOCKET_DIR")
    base = Path(override) if override else _socket_base()
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    _refuse_unless_private(base)
    candidate = base / f"{run_id[:12]}.sock"
    if len(str(candidate).encode()) >= _MAX_SOCKET_PATH_BYTES:
        raise SupervisorStartError(
            f"supervisor socket path is too long for AF_UNIX: {candidate} "
            "(set FLEET_TESTKIT_SOCKET_DIR to a shorter directory)"
        )
    return candidate


def start_supervisor(
    run_id: str | None = None,
    grace: float | None = None,
    *,
    protect_hook: str | None = None,
    protect_when_env: str | None = None,
) -> tuple[str, Path]:
    """Launch the supervisor and block until its socket or FIFO rendezvous is ready.

    Blocking on the readiness pipe is not politeness — returning before the
    socket exists would let the first spawn race the supervisor's own startup,
    and a spawn that the supervisor has not seen is exactly an unowned process.
    """
    run_id = run_id or uuid.uuid4().hex
    directory = runtime_dir(run_id)
    directory.mkdir(parents=True, exist_ok=True)
    sock_path = socket_path_for(run_id)

    read_fd, write_fd = os.pipe()
    argv = [
        sys.executable,
        "-m",
        "fleet_testkit.supervisor_main",
        "--run-id",
        run_id,
        "--socket",
        str(sock_path),
        "--ready-fd",
        str(write_fd),
    ]
    if grace is not None:
        argv += ["--grace", str(grace)]
    if protect_hook is not None:
        argv += ["--protect-hook", protect_hook]
    if protect_when_env is not None:
        argv += ["--protect-when-env", protect_when_env]
    try:
        proc = subprocess.Popen(
            argv,
            pass_fds=(write_fd,),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=(directory / "supervisor.err").open("wb"),
            # Its own session: a signal aimed at the pytest process group, or at
            # the controller's group, must not reach the thing that cleans up
            # after the controller dies.
            start_new_session=True,
        )
    finally:
        os.close(write_fd)
    with os.fdopen(read_fd, "r") as ready:
        line = ready.readline()
    if not line.strip():
        proc.poll()
        err = ""
        try:
            err = (directory / "supervisor.err").read_text(errors="replace")[-2000:]
        except OSError:
            pass
        raise SupervisorStartError(
            f"supervisor exited before it was ready (rc={proc.returncode}): {err}"
        )
    json.loads(line)
    return run_id, sock_path


class LeaseClient:
    """One lease. Owns nothing directly — the supervisor owns every payload."""

    def __init__(self, sock_path: Path, role: str, worker_id: str | None = None):
        self.sock_path = Path(sock_path)
        self.role = role
        self.worker_id = worker_id
        # One connection, so one request in flight at a time. `Conn.request` sends a
        # frame and reads the next reply off the socket; two threads sharing the lease
        # (the process-wide fallback below) would otherwise interleave their frames and
        # each read the other's reply. Re-entrant so `close` can say goodbye while a
        # caller higher on the same thread holds it.
        self._lock = threading.RLock()
        if self.sock_path.is_dir():
            from .pipe_transport import connect

            self.conn = connect(self.sock_path)
        else:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(str(self.sock_path))
            self.conn = Conn(sock)
        reply = self._request({"op": "hello", "role": role, "worker_id": worker_id})
        self.lease_id = reply["lease_id"]
        self.supervisor_pid = reply["supervisor_pid"]
        self.closed = False

    def _request(self, message: dict, fds: list[int] | None = None) -> dict:
        """Every wire call goes through here, serialised on the lease's lock.

        A `wait` holds the lock for as long as the supervisor takes to answer, so
        concurrent threads serialise behind a long wait; `run()` reads its pipes to
        EOF before it waits, so for the managed-run path that interval is the
        payload's exit, not its runtime.
        """
        with self._lock:
            return self.conn.request(message, fds=fds)

    # -------------------------------------------------------------- operations

    def spawn(self, argv, cwd=None, env=None, nodeid=None, fds=None) -> dict:
        """Ask the supervisor to create a process. ``env`` IS REQUIRED.

        This is the wire call, not the API: ``env`` is forwarded as given, and the
        supervisor refuses a message whose ``env`` is not a mapping, so ``None``
        here raises :class:`~fleet_testkit.protocol.SupervisorError`. That is
        deliberate -- the requester owns the payload's environment and the
        supervisor owns only its lifetime, so there is no default for the
        supervisor to supply. Callers want :func:`fleet_testkit.spawn.popen`,
        which resolves ``env=None`` to this process's environment at call time.
        """
        return self._request(
            {
                "op": "spawn",
                "argv": [str(part) for part in argv],
                "cwd": str(cwd) if cwd else None,
                "env": env,
                "nodeid": nodeid,
            },
            fds=fds,
        )

    def poll(self, handle_id: str) -> dict:
        return self._request({"op": "poll", "handle_id": handle_id})

    def wait(self, handle_id: str, timeout: float | None = None) -> dict:
        return self._request({"op": "wait", "handle_id": handle_id, "timeout": timeout})

    def signal(self, handle_id: str, sig: int) -> dict:
        return self._request(
            {"op": "signal", "handle_id": handle_id, "signal": int(sig)}
        )

    def owned_live(self, nodeid=None, worker_id=None) -> list[dict]:
        return self._request(
            {"op": "owned_live", "nodeid": nodeid, "worker_id": worker_id}
        )["live"]

    def reap(
        self, nodeid=None, worker_id=None, handle_id=None, reason="teardown"
    ) -> list[dict]:
        return self._request(
            {
                "op": "reap",
                "nodeid": nodeid,
                "worker_id": worker_id,
                "handle_id": handle_id,
                "reason": reason,
            }
        )["forced"]

    def stats(self) -> dict:
        return self._request({"op": "stats"})

    def arm_worktree_sweep(self, spec: dict) -> dict:
        """Tell the supervisor what to sweep when this run ends.

        The spec is built by the requester, not here and not there: only the pytest process
        knows its own ``config.rootpath`` and its own scratch roots, and only the supervisor
        is still alive to act on them after a ``SIGKILL``.
        """
        return self.conn.request({"op": "arm_worktree_sweep", "spec": spec})

    def close(self, orderly: bool = True) -> None:
        if self.closed:
            return
        self.closed = True
        if orderly:
            try:
                self._request({"op": "bye"})
            except (SupervisorError, OSError, RuntimeError):
                pass
        self.conn.close()


# ------------------------------------------------------------- ambient binding


def set_current(lease: LeaseClient | None) -> None:
    """Bind ``lease`` for this thread AND for the process.

    Called by the plugin on the thread that configured the run. The process-wide
    half is what a worker thread falls back to in :func:`current`; clearing with
    ``None`` clears both, so a session that has closed its lease leaves nothing
    behind for a late thread to spawn through.
    """
    global _process_lease
    _local.lease = lease
    with _process_lease_lock:
        _process_lease = lease


def current() -> LeaseClient | None:
    """This thread's lease, else the process's, else ``None``."""
    lease = getattr(_local, "lease", None)
    if lease is not None:
        return lease
    with _process_lease_lock:
        return _process_lease


def require_current() -> LeaseClient:
    lease = current()
    if lease is None:
        raise SupervisorError(
            "no fleet-testkit lease is active in this process. Managed spawn "
            "is only available while the pytest plugin is loaded — run pytest with "
            "-p fleet_testkit."
        )
    return lease
