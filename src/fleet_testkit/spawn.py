"""The mandatory spawn helper.

There is deliberately no process-creation primitive here. This module asks the
supervisor to create the process; the supervisor is the payload's real parent,
it puts the payload in a dedicated session before exec, and it has already
registered the process-group identity by the time this module returns a handle
to the caller.

That ordering is the whole design. Spawning locally and telling the supervisor
afterwards leaves a window in which a kill produces an unowned process, which is
the class of bug that put 80 orphans on this machine.

The supervisor being the parent does NOT make it the source of the payload's
environment. It owns the payload's lifetime; this module owns the payload's
environment, and resolves it HERE, in the requesting process, because that is the
only process that knows it. ``env=None`` therefore means this process's
environment at call time, exactly as in ``subprocess``, and an explicit mapping is
the child's entire environment, passed verbatim. The supervisor refuses a message
with no environment rather than substituting its own.
"""

from __future__ import annotations

import os
import selectors
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from . import client, policy, residue

# How long the timeout path keeps reading after the group has been reaped. A reaped group
# releases the write ends, so EOF normally arrives at once; the bound exists for the case
# where a process ESCAPED the group and still holds one, which is precisely the case that
# must not turn the timeout path into a second permanent hang.
_POST_REAP_DRAIN_SECS = 2.0
_READ_CHUNK = 65536
# How often a stall-watched run looks at its process group, at most.
_STALL_SAMPLE_SECS = 1.0


_TAIL_BYTES = 4096


def _tail(text: str | None) -> str:
    """The last ``_TAIL_BYTES`` of a captured stream, marked when it was cut."""
    if not text:
        return "(none)"
    raw = text.encode("utf-8", "replace")
    if len(raw) <= _TAIL_BYTES:
        return text
    return "...[truncated]" + raw[-_TAIL_BYTES:].decode("utf-8", "replace")


def group_snapshot(
    pgid: int, *, procfs_root: Path = Path("/proc")
) -> list[dict] | None:
    """Pid, state and args of every live member of a process group.

    From ``/proc`` where it exists, otherwise from Darwin's libproc, which gives the
    kernel's ``p_comm`` in place of argv (see ``residue``). ``None`` where neither can be
    read, so a caller can tell "no survivors" from "could not look". Taken before the reap
    on the timeout path, because the reap is what removes the evidence of which process was
    still holding the run.

    An inventory, not an identity lookup: it reads state and pgid and no start-time field, so
    it is registered as ``procfs-only-inventory`` in
    ``tests/test_start_identity_ladder_inventory.py``. ``procfs_root`` is the seam
    that gate requires, so the ``None`` branch is drivable from a host that has ``/proc``.
    """
    if not (procfs_root / "self").is_dir():
        return residue.libproc_group_snapshot(pgid)
    members = []
    for entry in os.listdir(procfs_root):
        if not entry.isdigit():
            continue
        try:
            with open(procfs_root / entry / "stat", "rb") as handle:
                fields = (
                    handle.read().decode("utf-8", "replace").rsplit(")", 1)[1].split()
                )
            if int(fields[2]) != pgid:
                continue
            with open(procfs_root / entry / "cmdline", "rb") as handle:
                args = (
                    handle.read()
                    .replace(b"\0", b" ")
                    .decode("utf-8", "replace")
                    .strip()
                )
        except (OSError, IndexError, ValueError):
            continue  # exited between listdir and read
        members.append({"pid": int(entry), "state": fields[0], "args": args})
    return sorted(members, key=lambda member: member["pid"])


class ManagedTimeout(RuntimeError):
    """A managed process outlived its timeout. The group has been reaped.

    The message carries the tail of whatever the child wrote and the group members that were
    still alive when the clock ran out, so a timeout that cannot be reproduced still says what
    the child was doing.
    """

    def __init__(self, argv, timeout, stdout=None, stderr=None, survivors=None):
        message = self._headline(argv, timeout)
        if stdout is not None or stderr is not None or survivors is not None:
            message += (
                f"\n--- stdout (last {_TAIL_BYTES} bytes) ---\n{_tail(stdout)}"
                f"\n--- stderr (last {_TAIL_BYTES} bytes) ---\n{_tail(stderr)}"
                f"\n--- process group at timeout, before reap ---\n{_render(survivors)}"
            )
        super().__init__(message)
        self.argv = argv
        self.timeout = timeout
        self.stdout = stdout
        self.stderr = stderr
        self.survivors = survivors

    @staticmethod
    def _headline(argv, timeout) -> str:
        return f"managed process exceeded {timeout}s: {argv}"


class ManagedStall(ManagedTimeout):
    """A managed process made no progress for its whole stall window. The group has been reaped.

    Progress is a new member in the process group or new output. A slow host delays both, but
    a payload that is still working keeps producing them; a hung one produces neither.
    """

    @staticmethod
    def _headline(argv, timeout) -> str:
        return (
            f"managed process made no progress for {timeout}s (no new process in its "
            f"group, no new output): {argv}"
        )


def _render(survivors) -> str:
    if survivors is None:
        return "(unavailable: no process table to read)"
    if not survivors:
        return "(no members left)"
    return "\n".join(
        f"pid={m['pid']} state={m['state']} args={m['args']}" for m in survivors
    )


class ManagedProcess:
    """A ``Popen``-shaped handle on a process this process is not the parent of."""

    def __init__(
        self, lease, info, argv, stdout_fd=None, stderr_fd=None, stdin_fd=None
    ):
        self._lease = lease
        self._info = info
        self.args = argv
        self.handle_id = info["handle_id"]
        self.pid = info["pid"]
        self.pgid = info["pgid"]
        self.start_token = info.get("start_token")
        self.returncode = None
        self._stdout_fd = stdout_fd
        self._stderr_fd = stderr_fd
        self._stdin_fd = stdin_fd
        self._captured = None
        self._out_chunks: list[bytes] = []
        self._err_chunks: list[bytes] = []
        self._stdin_pending = b""

    def poll(self):
        reply = self._lease.poll(self.handle_id)
        self.returncode = reply["returncode"]
        return self.returncode

    def wait(self, timeout: float | None = None):
        reply = self._lease.wait(self.handle_id, timeout=timeout)
        if reply.get("timeout"):
            raise ManagedTimeout(self.args, timeout)
        self.returncode = reply["returncode"]
        return self.returncode

    def terminate(self) -> None:
        """TERM the whole group, not the leader alone — a Bash payload's `sleep`
        grandchildren are separate processes and outlive a bare-pid signal."""
        self._lease.signal(self.handle_id, 15)

    def kill(self) -> None:
        self._lease.signal(self.handle_id, 9)

    def reap(self, reason: str = "explicit") -> list[dict]:
        """TERM → grace → KILL the group and wait the direct child."""
        return self._lease.reap(handle_id=self.handle_id, reason=reason)

    def close(self) -> None:
        """Close this process's ends of the payload's pipes; unread output is dropped.

        A reap ends the payload, not the pipes: without this, a teardown that reaps and
        moves on leaves two descriptors per captured payload open in the test process.
        """
        self._close_all()

    def communicate(
        self, timeout: float | None = None, stall_timeout: float | None = None
    ) -> tuple[str, str]:
        """Read the payload's output to EOF, then collect its exit status.

        ``stall_timeout`` bounds how long the payload may go WITHOUT PROGRESS, where
        ``timeout`` bounds its whole run. Progress is a process-group member this handle has
        not seen before, or new output. It exists because a fixed wall-clock budget cannot
        tell a slow host from a hang: on a loaded Mac a correct Bash script that spawns a
        hundred short commands outlasted 60 s and was reaped with no output,
        while a hung one holds the same processes and writes nothing, and is still reaped
        once the window passes. Where the process table cannot be read, only output counts,
        so a quiet payload there is bounded by ``timeout`` alone rather than by a stall
        that cannot be observed.

        The read comes FIRST and runs CONCURRENTLY with the payload, which is the whole
        point of this method's shape. It used to `wait()` and then read: a capture pipe
        holds exactly 64 KiB (measured on macOS: 65536 bytes went through, 65537
        deadlocked), so as soon as a payload produced more than that it blocked in
        `write()` while this process blocked in `wait()` -- and since `run()` defaults to
        `timeout=None`, the deadlock was permanent and emitted nothing at all: no output,
        no diagnostic, no reap. A `git ls-files` over this repo (~120 KB) hung a test run
        for eight minutes with a blank terminal. A sandbox launcher that already drains its
        pipes through a deadlined selector loop; this is the same shape, in the helper the
        spawn policy makes mandatory.
        """
        if self._captured is not None:
            return self._captured
        deadline = None if timeout is None else time.monotonic() + timeout
        outcome = self._pump(deadline, stall_timeout)
        if outcome == "stall":
            self._timed_out(stall_timeout, stalled=True)
        if outcome:
            self._timed_out(timeout)
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            # Output reached EOF but the clock is already spent, so there is no interval
            # left to wait in. Going through wait(0) would ask the supervisor to
            # distinguish "no wait" from "wait forever"; decide it here instead.
            self._timed_out(timeout)
        try:
            self.wait(timeout=remaining)
        except ManagedTimeout:
            self._timed_out(timeout)
        self._captured = self._text()
        return self._captured

    def _timed_out(self, timeout: float | None, *, stalled: bool = False) -> None:
        """Reap the group, keep whatever output arrived, and raise. Never returns."""
        survivors = group_snapshot(self.pgid)
        self.reap(reason="timeout")
        self._pump(time.monotonic() + _POST_REAP_DRAIN_SECS)
        self._close_all()
        self._captured = self._text()
        error = ManagedStall if stalled else ManagedTimeout
        raise error(self.args, timeout, *self._captured, survivors=survivors)

    def _pump(
        self, deadline: float | None, stall_timeout: float | None = None
    ) -> str | None:
        """Move bytes in both directions until every pipe is closed.

        Returns None at EOF, ``"timeout"`` past ``deadline`` and ``"stall"`` once
        ``stall_timeout`` passes with no progress (see :meth:`communicate`).

        Bytes accumulate ON THE HANDLE rather than in a local, so the timeout path can
        pump again after the reap and add to what already arrived instead of discarding
        it -- a truncated capture is how this class of bug hides.
        """
        watch = None if stall_timeout is None else _ProgressWatch(self, stall_timeout)
        with selectors.DefaultSelector() as selector:
            self._register_pipes(selector)
            while selector.get_map():
                wait_for = None
                if deadline is not None:
                    wait_for = deadline - time.monotonic()
                    if wait_for <= 0:
                        return "timeout"
                if watch is not None:
                    wait_for = watch.slice(wait_for)
                ready = selector.select(wait_for)
                for key, _events in ready:
                    self._service(selector, key)
                if watch is not None:
                    if watch.stalled():
                        return "stall"
                elif not ready:
                    return "timeout"
        return None

    def _register_pipes(self, selector: selectors.BaseSelector) -> None:
        """Register every pipe still open.

        `key.data` carries the destination chunk list for a readable pipe and `None` for
        stdin, which is what `_service` dispatches on -- a readiness event does not say
        which direction it is.
        """
        if self._stdout_fd is not None:
            selector.register(self._stdout_fd, selectors.EVENT_READ, self._out_chunks)
        if self._stderr_fd is not None:
            selector.register(self._stderr_fd, selectors.EVENT_READ, self._err_chunks)
        if self._stdin_fd is not None:
            if self._stdin_pending:
                selector.register(self._stdin_fd, selectors.EVENT_WRITE, None)
            else:
                self._close(self._stdin_fd)

    def _service(self, selector: selectors.BaseSelector, key) -> None:
        """Move what is ready on one pipe, and retire that pipe once it is finished.

        Both directions share the retire path deliberately: a pipe that is left
        registered after its end has been reached spins `select()` forever, and that is
        the same failure whichever direction reached its end.
        """
        if key.data is None:
            self._stdin_pending = _write_what_fits(key.fd, self._stdin_pending)
            if self._stdin_pending:
                return
            # Either delivered in full, or the payload exited and the write took EPIPE.
            # subprocess.communicate() swallows that same case.
        else:
            try:
                data = os.read(key.fd, _READ_CHUNK)
            except OSError:
                data = b""
            if data:
                key.data.append(data)
                return
        selector.unregister(key.fd)
        self._close(key.fd)

    def _text(self) -> tuple[str, str]:
        return (
            b"".join(self._out_chunks).decode("utf-8", "replace"),
            b"".join(self._err_chunks).decode("utf-8", "replace"),
        )

    def _close(self, fd: int) -> None:
        try:
            os.close(fd)
        except OSError:
            pass
        if fd == self._stdout_fd:
            self._stdout_fd = None
        elif fd == self._stderr_fd:
            self._stderr_fd = None
        elif fd == self._stdin_fd:
            self._stdin_fd = None

    def _close_all(self) -> None:
        for fd in (self._stdout_fd, self._stderr_fd, self._stdin_fd):
            if fd is not None:
                self._close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.reap(reason="context_exit")
        # Bounded, for the reason _POST_REAP_DRAIN_SECS gives: a context exit must not be
        # able to hang on a pipe an escaped process is still holding open.
        self._pump(time.monotonic() + _POST_REAP_DRAIN_SECS)
        self._close_all()
        return False


class _ProgressWatch:
    """When a handle's payload last made progress: a new group member or new output."""

    def __init__(self, handle: ManagedProcess, stall_timeout: float) -> None:
        self._handle = handle
        self._window = stall_timeout
        self._seen: set[int] = set()
        self._output = -1
        self._progress_at = time.monotonic()
        self._observe()

    def slice(self, wait_for: float | None) -> float:
        step = min(_STALL_SAMPLE_SECS, self._window)
        return step if wait_for is None else min(step, wait_for)

    def stalled(self) -> bool:
        self._observe()
        return time.monotonic() - self._progress_at >= self._window

    def _observe(self) -> None:
        output = sum(map(len, self._handle._out_chunks)) + sum(
            map(len, self._handle._err_chunks)
        )
        members = group_snapshot(self._handle.pgid)
        if members is None:
            fresh = False
        else:
            pids = {member["pid"] for member in members}
            fresh = not pids <= self._seen
            self._seen |= pids
        if fresh or output != self._output:
            self._progress_at = time.monotonic()
        self._output = output


def _write_what_fits(fd: int, data: bytes) -> bytes:
    """Write as much as the pipe accepts right now and return the remainder.

    The fd is left NON-BLOCKING, because the only other writer is `_pump`'s loop, which
    writes exactly once per readiness event and needs the same guarantee. A blocking
    `os.write` of more than 64 KiB is the mirror image of the capture deadlock: it parks
    this process inside `popen()` until a payload reads -- which a payload cannot do while
    it is itself blocked writing output nobody is reading yet.
    """
    os.set_blocking(fd, False)
    while data:
        try:
            sent = os.write(fd, data)
        except BlockingIOError:
            break
        except OSError:
            return b""  # EPIPE: the payload is gone and the rest is undeliverable.
        data = data[sent:]
    return data


@contextmanager
def _sanctioned():
    """Mark this thread's spawns as going through the managed path.

    The runtime spawn policy consults this. It exists so the policy can be
    unconditional about everything else: an unmarked process creation from a
    test path is a violation, full stop.
    """
    with policy.sanctioned():
        yield


def _require_str_mapping(env) -> None:
    """Reject a non-``str`` key or value the way ``subprocess.Popen`` would.

    HERE, in the requesting process, because the wire cannot. The spawn message is
    serialised with ``json.dumps(..., default=str)``, and JSON's own rules make the
    two halves fail differently and both badly: a non-``str`` KEY is coerced to a
    string silently, so ``{7: "seven"}`` reached the child as ``"7"`` and the caller
    was never told that "passed verbatim" had not happened (measured 2026-10-04 at
    21d6279c9 -- the spawn SUCCEEDED and the child held the coerced name); a
    non-``str`` VALUE survives as a JSON number and ``Popen`` rejects it in the
    SUPERVISOR, which surfaces as ``SupervisorError: TypeError: expected str, bytes
    or os.PathLike object, not int`` from another process, after a ledger record,
    pointing at no caller frame.

    So neither half is `subprocess` parity and the quiet one is the worse of the
    two. Raising before any message is sent gives the caller the same exception
    type, at the call site, and leaves nothing in the ledger to reconcile.
    """
    for key, value in env.items():
        if not isinstance(key, str):
            raise TypeError(
                f"spawn env keys must be str, got {type(key).__name__} {key!r}. "
                "The spawn message is JSON, which would coerce this key to a "
                "string silently rather than reject it the way subprocess.Popen "
                "does."
            )
        if not isinstance(value, str):
            raise TypeError(
                f"spawn env values must be str; {key!r} is "
                f"{type(value).__name__} {value!r}. An explicit env is passed to "
                "the child verbatim, so pass str(...) if that is what you mean."
            )


#: Set to ``1`` for a run that must exec an installed macOS app.
ENV_ALLOW_INSTALLED_APP = "FLEET_TESTKIT_ALLOW_INSTALLED_APP_LAUNCH"


class InstalledAppLaunchRefused(RuntimeError):
    """A test asked to exec a binary inside an installed macOS app without opting in."""


def installed_app_launch_allowed() -> bool:
    """True off macOS, or when this run set ``FLEET_TESTKIT_ALLOW_INSTALLED_APP_LAUNCH=1``."""
    return sys.platform != "darwin" or os.environ.get(ENV_ALLOW_INSTALLED_APP) == "1"


def installed_app_bundle(executable) -> str | None:
    """The installed ``.app`` that ``executable`` launches on macOS, or None.

    Only an app's own executable counts: one in a bundle's ``Contents/MacOS``, the
    directory LaunchServices launches from, including a helper app nested inside
    another. A command-line tool an app merely ships elsewhere in its bundle is not an
    app launch. Inside a git hook ``git`` resolves to
    ``/Applications/Xcode.app/Contents/Developer/usr/bin/git``, which must still run.

    Installed means the outermost bundle sits directly under ``/Applications``,
    ``/System/Applications`` or the account's own ``~/Applications``; a bundle a test
    builds in its scratch tree is not one. The account's home comes from the password
    database, not ``HOME``, because tests point ``HOME`` at scratch directories. A bare
    command name is resolved on ``PATH`` and every path through symlinks, so a link to
    the browser is still the browser.
    """
    if sys.platform != "darwin":
        return None
    text = os.fspath(executable)
    if os.sep not in text:
        text = shutil.which(text) or text
    path = Path(os.path.realpath(text))
    if path.parent.name != "MacOS" or path.parent.parent.name != "Contents":
        return None
    if not path.parent.parent.parent.name.endswith(".app"):
        return None
    import pwd  # noqa: PLC0415 - POSIX only; Windows has no pwd, and this branch is darwin-only

    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    for root in (
        Path("/Applications"),
        Path("/System/Applications"),
        home / "Applications",
    ):
        try:
            parts = path.relative_to(root).parts
        except ValueError:
            continue
        if parts and parts[0].endswith(".app"):
            return str(root / parts[0])
    return None


def _refuse_installed_app(argv) -> None:
    """Refuse a test spawn of an installed macOS app unless the run opted in.

    Every such exec checks the process in with LaunchServices under the app's own
    bundle id, and the Dock files it under recent applications when it quits. A
    headless browser is no exception: on macOS on 2026-10-24 a headless Edge got a
    LaunchServices entry and a headless Chrome typed ``BackgroundOnly`` still got a
    tile. The suite runs many times a day, so its browser launches kept refilling
    the developer's Dock with phantom Edge tiles.
    """
    bundle = installed_app_bundle(argv[0]) if argv else None
    if bundle is None or installed_app_launch_allowed():
        return
    raise InstalledAppLaunchRefused(
        f"refusing to exec {argv[0]!r}, which runs from the installed app {bundle}: on "
        "macOS every launch of an installed app leaves a tile in the Dock's recent "
        "applications, headless or not. Skip the test unless "
        f"spawn.installed_app_launch_allowed(), or set {ENV_ALLOW_INSTALLED_APP}=1 for a "
        "run that must reach the real app."
    )


def popen(
    argv,
    *,
    cwd=None,
    env=None,
    capture_output=True,
    stdin_data=None,
    nodeid=None,
    stdin_eof_at_spawn=False,
):
    """Start a managed process and return its handle.

    The handle is returned only after the supervisor has acknowledged that the
    process group exists and is registered to the owning test.

    ``env=None`` means THIS process's ``os.environ``, snapshotted at call time --
    ``subprocess`` semantics, and the only answer a caller can reason about (a
    value set through ``os.putenv`` alone is therefore not in it). An explicit
    mapping is the child's ENTIRE environment, must be ``str``-to-``str``, and has
    no key added or removed; for inherit-plus-overrides write
    ``{**os.environ, "X": "1"}``. See :func:`run` for both edges in full.

    A relative ``cwd`` is resolved HERE too, against the requester's directory at the
    moment of the call, as ``subprocess`` does. The supervisor's own directory is
    wherever the session was launched from, so forwarding it unchanged ran a test's
    ``cwd="."`` in the launching checkout instead of the test's directory.

    The snapshot is taken HERE, in the requesting process, because the requester
    is the only process that knows its own environment. It was once
    not taken at all and the supervisor forked with ITS environment -- a snapshot
    from before the test session published ``FLEET_TESTKIT_SOCKET`` and before any
    test body ran -- so a variable a test set at runtime was invisible to its own
    child and nothing failed. The supervisor now REFUSES a message carrying no
    environment, so that substitution is unreachable rather than merely unused.

    ``stdin_data`` reaches EOF when :meth:`ManagedProcess.communicate` starts, so a
    payload reading stdin stays live until then. ``stdin_eof_at_spawn=True`` instead
    puts the input in the pipe, and closes it, before the spawn request is sent, so
    the child starts with its whole input and EOF already waiting; only a remainder
    past the pipe's capacity is left for ``communicate()``. :func:`run` uses it: a
    hook reads its payload under ``read -t 2``, a clock that starts with the child,
    and delivering after the spawn reply let a loaded host's round trip exceed it, so
    the hook read nothing and failed open.
    """
    lease = client.require_current()
    _refuse_installed_app(list(argv))
    nodeid = nodeid or os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0] or None

    pass_fds: list[int] = []
    local_stdout = local_stderr = local_stdin = None
    data = None
    if stdin_data is not None:
        data = stdin_data.encode() if isinstance(stdin_data, str) else stdin_data
    with _sanctioned():
        if env is None:
            # AFTER require_current() above, so a caller with no lease still fails
            # with "no fleet-testkit lease is active" and nothing else; a plain dict
            # because the message is serialised to JSON and os.environ is not.
            env = dict(os.environ)
        else:
            # Same reason for the position: a lease-less caller must still see only
            # the lease error. `os.environ` needs no check -- it cannot hold a
            # non-str -- so only an explicit mapping is validated.
            _require_str_mapping(env)
        if cwd is not None:
            cwd = os.path.abspath(cwd)
        if data is not None:
            r, w = os.pipe()
            pass_fds.append(r)
            local_stdin = w
            if stdin_eof_at_spawn:
                data = _write_what_fits(w, data)
                if not data:
                    os.close(w)
                    local_stdin = None
        else:
            pass_fds.append(_devnull_fd())
        if capture_output:
            r_out, w_out = os.pipe()
            r_err, w_err = os.pipe()
            pass_fds += [w_out, w_err]
            local_stdout, local_stderr = r_out, r_err
        try:
            info = lease.spawn(argv, cwd=cwd, env=env, nodeid=nodeid, fds=pass_fds)
        finally:
            for fd in pass_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
    handle = ManagedProcess(
        lease, info, list(argv), local_stdout, local_stderr, local_stdin
    )
    if local_stdin is not None:
        # What fits goes now, so a small input behaves exactly as it did; anything past the
        # pipe's 64 KiB rides on the handle and leaves from communicate()'s loop, which is
        # reading the payload's output at the same time. A plain os.write() here blocked
        # forever on a large input, and could also short-write and truncate it silently.
        handle._stdin_pending = _write_what_fits(local_stdin, data)
    return handle


def _devnull_fd() -> int:
    return os.open(os.devnull, os.O_RDONLY)


def run(
    argv,
    *,
    cwd=None,
    env=None,
    timeout=None,
    input=None,
    check=False,
    stall_timeout=None,
):
    """Managed equivalent of ``subprocess.run``.

    ``stall_timeout`` additionally reaps the group once it has gone that long without a
    new process or new output, raising :class:`ManagedStall`; see
    :meth:`ManagedProcess.communicate`. Pair it with a ``timeout`` ceiling.

    Unlike ``subprocess.run(timeout=...)``, which kills only its direct child,
    a timeout here reaps the whole process group before raising.

    ``input`` is in the pipe, with EOF behind it, before the child starts (up to the
    pipe's capacity), so a payload that bounds its stdin read by time cannot lose the
    race to the spawn round trip.

    The environment follows ``subprocess`` too. ``env=None`` means this process's
    ``os.environ`` at call time -- everything the test has set by the moment of the
    call, including anything a fixture or ``monkeypatch.setenv`` put there. An
    explicit mapping is the child's ENTIRE environment and is passed verbatim,
    with no key added or removed; for inherit-plus-overrides write
    ``{**os.environ, "X": "1"}``. See :func:`popen` for why the default is
    resolved in the requesting process rather than in the supervisor.

    Two edges of that, both load-bearing:

    - ``env=None`` reads ``os.environ``, the PYTHON mapping. A value set through
      ``os.putenv`` alone does not arrive, because ``os.putenv`` writes the C
      ``environ`` and never the mapping -- so it is invisible to this function for
      exactly the reason it is invisible to every other reader of ``os.environ``,
      and no portable code here can close that. Set variables through
      ``os.environ`` or ``monkeypatch.setenv``.
    - An explicit mapping must be ``str``-to-``str``. A non-``str`` key or value
      raises ``TypeError`` naming the offending key, before the supervisor is
      contacted; the spawn message is JSON, which would otherwise coerce a key
      silently and let a value fail later in another process.
    """
    handle = popen(
        argv,
        cwd=cwd,
        env=env,
        capture_output=True,
        stdin_data=input,
        stdin_eof_at_spawn=True,
    )
    try:
        out, err = handle.communicate(timeout=timeout, stall_timeout=stall_timeout)
    finally:
        handle.reap(reason="run_complete")
    result = subprocess.CompletedProcess(list(argv), handle.returncode, out, err)
    if check and result.returncode:
        raise subprocess.CalledProcessError(result.returncode, list(argv), out, err)
    return result
