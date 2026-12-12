"""The external lifetime supervisor.

This process lives outside every pytest controller and worker failure domain.
It is started in its own session, so a signal aimed at the pytest process group
never reaches it, and it holds:

- a run lease and one lease per xdist worker, each of which is simply an open
  socket the kernel closes when its owner dies;
- a registry of process-group identities and the test nodeid that owns each;
- real ``Popen`` handles, because it is the actual PARENT of every payload — a
  killed child stays a zombie until its parent waits it, and only the parent
  can wait;
- a durable incident ledger for the case where the process that should have
  reported a failure is itself dead.

The supervisor participates in spawn BEFORE the payload runs. "Spawn locally,
then tell the supervisor" leaves a window in which a kill produces an
unrecorded, unowned process; here the client has no spawn primitive at all, and
the supervisor's registry entry exists before the client is told anything.

It owns a payload's LIFETIME and nothing else. The REQUESTER owns the payload's
ENVIRONMENT, because the requester is the only process that knows its own, and a
spawn message carrying no environment is therefore REFUSED rather than filled in
from this process's ``os.environ`` (``_op_spawn``). That division was
always true for an explicit ``env``, which bypassed this process entirely; the
refusal is what makes it true for every spawn instead of most of them. The
alternative is measured and bad: this process's environment is a snapshot from
before the test session published anything and before any test body ran, so a
child filled in from it runs with a real but WRONG environment and nothing
fails.

Safety action is unconditional; success is conditional. Every path below reaps
first and reports afterwards.
"""

from __future__ import annotations

import ctypes
import errno
import os
import selectors
import signal
import socket
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import identity, incidents, worktree_sweep
from .ledger import Ledger, LedgerUnwritable, cmd_digest
from .protocol import Conn
from .pipe_transport import PipeListener

DEFAULT_GRACE = 5.0
TICK = 0.1
#: ``prctl(2)`` option making this process the reaper for every orphaned descendant
#: (Linux >= 3.4). Numeric because ``ctypes`` has no header to read it from.
PR_SET_CHILD_SUBREAPER = 36
#: How often the adopted-zombie sweep runs, in ticks. Reading ``/proc`` is not free and
#: a zombie costs one pid slot and nothing else, so this is housekeeping, not safety.
ADOPTED_WAIT_EVERY_TICKS = 20
#: The ledger word for "no subreaper here": the residue sweep stays
#: the only backstop on such a platform, and the record is how a reader learns that.
SUBREAPER_UNAVAILABLE = "subreaper: unavailable"
# A supervisor with no lease at all for this long exits rather than lingering.
IDLE_EXIT_SECONDS = 900.0

# Negative-control switches. Each one deliberately breaks one guarantee so a
# fault-injection test can observe the sentinel surviving. They are refused
# unless FLEET_TESTKIT_NEGATIVE_CONTROL=1 is also set, and their use is
# recorded in the ledger — an escape hatch nobody can reach by accident, and
# nobody can reach quietly.
DISABLE_LEASE_REAP = "lease_reap"
DISABLE_RUN_REAP = "run_reap"
DISABLE_INCIDENTS = "incidents"
# The shutdown sweep is an unconditional backstop in production. It has its own
# switch only so a negative control can isolate the lease-EOF path: with the
# backstop still active, "the supervisor reaped it eventually" is
# indistinguishable from "lease-EOF reaping works".
DISABLE_SHUTDOWN_REAP = "shutdown_reap"
DISABLE_SESSION_SWEEP = "session_sweep"
# The path-keyed scratch-residue scan. Switched off, a payload the supervisor never
# owned survives the run and the run stays green -- which is the state this guard's
# negative control has to be able to demonstrate.
DISABLE_RESIDUE_SCAN = "residue_scan"
# The trigger-based fixture-worktree sweep. Switched off, a scratch worktree a killed run
# left REGISTERED in a real repo stays registered -- which is the state the sweep's own
# negative control has to be able to demonstrate.
DISABLE_WORKTREE_SWEEP = "worktree_sweep"


# Reasons that represent the OWNER asking for cleanup through the managed API:
# an explicit reap(), a `with` block exiting, spawn.run() completing, a fixture
# finalizing. These are the API working as designed and must not colour the run
# red — otherwise correct usage looks identical to a leak, and the signal that
# matters ("a test lost track of a process") drowns.
SANCTIONED_REASONS = frozenset(
    {"explicit", "context_exit", "run_complete", "fixture_teardown"}
)


def is_violation(reason: str | None) -> bool:
    """True when the GUARD had to step in, rather than the owner cleaning up."""
    return reason not in SANCTIONED_REASONS


def disabled(component: str) -> bool:
    if os.environ.get("FLEET_TESTKIT_NEGATIVE_CONTROL") != "1":
        return False
    raw = os.environ.get("FLEET_TESTKIT_DISABLE", "")
    return component in {part.strip() for part in raw.split(",") if part.strip()}


class Managed:
    """One payload the supervisor launched and therefore owns."""

    __slots__ = (
        "digest",
        "forced",
        "handle_id",
        "lease_id",
        "nodeid",
        "pgid",
        "proc",
        "reaped_signals",
        "start_token",
        "worker_id",
    )

    def __init__(self, handle_id, proc, lease_id, nodeid, worker_id, digest):
        self.handle_id = handle_id
        self.proc = proc
        self.pgid = proc.pid  # start_new_session=True makes it its own group leader
        self.lease_id = lease_id
        self.nodeid = nodeid
        self.worker_id = worker_id
        self.digest = digest
        self.start_token = identity.start_token(proc.pid)
        self.reaped_signals: list[str] = []
        self.forced = False

    def alive(self) -> bool:
        """True while the leader OR any member of its group is still running."""
        if self.proc.poll() is None:
            return True
        return identity.group_alive(self.pgid)

    def info(self) -> dict:
        return {
            "handle_id": self.handle_id,
            "pid": self.proc.pid,
            "pgid": self.pgid,
            "nodeid": self.nodeid,
            "worker_id": self.worker_id,
            "cmd_digest": self.digest,
            "start_token": self.start_token,
            "returncode": self.proc.returncode,
        }


class Lease:
    def __init__(self, lease_id: str, conn: Conn) -> None:
        self.lease_id = lease_id
        self.conn = conn
        self.role: str | None = None
        self.worker_id: str | None = None
        self.orderly = False


class Supervisor:
    def __init__(self, run_id: str, socket_path: Path, grace: float = DEFAULT_GRACE):
        self.run_id = run_id
        self.socket_path = socket_path
        self.grace = grace
        self.batch_cgroup: tuple[str, int] | None = None
        self.ledger = Ledger(run_id)
        self.spawn_intents = 0
        self.spawns = 0
        self.leases: dict[str, Lease] = {}
        self.managed: dict[str, Managed] = {}
        self.forced_reaps: list[dict] = []
        self.selector = selectors.DefaultSelector()
        self.listener: socket.socket | PipeListener | None = None
        self.running = True
        self.saw_run_lease = False
        self.last_lease_seen = time.monotonic()
        #: True once ``prctl(PR_SET_CHILD_SUBREAPER)`` succeeded in THIS process
        #:. Every pid this process ever forked is remembered so an
        #: orphan that reparents onto it can be told apart from a child it created.
        self.subreaper = False
        self.direct_pids: set[int] = set()
        self._ticks = 0
        #: What to sweep when this run ends, as the REQUESTER described it.
        #: None until a client arms it, because this process knows nothing about any
        #: checkout -- the same division that makes a spawn carry its requester's
        #: environment rather than this process's.
        self.worktree_sweep_spec: dict | None = None
        #: The pytest controller that started this process, read before it can die and
        #: this process is reparented, so a kill notice can be matched to its group.
        self.controller_pid = os.getppid()
        #: The kill-notice claim this process created: its directory's fd, held for this
        #: process's lifetime, its name in that directory, and its (st_dev, st_ino).
        self._claim: tuple[int, str, tuple[int, int]] | None = None

    # ---------------------------------------------------------------- lifecycle

    def bind(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(self.socket_path))
        except OSError as exc:
            listener.close()
            if sys.platform != "linux" or exc.errno not in {errno.EPERM, errno.EACCES}:
                raise
            # Socket syscalls may be denied even when filesystem IPC is permitted.
            # EOF still closes the lease, and this process still parents every payload.
            listener = PipeListener(self.socket_path)
        else:
            listener.listen(64)
            listener.setblocking(False)
        self.listener = listener
        self.selector.register(listener, selectors.EVENT_READ, self._accept)
        self.ledger.append(
            "run_open",
            boot_id=identity.boot_id(),
            supervisor_pid=os.getpid(),
            supervisor_start_token=identity.start_token(os.getpid()),
            pid_ns=identity.pid_namespace(),
            socket=str(self.socket_path),
            transport="fifo" if isinstance(listener, PipeListener) else "unix",
        )
        self.subreaper, reason = arm_subreaper()
        self._record_subreaper(self.subreaper, reason)
        # Last in bind, so a skipped claim is logged after run_open, and still before the
        # ready line ``main`` writes, so no launcher can kill this run before it exists.
        self._hold_kill_notice_claim()

    def _hold_kill_notice_claim(self) -> None:
        """Create :func:`fleet_testkit.incidents.kill_notice_claim`, or log why not.

        Best effort: no claim leaves the launcher not waiting, the behaviour before the
        claim existed, and a ledger line names the reason so a reopened notice race is
        visible. The path comes from an environment variable anyone can set, so the claim
        is made only in a directory that is its own realpath, owned by this uid and
        writable by nobody else, which is what the gate's ``mktemp -d`` gives. The
        realpath check only names the common refusal; the directory is then opened by a
        walk from ``/`` that refuses a symlink at every component, so an ancestor swapped
        after the check fails the walk. The owner and mode checks run
        on that walked fd, and the claim is created through it, exclusively and without
        following a symlink. What is left is a process of the same uid acting inside that
        directory, outside this threat model.
        """
        claim = incidents.kill_notice_claim(self.controller_pid)
        if claim is None:
            return
        parent = str(claim.parent)
        name = claim.name
        if not os.path.isabs(parent) or os.path.realpath(parent) != parent:
            self._log_claim_skipped(
                claim, "realpath: the directory is not its own realpath"
            )
            return
        try:
            dir_fd = _open_directory_without_symlinks(parent)
        except OSError as exc:
            self._log_claim_skipped(
                claim, f"walk: {errno.errorcode.get(exc.errno, exc.errno)}"
            )
            return
        found = os.fstat(dir_fd)
        reason = None
        if found.st_uid != os.getuid():
            reason = f"owner: uid {found.st_uid}, not {os.getuid()}"
        elif found.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            reason = (
                f"mode: {stat.S_IMODE(found.st_mode):#o} is group- or world-writable"
            )
        if reason is not None:
            os.close(dir_fd)
            self._log_claim_skipped(claim, reason)
            return
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        try:
            fd = os.open(name, flags, 0o600, dir_fd=dir_fd)
        except OSError as exc:
            os.close(dir_fd)
            self._log_claim_skipped(
                claim, f"create: {errno.errorcode.get(exc.errno, exc.errno)}"
            )
            return
        try:
            os.write(fd, f"{os.getpid()}\n".encode())
            created = os.fstat(fd)
        except OSError as exc:
            # This process made the entry, so it may remove it; then no claim at all.
            try:
                os.unlink(name, dir_fd=dir_fd)
            except OSError:
                pass
            os.close(dir_fd)
            self._log_claim_skipped(
                claim, f"write: {errno.errorcode.get(exc.errno, exc.errno)}"
            )
            return
        finally:
            os.close(fd)
        self._claim = (dir_fd, name, (created.st_dev, created.st_ino))

    def _release_kill_notice_claim(self) -> None:
        """Remove the claim this process created, and nothing else, through its directory fd.

        A failure only costs the launcher its bounded wait.
        """
        if self._claim is None:
            return
        dir_fd, name, created = self._claim
        self._claim = None
        try:
            found = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            if stat.S_ISREG(found.st_mode) and (found.st_dev, found.st_ino) == created:
                os.unlink(name, dir_fd=dir_fd)
        except OSError:
            pass
        finally:
            os.close(dir_fd)

    def _log_claim_skipped(self, claim, reason: str) -> None:
        try:
            self.ledger.append(
                "kill_notice_claim", state="skipped", path=str(claim), reason=reason
            )
        except LedgerUnwritable:
            pass

    def _record_subreaper(self, armed: bool, reason: str) -> None:
        """One ledger line saying whether orphans reparent here.

        Written whichever way it went: a reader of a run whose residue was reaped by the
        next run's sweep needs to know whether that was the backstop doing its job on a
        platform with no subreaper, or the arm failing on one that has it.
        """
        try:
            self.ledger.append(
                "subreaper",
                state="armed" if armed else "unavailable",
                detail=reason if armed else f"{SUBREAPER_UNAVAILABLE}: {reason}",
                platform=sys.platform,
            )
        except LedgerUnwritable:
            pass

    def serve_forever(self) -> None:
        while self.running:
            for key, _mask in self.selector.select(timeout=TICK):
                key.data(key.fileobj)
            self._tick()
        self._shutdown()

    def _tick(self) -> None:
        for managed in list(self.managed.values()):
            managed.proc.poll()
        self._ticks += 1
        if self.subreaper and self._ticks % ADOPTED_WAIT_EVERY_TICKS == 0:
            self._wait_adopted_zombies()
        if self.leases:
            self.last_lease_seen = time.monotonic()
        elif self.saw_run_lease:
            # Every lease is gone. _on_disconnect has already reaped; exit.
            self.running = False
        elif time.monotonic() - self.last_lease_seen > IDLE_EXIT_SECONDS:
            self.running = False

    def _shutdown(self) -> None:
        # Unconditional safety action: nothing this supervisor launched may
        # outlive it, whatever the reason it is going away.
        survivors: list[dict] = []
        if not disabled(DISABLE_SHUTDOWN_REAP):
            survivors = self._reap_all("supervisor_shutdown")
            # Adopted orphans go the same way: the moment this process exits they would
            # reparent again, onto init, and become exactly the unowned residue the group-signal rule exists
            # to prevent.
            survivors.extend(self._reap_adopted("supervisor_shutdown"))
        if survivors and not disabled(DISABLE_INCIDENTS):
            self._write_incident("supervisor_shutdown", survivors)
        # Every read of the kill notice is behind us, so its launcher may now remove it.
        self._release_kill_notice_claim()
        # The pytest parent is gone -- normally, or by a SIGKILL no `finally` could survive --
        # so a scratch worktree its tests left registered in a real repo is debris NOW, and
        # this is the first moment anything is in a position to say so.
        # After the reaps and before `run_close`: a process still holding a scratch worktree
        # must be dead before the registration is judged, and the record has to land while the
        # ledger is still being written.
        self._sweep_worktrees("supervisor_shutdown")
        try:
            self.ledger.append(
                "run_close",
                forced_reaps=len(self.forced_reaps),
                spawn_intents=self.spawn_intents,
                spawns=self.spawns,
            )
        except LedgerUnwritable:
            pass
        if self.listener is not None:
            self.selector.unregister(self.listener)
            for lease in list(self.leases.values()):
                self.selector.unregister(lease.conn)
                lease.conn.close()
            self.leases.clear()
            self.listener.close()
        try:
            self.socket_path.unlink()
        except OSError:
            pass
        retire_runtime_dir(self.run_id)

    # ------------------------------------------------------------------ leases

    def _accept(self, listener: socket.socket | PipeListener) -> None:
        if isinstance(listener, PipeListener):
            for conn in listener.accept():
                self._add_connection(conn)
            return
        try:
            sock, _ = listener.accept()
        except OSError:
            return
        sock.setblocking(True)
        self._add_connection(Conn(sock))

    def _add_connection(self, conn: Conn) -> None:
        lease = Lease(uuid.uuid4().hex, conn)
        self.leases[lease.lease_id] = lease
        self.selector.register(
            conn, selectors.EVENT_READ, lambda s, ls=lease: self._on_readable(ls)
        )

    def _on_readable(self, lease: Lease) -> None:
        try:
            message, fds = lease.conn.recv()
        except Exception as exc:  # noqa: BLE001 - 2026-07-29: a corrupt frame must
            # not take the supervisor down; surfaced via the reply, not swallowed.
            self._reply(lease, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return
        if message is None:
            self._on_disconnect(lease)
            return
        try:
            reply = self._dispatch(lease, message, fds)
        except Exception as exc:  # noqa: BLE001 - 2026-07-29: any client-triggered
            # dispatch failure must reply as an error, not crash the supervisor;
            # surfaced via the reply, not swallowed.
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if reply is not None:
            self._reply(lease, reply)

    def _reply(self, lease: Lease, payload: dict) -> None:
        try:
            lease.conn.send(payload)
        except OSError:
            self._on_disconnect(lease)

    def _on_disconnect(self, lease: Lease) -> None:
        """A lease closed. If it closed abruptly, its owner is dead.

        This is the path no in-process fixture can cover: the kernel closed the
        descriptor because the process holding it was killed, so there was never
        any Python left to run a ``finally``.
        """
        if lease.lease_id not in self.leases:
            return
        try:
            self.selector.unregister(lease.conn)
        except (KeyError, ValueError):
            pass
        lease.conn.close()
        del self.leases[lease.lease_id]

        abrupt = not lease.orderly
        owned = [m for m in self.managed.values() if m.lease_id == lease.lease_id]
        survivors: list[dict] = []
        if abrupt and not disabled(DISABLE_LEASE_REAP):
            survivors = self._reap_many(owned, reason=f"{lease.role or 'lease'}_lost")
        elif abrupt:
            # Negative control: the owner died and we deliberately do nothing.
            self.ledger.append(
                "negative_control",
                disabled=DISABLE_LEASE_REAP,
                lease_role=lease.role,
                orphans=[m.info() for m in owned if m.alive()],
            )
        if survivors and not disabled(DISABLE_INCIDENTS):
            # The run lease closing abruptly means the pytest process itself died without
            # an orderly close: killed, not a leaking test. A worker lease
            # closing abruptly while the run lives is ambiguous (an xdist worker crash or
            # kill), so it stays `unknown` and is read as a leak by its own origin only.
            self._write_incident(
                f"{lease.role or 'lease'}_lost",
                survivors,
                cause=incidents.KILLED if lease.role == "run" else incidents.UNKNOWN,
            )

        if lease.role == "run":
            run_survivors: list[dict] = []
            if abrupt and not disabled(DISABLE_RUN_REAP):
                run_survivors = self._reap_all("run_lost")
                # the run is dead, so every orphan that reparented onto
                # this subreaper is residue by definition. Reaped BEFORE the incident is
                # written, so the record lists what was actually found and killed.
                run_survivors.extend(self._reap_adopted("run_lost"))
                if run_survivors and not disabled(DISABLE_INCIDENTS):
                    self._write_incident(
                        "run_lost", run_survivors, cause=incidents.KILLED
                    )
            self.running = False

    # ------------------------------------------------------------------- spawn

    def _dispatch(self, lease: Lease, message: dict, fds: list[int]) -> dict | None:
        op = message.get("op")
        handler = getattr(self, f"_op_{op}", None)
        if handler is None:
            return {"ok": False, "error": f"unknown op {op!r}"}
        return handler(lease, message, fds)

    def _op_hello(self, lease: Lease, message: dict, _fds) -> dict:
        lease.role = message.get("role", "worker")
        lease.worker_id = message.get("worker_id")
        if lease.role == "run":
            self.saw_run_lease = True
        self.ledger.append(
            "lease_open",
            lease_id=lease.lease_id,
            role=lease.role,
            worker_id=lease.worker_id,
        )
        return {"ok": True, "lease_id": lease.lease_id, "supervisor_pid": os.getpid()}

    def _op_ping(self, _lease, _message, _fds) -> dict:
        return {"ok": True, "pong": True}

    def _op_spawn(self, lease: Lease, message: dict, fds: list[int]) -> dict:
        argv = message["argv"]
        digest = cmd_digest(argv)
        nodeid = message.get("nodeid")
        # THE GUARD, AND IT RETURNS -- that is what makes it one. Everything below
        # (the intent record, the fork) is unreachable when it fires, so the
        # supervisor cannot substitute its own environment for a payload's even by
        # accident. It used to: `if env is not None` left `Popen` to inherit THIS
        # process's os.environ, a snapshot taken when the client forked this
        # supervisor from `pytest_configure` -- before the session published
        # `FLEET_TESTKIT_SOCKET` and before any test body ran. A child therefore ran
        # with a real but wrong environment and nothing failed (one
        # consequence was the nested-pytest incident exemption never firing).
        # A refusal here is loud and names the contract; the old fallthrough was
        # silent and looked correct.
        env = message.get("env")
        if not isinstance(env, dict):
            # AND IT IS STILL ATTRIBUTABLE. The comment below promises that a spawn
            # killed mid-flight leaves a record naming the lease and the test; a
            # refusal that returned before writing anything would have made a
            # malformed request the one event here that leaves no trace at all
            # (Codex audit round 1). `spawn_refused` is a separate kind on purpose:
            # `spawn_intent` means "a fork is about to happen" and every reader of
            # the ledger that reconciles intents against spawns depends on that, so
            # a refusal must not borrow it.
            self.ledger.append(
                "spawn_refused",
                lease_id=lease.lease_id,
                nodeid=nodeid,
                worker_id=lease.worker_id,
                cmd_digest=digest,
                reason="no_environment",
            )
            return {
                "ok": False,
                "error": (
                    "spawn refused: the message carries no environment. The "
                    "supervisor never substitutes its own environment for a "
                    "payload's -- the requester owns the payload's environment and "
                    "this process owns only its lifetime. Go through "
                    "fleet_testkit.spawn.popen, which snapshots dict(os.environ) of "
                    "the requesting process at call time, or pass "
                    "env=dict(os.environ) explicitly."
                ),
            }
        # Recorded BEFORE the payload image is executed. If this supervisor is
        # itself killed between here and the spawn record, the intent is still
        # on disk and the leak is attributable rather than anonymous.
        intent_id = uuid.uuid4().hex
        self.ledger.append_spawn(
            "spawn_intent",
            intent_id=intent_id,
            lease_id=lease.lease_id,
            nodeid=nodeid,
            worker_id=lease.worker_id,
            cmd_digest=digest,
        )
        self.spawn_intents += 1
        stdin_fd, stdout_fd, stderr_fd = (fds + [None, None, None])[:3]
        popen_kwargs = {
            "start_new_session": True,  # setsid() before exec: sid == pgid == pid
            "cwd": message.get("cwd") or None,
            "close_fds": True,
        }
        popen_kwargs["env"] = env
        popen_kwargs["stdin"] = stdin_fd if stdin_fd is not None else subprocess.DEVNULL
        if stdout_fd is not None:
            popen_kwargs["stdout"] = stdout_fd
        if stderr_fd is not None:
            popen_kwargs["stderr"] = stderr_fd
        if self.batch_cgroup is not None:
            batch, fd = self.batch_cgroup
            argv = [
                sys.executable,
                "-I",
                "-S",
                "-c",
                "import os,sys; "
                "fd=int(sys.argv[1]); os.write(fd,str(os.getpid()).encode()); os.close(fd); "
                "actual=open('/proc/self/cgroup').read().splitlines(); "
                "sys.exit('test payload could not enter its batch leaf') "
                "if '0::'+sys.argv[2] not in actual else os.execvp(sys.argv[3],sys.argv[3:])",
                str(fd),
                batch,
                *argv,
            ]
            popen_kwargs["pass_fds"] = (fd,)
        proc = subprocess.Popen(argv, **popen_kwargs)
        self.direct_pids.add(proc.pid)
        handle_id = uuid.uuid4().hex
        managed = Managed(
            handle_id, proc, lease.lease_id, nodeid, lease.worker_id, digest
        )
        self.managed[handle_id] = managed
        self.ledger.append_spawn(
            "spawn",
            intent_id=intent_id,
            lease_id=lease.lease_id,
            handle_id=handle_id,
            pid=proc.pid,
            pgid=managed.pgid,
            start_token=managed.start_token,
            nodeid=nodeid,
            worker_id=lease.worker_id,
            cmd_digest=digest,
        )
        self.spawns += 1
        return {"ok": True, **managed.info()}

    def _op_poll(self, _lease, message: dict, _fds) -> dict:
        managed = self._require(message["handle_id"])
        return {"ok": True, "returncode": managed.proc.poll(), "alive": managed.alive()}

    def _op_wait(self, _lease, message: dict, _fds) -> dict:
        managed = self._require(message["handle_id"])
        timeout = message.get("timeout")
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while True:
            code = managed.proc.poll()
            if code is not None:
                return {"ok": True, "returncode": code}
            if deadline is not None and time.monotonic() >= deadline:
                return {"ok": True, "returncode": None, "timeout": True}
            time.sleep(0.02)

    def _op_signal(self, _lease, message: dict, _fds) -> dict:
        """Signal a group we launched. There is no op that signals a bare pid,
        and none that takes a name or pattern — ownership is proved by the
        handle id, never by matching a command line."""
        managed = self._require(message["handle_id"])
        sig = int(message.get("signal", signal.SIGTERM))
        delivered = _killpg(managed.pgid, sig)
        return {"ok": True, "delivered": delivered}

    def _op_owned_live(self, _lease, message: dict, _fds) -> dict:
        nodeid = message.get("nodeid")
        worker_id = message.get("worker_id")
        live = [
            m.info()
            for m in self.managed.values()
            if m.alive()
            and (nodeid is None or m.nodeid == nodeid)
            and (worker_id is None or m.worker_id == worker_id)
        ]
        return {"ok": True, "live": live}

    def _op_reap(self, _lease, message: dict, _fds) -> dict:
        """Reap by nodeid, worker, or handle. Always reaps first, then reports."""
        nodeid = message.get("nodeid")
        worker_id = message.get("worker_id")
        handle_id = message.get("handle_id")
        targets = [
            m
            for m in self.managed.values()
            if (handle_id is None or m.handle_id == handle_id)
            and (nodeid is None or m.nodeid == nodeid)
            and (worker_id is None or m.worker_id == worker_id)
        ]
        survivors = self._reap_many(targets, reason=message.get("reason", "teardown"))
        return {"ok": True, "forced": survivors}

    def _op_stats(self, _lease, _message, _fds) -> dict:
        return {
            "ok": True,
            "forced_reaps": self.forced_reaps,
            "managed": len(self.managed),
            "run_id": self.run_id,
        }

    def _op_arm_worktree_sweep(self, lease: Lease, message: dict, _fds) -> dict:
        """Arm the end-of-run fixture-worktree sweep, described by the client.

        REFUSED from anything but the run lease. A worker could arm it too -- it runs in the
        same checkout -- but then an xdist worker's death would arm or re-arm a sweep for the
        whole run, and the one thing this trigger must mean is "the RUN ended".
        """
        if lease.role != "run":
            return {
                "ok": False,
                "error": (
                    "only the run lease may arm the end-of-run worktree sweep; this trigger "
                    f"means the RUN ended, not that a {lease.role or 'lease'} did"
                ),
            }
        spec = message.get("spec")
        if not worktree_sweep.valid_spec(spec):
            return {
                "ok": False,
                "error": (
                    "arm_worktree_sweep needs a spec naming the sweeper ARGV and the REPO. "
                    "This process knows nothing about any checkout, so it cannot fill either "
                    "in; fleet_testkit.worktree_sweep.spec_for builds it from config.rootpath."
                ),
            }
        self.worktree_sweep_spec = spec
        try:
            self.ledger.append(
                "worktree_sweep_armed",
                repo=spec.get("repo"),
                argv=spec.get("argv"),
                temp_roots=spec.get("temp_roots"),
            )
        except LedgerUnwritable:
            pass
        return {"ok": True}

    def _sweep_worktrees(self, trigger: str) -> dict | None:
        """Run the armed sweep and record its outcome. Never raises, never silently zeroes.

        An unarmed sweep writes nothing: no client asked, so there is no outcome to report.
        Every ARMED one writes exactly one record whichever way it went -- a sweep that could
        not run and a sweep that found nothing are different facts, and a reader of this
        ledger is the only party who can tell the difference afterwards.
        """
        spec = self.worktree_sweep_spec
        if spec is None:
            return None
        if disabled(DISABLE_WORKTREE_SWEEP):
            record = {
                "status": "negative_control",
                "detail": f"disabled by {DISABLE_WORKTREE_SWEEP}",
            }
        else:
            try:
                record = worktree_sweep.run(spec)
            except Exception as exc:  # noqa: BLE001 - a hygiene step must not take the
                # supervisor's exit path down; surfaced as a record, not swallowed.
                record = {
                    "status": worktree_sweep.STATUS_FAILED,
                    "detail": f"{type(exc).__name__}: {exc}",
                    "repo": spec.get("repo"),
                }
        try:
            self.ledger.append("worktree_sweep", trigger=trigger, **record)
        except LedgerUnwritable:
            pass
        return record

    def _op_bye(self, lease: Lease, _message, _fds) -> dict:
        """An orderly goodbye. Marks the lease so its close is not read as death."""
        lease.orderly = True
        return {"ok": True}

    def _require(self, handle_id: str) -> Managed:
        managed = self.managed.get(handle_id)
        if managed is None:
            raise KeyError(f"no managed process {handle_id!r}")
        return managed

    # ------------------------------------------------------------------ reaping

    def _reap_many(self, targets: list[Managed], reason: str) -> list[dict]:
        """Reap each target; the forced-reap records.

        Adopted zombies are collected first: a group member that already exited and
        was reparented here stays in its group until this process waits it, and
        would otherwise make ``_reap_one`` read a clean group as a live leak.
        """
        self._wait_adopted_zombies()
        forced: list[dict] = []
        for managed in targets:
            record = self._reap_one(managed, reason)
            if record is not None:
                forced.append(record)
        return forced

    def _reap_all(self, reason: str) -> list[dict]:
        return self._reap_many(list(self.managed.values()), reason)

    def _reap_one(self, managed: Managed, reason: str) -> dict | None:
        """Make the machine safe. Returns a record iff a forced reap happened.

        A process that had already exited on its own is not a forced reap and
        must not change any result: "the guard shall not change the result and
        shall report zero forced reaps" when nothing leaked.
        """
        was_alive = managed.alive()
        signals: list[str] = []
        group_swept = False
        if managed.proc.poll() is None:
            if _killpg(managed.pgid, signal.SIGTERM):
                signals.append("SIGTERM")
            if not _wait_until(lambda: managed.proc.poll() is not None, self.grace):
                if _killpg(managed.pgid, signal.SIGKILL):
                    signals.append("SIGKILL")
                _wait_until(lambda: managed.proc.poll() is not None, self.grace)
        # Wait the direct child even if it died on its own: a killed child stays
        # a zombie until its parent waits it, and we are its parent.
        try:
            managed.proc.wait(timeout=self.grace)
        except subprocess.TimeoutExpired:
            pass
        # The leader is gone; sweep grandchildren still in the group. Safe
        # against pid recycling because a live group pins its own id.
        #
        # This sweep is load-bearing, not belt and braces, and it can legitimately
        # emit a SECOND SIGKILL. `killpg` delivers to the members the group had when
        # it was called, so a child forked concurrently with the escalation above is
        # linked into the group afterwards and never receives that signal, while its
        # parent does. Measured on macOS against a `while true; do sleep 1; done`
        # leader: the survivor observed here was `ppid=1 stat=S sleep 1` — running,
        # already reparented to init. Without this sweep it would have leaked.
        #
        # Whether it fires is therefore a race, which made the signal count
        # nondeterministic and the escalation test flaky. `group_swept` records the
        # branch taken, so a reader and the test can still hold the count to an EXACT
        # value rather than widening to "two kills or three" and thereby accepting one
        # spurious kill. An unbounded kill loop stays visible.
        #
        # As a subreaper this process is also where the leader's killed children land
        # as zombies, and a zombie still answers `killpg(pgid, 0)`, so the group would
        # read alive for the whole grace and earn a spurious second SIGKILL. The gone
        # predicate waits adopted zombies first.
        if not self._group_gone(managed.pgid):
            if _killpg(managed.pgid, signal.SIGKILL):
                signals.append("SIGKILL")
                group_swept = True
            _wait_until(lambda: self._group_gone(managed.pgid), self.grace)

        self.managed.pop(managed.handle_id, None)
        if not was_alive:
            return None
        managed.forced = True
        managed.reaped_signals = signals
        record = {
            **managed.info(),
            "signals": signals,
            "group_swept": group_swept,
            "reason": reason,
        }
        self.forced_reaps.append(record)
        try:
            self.ledger.append("reaped", **record)
        except LedgerUnwritable:
            pass
        return record

    # ---------------------------------------------------------- adopted orphans

    def _adopted(self, table: dict[int, ProcEntry]) -> set[int]:
        """Live processes whose parent is now this process and that it never forked.

        A subreaper is handed every orphan of its descendants: a test's raw
        ``setsid sleep`` whose bash parent exited, a grandchild of a managed payload
        whose leader was reaped. ``direct_pids`` is what separates those from the
        children this process created itself -- a managed payload is reaped through
        its ``Popen`` handle and never through this path.
        """
        me = os.getpid()
        return {
            pid
            for pid, entry in table.items()
            if entry.ppid == me and pid not in self.direct_pids and entry.state != "Z"
        }

    def _wait_adopted_zombies(self) -> None:
        """Collect exit statuses of adopted children that already died.

        Only ADOPTED ones, by pid: a ``waitpid(-1)`` would also collect this process's
        own ``Popen`` children behind their handles' backs and leave every ``poll()``
        reading ``None`` forever.
        """
        if not self.subreaper:
            return
        me = os.getpid()
        for pid, entry in proc_table().items():
            if entry.ppid != me or entry.state != "Z" or pid in self.direct_pids:
                continue
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass

    def _group_gone(self, pgid: int) -> bool:
        """Whether a process group has no live member left, zombies waited first.

        ``identity.group_alive`` is ``killpg(pgid, 0)``, and a zombie still belongs to
        its group until its parent waits it. Without a subreaper that parent is init,
        which waits at once; with one it is this process, so the wait has to happen here
        or every reaped group reads alive for the full grace.
        """
        self._wait_adopted_zombies()
        return not identity.group_alive(pgid)

    def _reap_adopted(self, reason: str) -> list[dict]:
        """TERM then KILL every adopted orphan and its descendants, never anything else.

        THE HARD RULE : a group is signalled as a GROUP only when every
        live member of it is in the adopted set. A pytest run in a foreground shell
        shares the shell's process group, and a raw spawn without ``start_new_session``
        shares pytest's, so a group can hold processes this supervisor has no claim on;
        such a group's adopted members are signalled one pid at a time and the rest of
        the group is left alone. :func:`select_targets` is that rule, pure, so a test
        can hold it to synthetic tables without forking anything.
        """
        if not self.subreaper:
            return []
        table = proc_table()
        adopted = self._adopted(table)
        if not adopted:
            return []
        records: list[dict] = []
        for target in select_targets(adopted, table):
            signals: list[str] = []
            if target.scope == "group":
                send = lambda sig, t=target: _killpg(t.pgid, sig)  # noqa: E731
                gone = lambda t=target: self._group_gone(t.pgid)  # noqa: E731
            else:
                send = lambda sig, t=target: _kill_pids(t.pids, sig)  # noqa: E731
                gone = lambda t=target: not any(_pid_alive(p) for p in t.pids)  # noqa: E731
            if send(signal.SIGTERM):
                signals.append("SIGTERM")
            if not _wait_until(gone, self.grace):
                if send(signal.SIGKILL):
                    signals.append("SIGKILL")
                _wait_until(gone, self.grace)
            self._wait_adopted_zombies()
            record = {
                "pid": target.leader,
                "pgid": target.pgid,
                "pids": sorted(target.pids),
                "scope": target.scope,
                "adopted": True,
                "nodeid": None,
                "cmd_digest": target.cmd_digest,
                "start_token": identity.start_token(target.leader),
                "signals": signals,
                "died": gone(),
                "reason": reason,
            }
            records.append(record)
            self.forced_reaps.append(record)
            try:
                self.ledger.append("reaped", **record)
            except LedgerUnwritable:
                pass
        return records

    def _write_incident(
        self, detected_by: str, groups: list[dict], *, cause: str = incidents.UNKNOWN
    ) -> None:
        """Durable record of a forced reap, with its cause.

        The supervisor knows nothing about the checkout, so it writes no origin; the
        plugin wrote a ``run_origin`` record into this same ledger at start and
        :func:`fleet_testkit.ledger.open_incidents` joins the two. A ``killed`` incident
        is acknowledged by the system in the same append sequence: the run died from
        outside, nobody has a test to fix, and an open record would only refuse the
        origin's next run for nothing. A worker's survivors are ``killed`` too when the
        run's launcher wrote a kill notice for this run's group before killing it
        (:func:`fleet_testkit.incidents.kill_notice`), and the record names that launcher.
        """
        killed_by = incidents.kill_notice(self.controller_pid)
        attribution = {"killed_by": killed_by} if killed_by else {}
        if killed_by:
            cause = incidents.KILLED
        try:
            record = self.ledger.append(
                "incident",
                incident_id=uuid.uuid4().hex,
                detected_by=detected_by,
                groups=groups,
                acknowledged=False,
                cause=cause,
                **attribution,
            )
            if cause == incidents.KILLED:
                reason = (
                    f"{killed_by} ({detected_by}); survivors reaped"
                    if killed_by
                    else f"run lease closed abruptly ({detected_by}); survivors reaped"
                )
                self.ledger.append(
                    "incident_ack",
                    incident_id=record["incident_id"],
                    actor=incidents.system_actor(reason),
                )
        except LedgerUnwritable:
            pass


class ProcEntry:
    """What ``/proc/<pid>/stat`` says about one process, for the adoption arm."""

    __slots__ = ("pgid", "pid", "ppid", "state")

    def __init__(self, pid: int, ppid: int, pgid: int, state: str) -> None:
        self.pid = pid
        self.ppid = ppid
        self.pgid = pgid
        self.state = state


class ReapTarget:
    """One unit the adoption arm signals: a whole group, or named pids inside one."""

    __slots__ = ("cmd_digest", "leader", "pgid", "pids", "scope")

    def __init__(
        self, pgid: int, pids: set[int], scope: str, leader: int, cmd_digest: str | None
    ) -> None:
        self.pgid = pgid
        self.pids = pids
        self.scope = scope
        self.leader = leader
        self.cmd_digest = cmd_digest


def arm_subreaper() -> tuple[bool, str]:
    """Make THIS process the reaper of its orphaned descendants. Linux only.

    Returns ``(armed, reason)``; never raises. On any other platform, or when
    ``prctl`` is missing or refuses, the caller records the unavailability and the
    residue sweep remains the backstop (plan OQ-1: Darwin has no equivalent, and this
    plan accepts that gap rather than inventing a second mechanism).
    """
    if not sys.platform.startswith("linux"):
        return False, f"platform {sys.platform} has no PR_SET_CHILD_SUBREAPER"
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        prctl = libc.prctl
    except (OSError, AttributeError) as exc:
        return False, f"prctl not callable: {type(exc).__name__}: {exc}"
    prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    prctl.restype = ctypes.c_int
    if prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        code = ctypes.get_errno()
        return False, f"prctl failed: errno {code} ({os.strerror(code)})"
    return True, "armed"


def proc_table(procfs_root: Path = Path("/proc")) -> dict[int, ProcEntry]:
    """pid -> (ppid, pgid, state) for every process ``/proc`` will show us.

    Field positions are taken from AFTER the last ``)`` of the comm field, which may
    itself contain spaces and parentheses; a row that cannot be parsed is skipped, and a
    platform with no ``/proc`` yields ``{}``, which makes every adoption question answer
    "nothing adopted" rather than guess.
    """
    table: dict[int, ProcEntry] = {}
    try:
        entries = os.listdir(procfs_root)
    except OSError:
        return table
    for name in entries:
        if not name.isdigit():
            continue
        try:
            raw = (procfs_root / name / "stat").read_text(
                encoding="ascii", errors="replace"
            )
        except OSError:
            continue
        head, sep, tail = raw.rpartition(")")
        if not sep:
            continue
        fields = tail.split()
        # tail = "S ppid pgrp session ..." -> state, ppid, pgrp
        if len(fields) < 3:
            continue
        try:
            table[int(name)] = ProcEntry(
                int(name), int(fields[1]), int(fields[2]), fields[0]
            )
        except ValueError:
            continue
    return table


def _descendants(roots: set[int], table: dict[int, ProcEntry]) -> set[int]:
    children: dict[int, list[int]] = {}
    for pid, entry in table.items():
        children.setdefault(entry.ppid, []).append(pid)
    seen: set[int] = set()
    stack = list(roots)
    while stack:
        pid = stack.pop()
        for child in children.get(pid, ()):
            if child not in seen and child not in roots:
                seen.add(child)
                stack.append(child)
    return seen


def _cmd_digest_of(pid: int, procfs_root: Path = Path("/proc")) -> str | None:
    try:
        raw = (procfs_root / str(pid) / "cmdline").read_bytes()
    except OSError:
        return None
    tokens = [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]
    return cmd_digest(tokens) if tokens else None


def select_targets(
    adopted: set[int],
    table: dict[int, ProcEntry],
    *,
    digest_of=_cmd_digest_of,
) -> list[ReapTarget]:
    """Decide what the adoption arm may signal, and at what granularity.

    Targets are the adopted pids plus everything descended from them. For each process
    group they touch: if EVERY live member of that group is a target, the group is
    signalled as a group (the only way to catch a child forked concurrently with the
    signal); otherwise only the target pids in it are signalled, individually, and the
    group's other members -- processes this supervisor neither created nor adopted --
    are never touched. Pure: no process is read or signalled here beyond ``digest_of``.
    """
    targets = set(adopted) | _descendants(set(adopted), table)
    targets = {pid for pid in targets if pid in table and table[pid].state != "Z"}
    by_group: dict[int, set[int]] = {}
    for pid in targets:
        by_group.setdefault(table[pid].pgid, set()).add(pid)
    result: list[ReapTarget] = []
    for pgid, members in sorted(by_group.items()):
        live_in_group = {
            pid
            for pid, entry in table.items()
            if entry.pgid == pgid and entry.state != "Z"
        }
        # pgid <= 1 is never signalled as a group (identity.group_alive's rule), and a
        # group with members outside the target set is not ours to signal whole.
        scope = "group" if pgid > 1 and live_in_group <= members else "pid"
        leader = pgid if pgid in members else min(members)
        result.append(ReapTarget(pgid, members, scope, leader, digest_of(leader)))
    return result


def _kill_pids(pids: set[int], sig: int) -> bool:
    """Signal named pids, never a group. True if at least one was delivered."""
    delivered = False
    for pid in pids:
        if pid <= 1:
            continue
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            continue
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                continue
            raise
        delivered = True
    return delivered


def _pid_alive(pid: int, procfs_root: Path = Path("/proc")) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    # A zombie still answers kill(0); read ITS stat row (one file, not the table) so a
    # killed-but-unwaited pid does not hold the ladder open for the whole grace.
    try:
        raw = (procfs_root / str(pid) / "stat").read_text(
            encoding="ascii", errors="replace"
        )
    except OSError:
        return False
    _head, sep, tail = raw.rpartition(")")
    fields = tail.split() if sep else []
    return bool(fields) and fields[0] != "Z"


def retire_runtime_dir(run_id: str) -> None:
    """Remove ``runs/<run_id>`` when all it holds is an empty ``supervisor.err``.

    The directory exists only to carry this supervisor's stderr to a client whose start
    failed, and nothing else reads it; one per run, never removed, was 10,224 directories
    on a shared Linux build host (2026-10-11). An empty file at orderly shutdown carries nothing, so it and
    the directory go; a non-empty one is evidence and stays, and ``rmdir`` refuses a
    directory holding anything else.
    """
    from .client import runtime_dir

    directory = runtime_dir(run_id)
    err = directory / "supervisor.err"
    try:
        if err.stat().st_size != 0:
            return
        err.unlink()
        directory.rmdir()
    except OSError:
        return


def _killpg(pgid: int, sig: int) -> bool:
    """Signal a process GROUP. Never a bare pid, never a name, never a pattern."""
    if pgid <= 1:
        return False
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return False
        raise
    return True


def _open_directory_without_symlinks(path: str) -> int:
    """Open absolute ``path`` one component at a time from ``/``; return the final fd.

    Each component is opened ``O_NOFOLLOW | O_DIRECTORY`` relative to the previous fd, so
    a symlink anywhere on the path, including one swapped in after a realpath check,
    fails the walk (ELOOP or ENOTDIR) instead of being followed.
    Raises ``OSError``; every intermediate fd is closed.
    """
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in Path(path).parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            # Hold the child before closing the parent, so a failing close leaves the
            # handler below closing the child instead of leaking it.
            parent, fd = fd, child
            os.close(parent)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _wait_until(predicate, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()
