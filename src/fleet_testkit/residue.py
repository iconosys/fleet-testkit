"""Detect and reap processes rooted in a pytest scratch tree, by PATH not by text.

This is the fourth containment layer, and it exists because the first three cannot
see the case that was measured: a process created by *production code
under test*. A consumer's process launcher spawned a CLI with ``start_new_session=True``
-- correct for its own group reaping, and the reason nothing above can reach the
payload afterwards. The supervisor is not that payload's parent and was never told
it existed, so lease-EOF cannot reap it; per-test teardown runs inside the process
that gets killed; and the spawn policy can only *warn* about a spawn that a library
the test called performed. The measured result was a ``/bin/sh`` wrapper with
SIGTERM masked, respawning ``sleep 10`` children for 40 hours with its cwd deleted
underneath it.

What makes an unowned payload identifiable without owning it is its PATH: every
such process was started from, or is sitting in, the run's own scratch tree. So the
selector here is each process's cwd (and, where the platform offers it, its argv)
resolved against a known root, and the kill target is the process GROUP that path
belongs to.

The selector is a path and no pattern, deliberately: a `pkill -f` naming this scratch
root killed the operator's own shell during the incident cleanup (exit 144), because
the shell's own command line contained the text being matched. A path under a private,
uuid-named root cannot collide that way, and the own-pid, own-group and foreign-uid
exclusions below make a self-kill unreachable rather than unlikely.

TWO BACKENDS, BECAUSE ONE PLATFORM HAD NO GUARD AT ALL. Reading the
process table was keyed on ``/proc`` existing, so on every Mac
:func:`supported` answered False, the scan found nothing, reaped nothing, and left a
warning as the only trace. This guard is one
of only TWO layers that cover an immortal test payload, so on macOS that contract was
being met by one layer while reading as met by two. The seven tests here that assert a
real reap were red on both Macs, which was the honest signal of it; a ``skipif`` would
have been strictly worse than the red, because it would have made the ABSENCE of
protection invisible. Hence a capability-dispatched backend seam:

* ``procfs`` -- ``/proc/<pid>/{cwd,cmdline,stat}``. Unchanged, and still tried first, so
  a test may plant a synthetic tree via ``procfs_root=`` on any host.
* ``libproc`` -- Darwin's ``proc_listpids`` / ``proc_pidinfo``, via ctypes. Needs no
  privilege: 750 pids enumerable and another same-uid process's cwd readable, measured
  unprivileged on macOS 27 arm64.

DIFFERENCES BETWEEN THE BACKENDS, stated because a backend whose gaps are undocumented
is the same defect one layer down:

* **Darwin offers no argv match, deliberately.** The only argv sources it has are
  ``KERN_PROCARGS2`` and ``ps -o args``, and argv is barred here as an identity or
  liveness signal -- an argv can carry a credential, and this record reaches a durable
  ledger. So ``match_paths`` is empty there and ``matched_on`` can only ever read
  ``cwd``, which is honest: it is the signal the measured leak was actually caught by.
  The digest covers the kernel's ``p_comm`` (the exec basename, as ``/proc/<pid>/comm``
  is) rather than argv, so a digest is comparable within a platform and not across one.
  Nor is it comparable with the ledger, whose spawn and violation digests are over argv:
  each record says which it is (``cmd_digest_of``), and the attribution join never
  matches a ``comm`` digest (:func:`fleet_testkit.temproot._attribute_groups`).
* **A deleted cwd needs no repair on Darwin.** Linux's readlink appends
  ``" (deleted)"`` and the suffix must be stripped; the kernel's ``pvi_cdir`` keeps
  reporting the original clean path, measured. Darwin must therefore NOT strip.
* **A zombie is not waited on Darwin.** ``proc_listpids`` still lists one but
  ``proc_pidinfo`` short-reads it, so its pgid is unknowable and it cannot be
  attributed to the group being reaped -- measured. That is the SAFE direction for the
  death check (a zombie is correctly absent from the live set), and the residual
  pid-table leak is bounded by the rest of the run: the in-run arm is on its last
  breath, and the sweep arm is never the parent of a previous run's payload. Waiting
  every unattributable pid instead would steal an unrelated child's exit status.

BLIND SPOTS, stated because a guard whose blind spot is undocumented is how the
previous leak recurred:

* A process that ``chdir``s out of the scratch tree AND whose argv mentions no path
  inside it is invisible here. Nothing in this package can see it; the managed spawn
  API is the only cover for that shape. On Darwin, where there is no argv rung, that
  blind spot is the whole of "chdir'd out".
* Detection needs a readable process table. On a platform offering neither backend this
  module reports :data:`UNSUPPORTED` rather than an empty list, and every caller
  announces that loudly -- "I could not look" must never render as "nothing was there".
* A pid is confirmed dead by group membership, not by the signal's return value.
  SIGTERM was masked on the measured leak and SIGKILL is the only escalation that
  can be relied on, so death is verified rather than assumed.

ONE PROCESS IS EXEMPT, AND IT IS EXEMPT HERE RATHER THAN BY ITS CWD.
:mod:`fleet_testkit.detached` arms a bounded self-destruct timer whose cwd is ``/``, and
its docstring treats that cwd as the whole of its exemption. It is not: the timer's argv
carries the caller's teardown command, and a teardown routinely names a pidfile inside the
run's scratch tree, so the **argv** rung selected it. Measured on Linux 2026-10-03 --
``cwd="/"``, ``matched_on="argv"`` -- while the same code on Darwin, where this module was
validated, is exempt by construction because that backend has no argv rung at all. The
consequence was the sharpest possible inversion of this module's purpose: the sweep reaped
the one process whose survival is what stops a payload leaking. :data:`DEADLINE_ARGV0` and
the check in :func:`find` make the exemption real on every backend.
"""

from __future__ import annotations

import ctypes
import json
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import identity, ledger

PROCFS_ROOT = Path("/proc")

#: Returned instead of a list when the platform cannot be inspected at all.
UNSUPPORTED = "unsupported"

#: ``$0`` of the bounded self-destruct timer :mod:`fleet_testkit.detached` arms, and the
#: token this module exempts from the scan.
#:
#: Defined HERE, in the module that owns the selector, and imported by ``detached`` --
#: never the reverse and never duplicated. Two independent copies of this string would let
#: the exemption below stop working the moment one was renamed, with nothing going red: the
#: timer would simply start being reaped again, which is the failure the exemption exists
#: to prevent.
DEADLINE_ARGV0 = "fleet-testkit-deadline"

#: The payload-directory prefix :func:`fleet_testkit.detached.start` creates, and the
#: record it writes there once the timer is armed: the one durable link a later sweep has
#: from a surviving process back to the deadline that still bounds it. Owned
#: here, beside :data:`DEADLINE_ARGV0`, for the same reason: the reader is this module's
#: callers, and one spelling cannot drift from another.
DETACHED_DIR_PREFIX = "detached-"
DEADLINE_RECORD = "fleet-testkit-deadline.json"

#: What a group's ``cmd_digest`` was computed over. Only an ``argv`` digest is comparable
#: with the ledger's spawn and violation digests, which are always taken over the argv the
#: spawn was handed; a ``comm`` digest (Darwin's exec basename, see the module docstring)
#: is not, so :func:`fleet_testkit.temproot._attribute_groups` never joins on one.
DIGEST_OF_ARGV = "argv"
DIGEST_OF_COMM = "comm"

_DELETED_SUFFIX = " (deleted)"
_TERM_GRACE_SECONDS = 2.0
_KILL_CONFIRM_SECONDS = 2.0


@dataclass(frozen=True)
class Residue:
    """One live process found rooted in a scratch tree.

    Carries identities and a command DIGEST, never the argv itself: this record
    reaches the durable incident ledger, and an argv can carry a credential.
    """

    pid: int
    pgid: int
    start_token: str | None
    cmd_digest: str
    cmd_digest_of: str
    matched_on: str
    #: Kept in memory for the sweep's deadline-ownership check; a path under
    #: the scanned scratch root, never written to the ledger by :meth:`ReapOutcome.as_record`.
    cwd: str | None = None


@dataclass
class ReapOutcome:
    """What the reaper did to one group, and whether the group is provably gone."""

    pgid: int
    pid: int
    cmd_digest: str
    matched_on: str
    signals: list[str] = field(default_factory=list)
    died: bool = False
    cwd: str | None = None
    start_token: str | None = None
    cmd_digest_of: str = DIGEST_OF_ARGV

    def as_record(self) -> dict:
        return {
            "pgid": self.pgid,
            "pid": self.pid,
            "start_token": self.start_token,
            "cmd_digest": self.cmd_digest,
            "cmd_digest_of": self.cmd_digest_of,
            "matched_on": self.matched_on,
            "signals": list(self.signals),
            "died": self.died,
        }


@dataclass(frozen=True)
class ProcessFacts:
    """What a backend can say about one process, for matching and recording.

    ``match_paths`` and ``cmd_tokens`` are separate on purpose. The first is what may
    be compared against the scratch root; the second is only ever hashed. A backend
    with no safe argv source supplies an empty ``match_paths`` rather than borrowing
    ``cmd_tokens`` for the job, so ``matched_on`` can never name a signal the platform
    does not actually have.
    """

    pid: int
    cwd: str | None
    match_paths: list[str]
    cmd_tokens: list[str]
    #: True only when this process is the deadline timer ``detached.start`` armed, which
    #: is never residue -- see :func:`find`. A backend with no argv source leaves this
    #: False, which is correct there rather than merely safe: with no argv rung the timer
    #: cannot be selected in the first place, because its cwd is ``/``.
    is_deadline_timer: bool = False


class _ProcfsBackend:
    """Linux. ``/proc/<pid>/{cwd,cmdline,stat}``, with an injectable root for tests."""

    name = "procfs"
    argv_rung = True

    def __init__(self, procfs_root: Path) -> None:
        self._root = procfs_root

    def available(self) -> bool:
        return self._root.is_dir()

    @property
    def procfs_root(self) -> Path:
        return self._root

    def pids(self) -> list[int]:
        try:
            entries = sorted(self._root.iterdir())
        except OSError:
            return []
        return [int(entry.name) for entry in entries if entry.name.isdigit()]

    def owned_by_us(self, pid: int) -> bool:
        try:
            return (self._root / str(pid)).stat().st_uid == os.getuid()
        except OSError:
            return False

    def facts(self, pid: int) -> ProcessFacts | None:
        argv = self._argv_of(pid)
        return ProcessFacts(
            pid=pid,
            cwd=self._cwd_of(pid),
            match_paths=argv,
            cmd_tokens=argv,
            # Exact-token membership, not a substring search: a path that merely contains
            # the marker text is a different process and must stay selectable.
            is_deadline_timer=DEADLINE_ARGV0 in argv,
        )

    def _argv_of(self, pid: int) -> list[str]:
        try:
            raw = (self._root / str(pid) / "cmdline").read_bytes()
        except OSError:
            return []
        return [part for part in raw.decode("utf-8", "replace").split("\0") if part]

    def _cwd_of(self, pid: int) -> str | None:
        try:
            target = os.readlink(self._root / str(pid) / "cwd")
        except OSError:
            return None
        # A deleted directory keeps its inode while a process holds it, and readlink
        # reports the original path with this suffix. The measured leak was in exactly
        # that state, so stripping it is load-bearing rather than cosmetic.
        if target.endswith(_DELETED_SUFFIX):
            target = target[: -len(_DELETED_SUFFIX)]
        return target

    def live_members(self, pgid: int) -> list[int]:
        live: list[int] = []
        try:
            entries = list(self._root.iterdir())
        except OSError:
            return live
        for entry in entries:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                stat_line = (entry / "stat").read_text()
            except OSError:
                continue
            tail = stat_line.rpartition(")")[2].split()
            if len(tail) < 3:
                continue
            state, _ppid, member_pgid = tail[0], tail[1], tail[2]
            if member_pgid != str(pgid):
                continue
            if state == "Z":
                try:
                    os.waitpid(pid, os.WNOHANG)
                except (ChildProcessError, OSError):
                    pass
                continue
            live.append(pid)
        return live


# ------------------------------------------------------------------ Darwin / libproc

_PROC_ALL_PIDS = 1
_PROC_PIDTBSDINFO = 3
_PROC_PIDVNODEPATHINFO = 9
_MAXPATHLEN = 1024
_PROC_PIDTHREADINFO = 5
_PROC_PIDLISTTHREADS = 6
#: ``pbi_status`` of a stopped process (sys/proc.h). It reads SRUN for a sleeping one,
#: measured, so the sleep/run distinction comes from the threads instead.
_SSTOP = 4
#: ``pth_run_state`` (mach/thread_info.h) as the procfs state letter, most active first:
#: a process with any running thread is R, as ``ps`` reports it.
_THREAD_STATE_LETTER = ((1, "R"), (4, "D"), (2, "T"), (3, "S"))
_SIZEOF_THREADINFO = 112
_MAX_THREADS = 512

#: Documented sizes of the two structs below. Asserted at runtime rather than trusted:
#: a layout that is silently wrong hands back a PLAUSIBLE path, and a guard that kills
#: process groups cannot afford to act on one. A mismatch disables the backend, which
#: surfaces as the loud UNSUPPORTED warning rather than as a confident wrong answer.
_SIZEOF_VNODEPATHINFO = 2352
_SIZEOF_BSDINFO = 136


class _vinfo_stat(ctypes.Structure):
    _fields_ = [
        ("vst_dev", ctypes.c_uint32),
        ("vst_mode", ctypes.c_uint16),
        ("vst_nlink", ctypes.c_uint16),
        ("vst_ino", ctypes.c_uint64),
        ("vst_uid", ctypes.c_uint32),
        ("vst_gid", ctypes.c_uint32),
        ("vst_atime", ctypes.c_int64),
        ("vst_atimensec", ctypes.c_int64),
        ("vst_mtime", ctypes.c_int64),
        ("vst_mtimensec", ctypes.c_int64),
        ("vst_ctime", ctypes.c_int64),
        ("vst_ctimensec", ctypes.c_int64),
        ("vst_birthtime", ctypes.c_int64),
        ("vst_birthtimensec", ctypes.c_int64),
        ("vst_size", ctypes.c_int64),
        ("vst_blocks", ctypes.c_int64),
        ("vst_blksize", ctypes.c_int32),
        ("vst_flags", ctypes.c_uint32),
        ("vst_gen", ctypes.c_uint32),
        ("vst_rdev", ctypes.c_uint32),
        ("vst_qspare", ctypes.c_int64 * 2),
    ]


class _fsid_t(ctypes.Structure):
    _fields_ = [("val", ctypes.c_int32 * 2)]


class _vnode_info(ctypes.Structure):
    _fields_ = [
        ("vi_stat", _vinfo_stat),
        ("vi_type", ctypes.c_int),
        ("vi_fsid", _fsid_t),
        ("vi_pad", ctypes.c_int),
    ]


class _vnode_info_path(ctypes.Structure):
    _fields_ = [("vip_vi", _vnode_info), ("vip_path", ctypes.c_char * _MAXPATHLEN)]


class _proc_vnodepathinfo(ctypes.Structure):
    _fields_ = [("pvi_cdir", _vnode_info_path), ("pvi_rdir", _vnode_info_path)]


class _proc_bsdinfo(ctypes.Structure):
    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


class _proc_threadinfo(ctypes.Structure):
    _fields_ = [
        ("pth_user_time", ctypes.c_uint64),
        ("pth_system_time", ctypes.c_uint64),
        ("pth_cpu_usage", ctypes.c_int32),
        ("pth_policy", ctypes.c_int32),
        ("pth_run_state", ctypes.c_int32),
        ("pth_flags", ctypes.c_int32),
        ("pth_sleep_time", ctypes.c_int32),
        ("pth_curpri", ctypes.c_int32),
        ("pth_priority", ctypes.c_int32),
        ("pth_maxpriority", ctypes.c_int32),
        ("pth_name", ctypes.c_char * 64),
    ]


def _load_libproc():
    """libc with the two ``proc_*`` entry points bound, or None.

    ``argtypes`` are declared rather than left to ctypes' default int conversion
    because ``proc_pidinfo``'s third parameter is a ``uint64_t``. Letting that default
    is the kind of thing that works on the host it was written on and passes a
    half-register of garbage somewhere else.

    ``CDLL(None)`` is ``dlopen(NULL)``: libSystem is in every Darwin process already.
    ``ctypes.util.find_library("c")`` is not used because a set
    ``DYLD_FALLBACK_LIBRARY_PATH`` (a push gate may export ``/opt/homebrew/lib``)
    replaces its default search list and it returns None.
    """
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.proc_listpids.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        libc.proc_listpids.restype = ctypes.c_int
        libc.proc_pidinfo.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        libc.proc_pidinfo.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    return libc


class _LibprocBackend:
    """Darwin. ``proc_listpids`` / ``proc_pidinfo``, unprivileged, no argv rung.

    Every lookup FAILS CLOSED: a short read, a null path or an unreadable struct makes
    the process simply not ours, never ambiguously ours. Claiming a process of another
    uid would make a ``killpg`` that takes EPERM report ``died=True``, which is the
    inconclusive-reads-as-fine move this package's contract forbids.
    """

    name = "libproc"
    #: See the module docstring: argv is barred here, so the digest is over ``p_comm``.
    argv_rung = False

    def __init__(self) -> None:
        self._libc = _load_libproc() if sys.platform == "darwin" else None

    def available(self) -> bool:
        return (
            self._libc is not None
            and ctypes.sizeof(_proc_vnodepathinfo) == _SIZEOF_VNODEPATHINFO
            and ctypes.sizeof(_proc_bsdinfo) == _SIZEOF_BSDINFO
        )

    def pids(self) -> list[int]:
        """Every pid the kernel will show us.

        Sized from the kernel's own answer plus slack, and retried while the result
        fills the buffer: pids can be created between the sizing call and the real one,
        and a truncated enumeration is a scan that silently misses the leak.
        """
        assert self._libc is not None
        slack = 256
        for _ in range(5):
            need = self._libc.proc_listpids(_PROC_ALL_PIDS, 0, None, 0)
            if need <= 0:
                return []
            count = need // ctypes.sizeof(ctypes.c_int32) + slack
            buf = (ctypes.c_int32 * count)()
            got = self._libc.proc_listpids(
                _PROC_ALL_PIDS, 0, ctypes.byref(buf), ctypes.sizeof(buf)
            )
            if got <= 0:
                return []
            found = got // ctypes.sizeof(ctypes.c_int32)
            if found < count:
                return sorted({pid for pid in buf[:found] if pid > 0})
            slack *= 4
        return []  # pragma: no cover - the pid table does not grow this fast

    def _bsdinfo(self, pid: int) -> _proc_bsdinfo | None:
        assert self._libc is not None
        info = _proc_bsdinfo()
        got = self._libc.proc_pidinfo(
            pid, _PROC_PIDTBSDINFO, 0, ctypes.byref(info), ctypes.sizeof(info)
        )
        # A SHORT read is not a partial answer to be salvaged. A zombie answers this
        # way (measured), and so does a pid that exited mid-scan.
        return info if got == ctypes.sizeof(info) else None

    def owned_by_us(self, pid: int) -> bool:
        info = self._bsdinfo(pid)
        return info is not None and info.pbi_uid == os.getuid()

    def _cwd_of(self, pid: int) -> str | None:
        assert self._libc is not None
        vpi = _proc_vnodepathinfo()
        got = self._libc.proc_pidinfo(
            pid, _PROC_PIDVNODEPATHINFO, 0, ctypes.byref(vpi), ctypes.sizeof(vpi)
        )
        if got <= 0:
            return None
        # Deliberately NOT stripping _DELETED_SUFFIX. Measured on macOS 27: a process
        # whose cwd has been rmtree'd keeps reporting the original CLEAN path, so there
        # is nothing to strip -- and stripping a suffix the kernel never writes would
        # be dead code pretending to be a safeguard.
        return vpi.pvi_cdir.vip_path.decode("utf-8", "replace") or None

    def facts(self, pid: int) -> ProcessFacts | None:
        info = self._bsdinfo(pid)
        if info is None:
            return None
        comm = info.pbi_comm.decode("utf-8", "replace")
        return ProcessFacts(
            pid=pid,
            cwd=self._cwd_of(pid),
            # No argv rung: see the module docstring. An empty list here is what keeps
            # `matched_on` from ever claiming a signal this platform cannot supply.
            match_paths=[],
            cmd_tokens=[comm] if comm else [],
            # Left False deliberately. `p_comm` is the exec basename ("sh"), so the marker
            # is not visible here -- and no exemption is needed, because with no argv rung
            # the timer's cwd of "/" is the only signal and it never matches a scratch
            # root. That asymmetry is exactly why the Linux defect went unseen: this
            # module was validated on a Mac, where the timer is exempt by construction.
            is_deadline_timer=False,
        )

    def live_members(self, pgid: int) -> list[int]:
        """Non-zombie members of ``pgid``.

        A zombie is excluded by construction rather than by a state test: it is still
        listed by ``proc_listpids`` but ``proc_pidinfo`` short-reads it, so its pgid is
        unknowable and it never matches. That is the direction the death check needs --
        a SIGKILLed child must not read as alive. See the module docstring for why it
        is not then waited.
        """
        live: list[int] = []
        for pid in self.pids():
            info = self._bsdinfo(pid)
            if info is not None and info.pbi_pgid == pgid:
                live.append(pid)
        return live

    def group_snapshot(self, pgid: int) -> list[dict]:
        """Pid, state letter and ``p_comm`` of each non-zombie member of ``pgid``.

        ``p_comm`` and not argv, for the same reason :meth:`facts` has no argv rung.
        """
        members = []
        for pid in self.pids():
            info = self._bsdinfo(pid)
            if info is not None and info.pbi_pgid == pgid:
                members.append(
                    {
                        "pid": pid,
                        "state": "T"
                        if info.pbi_status == _SSTOP
                        else self._thread_state(pid),
                        "args": info.pbi_comm.decode("utf-8", "replace"),
                    }
                )
        return members

    def _thread_state(self, pid: int) -> str:
        """The procfs-style state letter of ``pid``'s most active thread, or ``?``."""
        assert self._libc is not None
        if ctypes.sizeof(_proc_threadinfo) != _SIZEOF_THREADINFO:
            return "?"
        threads = (ctypes.c_uint64 * _MAX_THREADS)()
        got = self._libc.proc_pidinfo(
            pid, _PROC_PIDLISTTHREADS, 0, ctypes.byref(threads), ctypes.sizeof(threads)
        )
        states = set()
        for thread in threads[: max(got, 0) // ctypes.sizeof(ctypes.c_uint64)]:
            info = _proc_threadinfo()
            if self._libc.proc_pidinfo(
                pid,
                _PROC_PIDTHREADINFO,
                thread,
                ctypes.byref(info),
                ctypes.sizeof(info),
            ) == ctypes.sizeof(info):
                states.add(info.pth_run_state)
        return next(
            (letter for state, letter in _THREAD_STATE_LETTER if state in states), "?"
        )


def libproc_group_snapshot(pgid: int) -> list[dict] | None:
    """:meth:`_LibprocBackend.group_snapshot`, or None where libproc is unavailable."""
    backend = _LibprocBackend()
    return backend.group_snapshot(pgid) if backend.available() else None


def _backend(*, procfs_root: Path = PROCFS_ROOT):
    """The first backend that can actually read this host's process table, or None.

    procfs is tried FIRST and unconditionally, which is what keeps ``procfs_root=``
    working as a seam on every host -- including a Mac, where a test can plant a
    synthetic tree and drive the Linux rung that this platform does not itself take.

    Lazily, via a generator: this runs on every 50ms liveness poll, and constructing
    ``_LibprocBackend`` eagerly would make a Linux host pay a ``CDLL`` per poll for a
    backend it never selects. Small -- 0.26ms per call,
    measured -- but it is pure waste on the platform that does not need it.
    """

    def candidates():
        yield _ProcfsBackend(procfs_root)
        yield _LibprocBackend()

    for backend in candidates():
        if backend.available():
            return backend
    return None


def supported(*, procfs_root: Path = PROCFS_ROOT) -> bool:
    """Whether this platform can be inspected for residue."""
    return _backend(procfs_root=procfs_root) is not None


def has_argv_rung(*, procfs_root: Path = PROCFS_ROOT) -> bool:
    """Whether this host's backend reads process argv, and so can see the deadline marker.

    False on Darwin by design (module docstring) and with no backend at all. Callers that
    need argv-derived evidence -- the deadline-timer check, a digest join against the
    ledger -- key on this capability, never on ``sys.platform``.
    """
    backend = _backend(procfs_root=procfs_root)
    return backend is not None and backend.argv_rung


def unsupported_reason(*, procfs_root: Path = PROCFS_ROOT) -> str:
    """Why no backend is available, naming what is missing rather than guessing.

    A warning that says "this platform exposes no /proc" on a Mac names a true fact
    that is not the reason, which is how the Darwin gap stayed open: the message was
    accurate and useless. This one reports every rung it tried.
    """
    return (
        f"no readable process table (sys.platform={sys.platform!r}): "
        f"{procfs_root} is not a directory, and Darwin's libproc is "
        + ("unavailable" if sys.platform == "darwin" else "not applicable here")
    )


def is_deadline_timer(pid: int, *, procfs_root: Path = PROCFS_ROOT) -> bool:
    """Whether ``pid`` is, right now, a deadline timer still waiting to fire.

    False wherever that cannot be shown: no backend, an unreadable or zombie entry (whose
    argv reads empty), a timer that already ``exec``\\ed its teardown, or a backend with no
    argv rung. A caller deferring a verdict on this answer therefore fails toward acting.
    """
    backend = _backend(procfs_root=procfs_root)
    if backend is None or not backend.owned_by_us(pid):
        return False
    facts = backend.facts(pid)
    return facts is not None and facts.is_deadline_timer


def deadline_owner(cwd: str | None) -> dict | None:
    """The deadline facts for a process whose cwd is ``cwd``, or ``None`` if it has none.

    ``None`` means no payload directory of this module encloses ``cwd``. Otherwise the
    answer carries the recorded ``timer_pid`` and ``deadline_at`` and an ``armed`` verdict
    that is True only when ALL of these are proved, because deferring a leak verdict is
    the claim that needs proof and ``leak`` is the default:

    * the record parses and names an integer pid and a numeric deadline;
    * the deadline has not passed;
    * that pid is the SAME process the record was written for (boot and start token,
      never ``kill(pid, 0)`` alone, which a recycled pid answers);
    * it is still the timer -- its argv still carries :data:`DEADLINE_ARGV0`.
      This also rules out a zombie (empty argv) and a timer that already ``exec``\\ed its
      teardown, and it makes the verdict ``False`` on a backend with no argv rung.
    """
    if not cwd:
        return None
    path = Path(cwd)
    directory = next(
        (
            candidate
            for candidate in (path, *path.parents)
            if candidate.name.startswith(DETACHED_DIR_PREFIX)
            and (candidate / DEADLINE_RECORD).exists()
        ),
        None,
    )
    if directory is None:
        return None
    try:
        record = json.loads((directory / DEADLINE_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    if not isinstance(record, dict):
        return {"timer_pid": None, "deadline_at": None, "armed": False}
    pid = record.get("timer_pid")
    deadline_at = record.get("deadline_at")
    token = record.get("timer_start_token")
    boot = record.get("boot_token")
    pid_ns = record.get("pid_ns")
    armed = (
        isinstance(pid, int)
        and pid > 1
        and isinstance(deadline_at, (int, float))
        and time.time() < deadline_at
        and isinstance(token, str)
        and identity.liveness(
            pid,
            token,
            boot if isinstance(boot, str) else None,
            pid_ns if isinstance(pid_ns, str) else None,
        )
        is identity.Liveness.ALIVE
        and is_deadline_timer(pid)
    )
    return {"timer_pid": pid, "deadline_at": deadline_at, "armed": armed}


def _root_prefixes(root: Path) -> list[str]:
    """Every spelling of ``root`` the kernel might legitimately report a cwd as.

    MEASURED on macOS: ``tempfile.gettempdir()`` answers ``/var/folders/...`` while the
    kernel reports a cwd under ``/private/var/folders/...``, because ``/var`` is a
    symlink. A single ``str(root)`` prefix test therefore matches NOTHING there even
    once the process table is readable -- a second, quieter inertness waiting behind the
    first. Linux's ``/proc/<pid>/cwd`` readlink is already fully resolved, so the extra
    spelling is inert there rather than a behaviour change, and both spellings name the
    same private uuid-named root, so neither widens what can collide.
    """
    spellings = [str(root)]
    try:
        resolved = os.path.realpath(root)
    except OSError:  # pragma: no cover - realpath on a str does not raise here
        resolved = ""
    if resolved and resolved not in spellings:
        spellings.append(resolved)
    return spellings


def _under(candidate: str, prefixes: list[str]) -> bool:
    return any(
        candidate == prefix or candidate.startswith(prefix + os.sep)
        for prefix in prefixes
    )


def _match(prefixes: list[str], cwd: str | None, match_paths: list[str]) -> str | None:
    if cwd is not None and _under(cwd, prefixes):
        return "cwd"
    for part in match_paths:
        if _under(part, prefixes):
            return "argv"
    return None


def find(root: Path, *, procfs_root: Path = PROCFS_ROOT) -> list[Residue] | str:
    """Every live process rooted in ``root``, or :data:`UNSUPPORTED`.

    Excludes this process and anything sharing its process group, so a caller can
    never be handed its own group to kill.
    """
    backend = _backend(procfs_root=procfs_root)
    if backend is None:
        return UNSUPPORTED
    prefixes = _root_prefixes(root)
    own_pid = os.getpid()
    try:
        own_pgid = os.getpgid(0)
    except OSError:  # pragma: no cover - getpgid(0) does not fail on POSIX
        own_pgid = -1
    found: list[Residue] = []
    for pid in backend.pids():
        if pid == own_pid or not backend.owned_by_us(pid):
            continue
        facts = backend.facts(pid)
        if facts is None:
            continue  # Exited mid-scan, or unreadable; never ambiguously ours.
        if facts.is_deadline_timer:
            # NOT residue: this is the self-destruct deadline, and reaping it would
            # delete the only thing left that will kill the payload it bounds.
            #
            # `detached` documents the timer as exempt because its cwd is "/", and that
            # half is true -- but the exemption was never ENFORCED against the argv rung,
            # and the timer's argv carries the caller's teardown command, which routinely
            # names a path inside the scratch root. MEASURED on Linux 2026-10-03:
            # cwd="/", matched_on="argv", argv[-1] a pidfile under the scanned root. So
            # the sweep selected the one process whose death makes the leak permanent.
            #
            # The direction of the remaining risk is deliberate. A forged marker costs
            # one missed reap, which the deadline and the next run's sweep still cover; a
            # false selection costs the cleanup mechanism itself and the payload becomes
            # the 7h21m orphan again. Those are not symmetric, so this errs toward
            # exempting.
            continue
        matched = _match(prefixes, facts.cwd, facts.match_paths)
        if matched is None:
            continue
        try:
            pgid = os.getpgid(pid)
        except (OSError, ProcessLookupError):
            continue  # Exited between the scan and here; nothing to own.
        if pgid <= 1 or pgid == own_pgid:
            continue
        found.append(
            Residue(
                pid=pid,
                pgid=pgid,
                start_token=identity.start_token(pid, procfs_root=procfs_root),
                cmd_digest=ledger.cmd_digest(facts.cmd_tokens),
                cmd_digest_of=DIGEST_OF_ARGV if backend.argv_rung else DIGEST_OF_COMM,
                matched_on=matched,
                cwd=facts.cwd,
            )
        )
    return found


def _killpg(pgid: int, sig: int) -> bool:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    return True


def _live_members(pgid: int, procfs_root: Path = PROCFS_ROOT) -> list[int]:
    """Members of ``pgid`` that are not zombies, via whichever backend this host has.

    :func:`identity.group_alive` cannot be used for the death check here, and the
    difference is not academic: on the in-run arm the leaked process is a CHILD of
    the pytest process, so a SIGKILL leaves a zombie until someone waits it, and
    ``killpg(pgid, 0)`` on a zombie succeeds. That read "still alive" for a process
    that was provably dead, which would have reported ``died=False`` on every
    successful in-run reap -- and, because the sweep gates tree deletion on
    ``died``, would have quietly disabled scratch reclamation too. Caught by the
    escalation test rather than in review.

    With no backend at all this answers an empty list, i.e. "gone". That is the one
    place in this module where the inconclusive direction is deliberate and safe:
    :func:`find` already refused to produce a residue to reap, so nothing calls this
    with a group it has not first proved it can see.
    """
    backend = _backend(procfs_root=procfs_root)
    if backend is None:
        return []
    return backend.live_members(pgid)


def _gone(pgid: int, deadline: float) -> bool:
    while time.monotonic() < deadline:
        if not _live_members(pgid):
            return True
        time.sleep(0.05)
    return not _live_members(pgid)


def _confirm_killed(pgid: int, deadline: float) -> bool:
    """Poll until ``pgid`` is empty, RE-SENDING SIGKILL to whatever is still in it.

    One ``killpg`` does not necessarily empty a group whose leader is forking. Measured
    1 trial in 20 on macOS: the SIGKILL landed while the masked shell was between
    ``fork`` and its own death, so the fresh ``sleep`` child was already in the group
    but had not existed when the signal was delivered to its members. It survived with
    ``ppid=1`` for the rest of its 5-second sleep and the reap reported ``died=False``.

    That direction is SAFE -- the sweep gates tree deletion on ``died``, so a straggler
    keeps its evidence rather than losing it -- but "the group survived its reap" is the
    hazard this whole module exists for, so converging is better than reporting. The
    leader is already dead after the first KILL, so no further children can appear and
    this terminates.

    Re-delivery is gated on having just OBSERVED a member of the group, never sent
    blind, and it is not recorded as another escalation step: ``signals`` names the
    decisions taken, and this is one decision delivered more than once.
    """
    while True:
        members = _live_members(pgid)
        if not members:
            return True
        if time.monotonic() >= deadline:
            return False
        _killpg(pgid, signal.SIGKILL)
        time.sleep(0.05)


def reap(residues: list[Residue]) -> list[ReapOutcome]:
    """TERM -> grace -> KILL each distinct group, and VERIFY it is gone.

    Escalation is unconditional past the grace window rather than conditional on
    the TERM appearing to work: SIGTERM was masked on the measured leak, and its
    ``killpg`` still returned success.
    """
    outcomes: list[ReapOutcome] = []
    seen: set[int] = set()
    for residue in residues:
        if residue.pgid in seen:
            continue
        seen.add(residue.pgid)
        outcome = ReapOutcome(
            pgid=residue.pgid,
            pid=residue.pid,
            cmd_digest=residue.cmd_digest,
            matched_on=residue.matched_on,
            cwd=residue.cwd,
            start_token=residue.start_token,
            cmd_digest_of=residue.cmd_digest_of,
        )
        if _killpg(residue.pgid, signal.SIGTERM):
            outcome.signals.append("SIGTERM")
        if not _gone(residue.pgid, time.monotonic() + _TERM_GRACE_SECONDS):
            if _killpg(residue.pgid, signal.SIGKILL):
                outcome.signals.append("SIGKILL")
            outcome.died = _confirm_killed(
                residue.pgid, time.monotonic() + _KILL_CONFIRM_SECONDS
            )
        else:
            outcome.died = True
        outcomes.append(outcome)
    return outcomes


def find_and_reap(root: Path, *, procfs_root: Path = PROCFS_ROOT) -> list[ReapOutcome]:
    """Convenience for the two call sites. ``UNSUPPORTED`` yields no outcomes."""
    residues = find(root, procfs_root=procfs_root)
    if residues == UNSUPPORTED or not residues:
        return []
    return reap(residues)  # type: ignore[arg-type]
