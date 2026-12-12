"""Non-reusable process identity and tri-state liveness.

PIDs are reused. Every ownership decision in this package is therefore keyed on
a *start token* — a per-boot process start identity — alongside the pid, and on
a boot identity alongside that, so nothing recorded before a reboot can be
mistaken for something running now.

Liveness is deliberately tri-state. ALIVE / DEAD / UNKNOWN, and only DEAD is
actionable. A permission error, an unparseable stat line, or a lookup failure
resolves UNKNOWN and leaves the caller with nothing to do. An inconclusive probe
is never a licence to act, and it is never a licence to call something fine
either — that conflation is what let a previous guard stay green through real
corruption.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from enum import Enum
from pathlib import Path

from . import policy

ALIVE = "ALIVE"
DEAD = "DEAD"
UNKNOWN = "UNKNOWN"

PROCFS_ROOT = Path("/proc")
_SUBPROCESS_TIMEOUT_SECONDS = 10


class Liveness(str, Enum):
    ALIVE = ALIVE
    DEAD = DEAD
    UNKNOWN = UNKNOWN


def _probe(argv: list[str]) -> subprocess.CompletedProcess:
    """Run one of this module's own fallback probes, marked as the managed path.

    SANCTIONED, and the sanctioning is the point. The spawn policy attributes a process
    creation to the innermost TEST-PATH frame on the stack, so an unsanctioned probe in
    here is reported against whatever line of a test happened to call ``residue.find`` --
    with the advice "use fleet_testkit.spawn", at a call site that creates no process.
    Measured on a macOS development machine, where neither rung finds ``/proc`` so
    both fall through to a subprocess: ``test_scratch_residue.py`` reported 10 call sites,
    three of them (lines 191, 218, 357) plain ``residue.find`` calls. False locations in a
    violation report train people to stop reading it.

    These probes cannot go through :mod:`fleet_testkit.spawn` instead: that requires a
    supervisor lease, and this module is called from the supervisor itself, from
    ``pytest_configure`` before any lease exists, and from the temp-root plugin which is
    independently loadable. They are synchronous, read-only, deadlined and reaped by
    ``subprocess.run`` before it returns, so nothing here can outlive its caller -- which
    is the property the policy exists to enforce.
    """
    with policy.sanctioned():
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            check=False,
            timeout=_SUBPROCESS_TIMEOUT_SECONDS,
        )


def boot_id(*, procfs_root: Path = PROCFS_ROOT) -> str:
    """A per-boot identity, or ``"unknown"`` when it cannot be read.

    A recorded boot id that differs from the current one resolves DEAD by
    construction: nothing recorded before a reboot can still be running. That
    makes reboot the one case decidable without touching the process table.

    A CAPABILITY ladder, not a ``platform.system()`` dispatch — see
    :func:`start_token` for the measurement that forced the change.
    """
    try:
        value = (
            (procfs_root / "sys/kernel/random/boot_id")
            .read_text(encoding="ascii", errors="replace")
            .strip()
        )
    except OSError:
        value = ""
    if value:
        return value

    sysctl = shutil.which("sysctl")
    if sysctl is None:
        return "unknown"
    try:
        out = _probe([sysctl, "-n", "kern.bootsessionuuid"])
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def start_token(pid: int, *, procfs_root: Path = PROCFS_ROOT) -> str | None:
    """A start identity for `pid` that a recycled pid cannot forge.

    Field 22 of ``/proc/<pid>/stat`` (`starttime`, jiffies since boot) where procfs is
    readable, otherwise ``ps -o lstart=``, which is only second-resolution — coarse, but
    a recycled pid would have to land in the same second AND be re-examined against a
    pgid that is still live, and the caller pairs the two.

    Returns None when the pid does not exist or the token cannot be read; the
    caller must treat None as UNKNOWN, never as "no longer ours".

    A CAPABILITY LADDER, NOT A PLATFORM DISPATCH, and the difference is the whole point.
    This function WRITES the owner record's start token; its sibling
    a consumer's liveness reader READS it back, and that one has always been a
    capability ladder. While this one dispatched on ``platform.system()`` the two agreed
    only where each platform's FIRST rung happened to work. Measured on macOS by forcing
    the writer's platform string and denying the reader procfs, all four cases disagreed —
    including ``platform.system() == "Linux"``, so this was never only about exotic hosts:
    a hardened container, procfs mounted ``hidepid``, or procfs simply absent gives a
    Linux host a writer that answers None and a reader that answers a real ``ps`` token.
    An anonymous record read against a live token is a token MISMATCH, which resolves DEAD
    and authorizes deleting a live session's temp root. That is G91 rebuilt out of the
    fix for G91.

    ``procfs_root`` is a seam and not an option: with the dispatch gone, the fallback rung
    is what needs pinning, and without the seam it would be exercisable only on a host that
    lacks procfs — which is the same "a Darwin-only arm is unobserved, not covered" trap
    G101 recorded. Both ladders now take it, so the agreement is asserted rung by rung.
    """
    try:
        raw = (procfs_root / str(pid) / "stat").read_text(
            encoding="ascii", errors="replace"
        )
    except OSError:
        raw = ""
    if raw:
        # comm can contain spaces and parentheses; fields after the last ')'.
        close = raw.rfind(")")
        if close != -1:
            fields = raw[close + 2 :].split()
            if len(fields) >= 20:
                # field 22 overall = index 19 after pid and comm
                return fields[19]

    ps = shutil.which("ps")
    if ps is None:
        return None
    try:
        out = _probe([ps, "-o", "lstart=", "-p", str(pid)])
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        # A dead pid, or one too large for the platform, exits non-zero with no rows.
        return None
    return out.stdout.strip() or None


#: What :func:`pid_namespace` answers on a kernel that has no pid namespaces at all, so one
#: process table is the only one there is. Distinct from ``"unknown"``, which means a Linux
#: namespace exists and could not be read.
NO_PID_NAMESPACES = "none"


def pid_namespace(
    *, procfs_root: Path = PROCFS_ROOT, platform: str = sys.platform
) -> str:
    """The pid namespace this process's pids are numbered in.

    A pid names a process only inside the namespace that issued it. A recorder in one
    namespace and a reader in another look the same number up in different process
    tables, so the reader's answer says nothing about the recorder.

    Three answers, and :func:`liveness` treats them differently: the namespace link on
    Linux; :data:`NO_PID_NAMESPACES` on a kernel without the feature, where two records
    agreeing on it really do share one process table; ``"unknown"`` on Linux when the link
    is hidden or denied, which never matches anything, because two unreadable namespaces
    are not evidence of one shared table.
    """
    if not platform.startswith("linux"):
        return NO_PID_NAMESPACES
    try:
        return os.readlink(procfs_root / "self" / "ns" / "pid")
    except OSError:
        return "unknown"


def liveness(
    pid: int,
    token: str | None,
    recorded_boot: str | None = None,
    recorded_pid_ns: str | None = None,
) -> Liveness:
    """Resolve whether the process recorded as (pid, token) is still running.

    The pairing is what makes this safe. A live pid whose start token differs
    from the recorded one is a *recycled* pid and resolves DEAD — the original
    process is gone — while the caller is separately forbidden from signalling
    the impostor.

    The process table is consulted only when the record was written in this reader's
    pid namespace. A record naming another namespace, or none, is UNKNOWN: measured on
    a Linux build host, a sweeper in a bwrap pid namespace found a live host run's pid absent,
    read it DEAD and deleted that run's scratch root under it. A reboot is still
    decidable without the process table, so the boot check comes first.

    Windows is UNKNOWN past the boot check: ``os.kill(pid, 0)`` there is not a probe
    (signal 0 is ``CTRL_C_EVENT``, any other number ``TerminateProcess``), and this package
    carries no query-only probe of its own.
    """
    if recorded_boot and recorded_boot != "unknown":
        current = boot_id()
        if current != "unknown" and current != recorded_boot:
            return Liveness.DEAD
    current_pid_ns = pid_namespace()
    if (
        recorded_pid_ns is None
        or current_pid_ns == "unknown"
        or recorded_pid_ns != current_pid_ns
    ):
        return Liveness.UNKNOWN
    if sys.platform == "win32":
        return Liveness.UNKNOWN
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return Liveness.DEAD
    except PermissionError:
        # The pid exists but belongs to someone else. That is not our process,
        # but it is also not a safe thing to reason further about.
        return Liveness.UNKNOWN
    except OSError:
        return Liveness.UNKNOWN
    if token is None:
        return Liveness.UNKNOWN
    current_token = start_token(pid)
    if current_token is None:
        return Liveness.UNKNOWN
    return Liveness.ALIVE if current_token == token else Liveness.DEAD


def group_alive(pgid: int) -> bool:
    """True while any member of process group `pgid` is live.

    Signalling a process GROUP is safe against pid recycling for as long as any
    member is alive: POSIX will not reassign a pid that still names a live
    process group, so a successful signal proves the group is the one we
    created. The residual is the fully-dead-group case, where by definition
    there is nothing left to leak.
    """
    if pgid <= 1:
        # 0 means "my own process group" and negative values are broadcast
        # forms. Neither is ever a group this package created, and signalling
        # either would be exactly the collateral damage this package forbids.
        return False
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    except OSError:
        return False
    return True
