"""A self-destruct deadline for a test payload that detaches from every owner.

THE MEASURED ESCAPE. A sub-agent's reproduction started a tmux server
from test code. Seven hours and twenty-one minutes after the agent had finished and
reported, this was still running on a macOS development machine:

    PID    PPID  ELAPSED   COMM
    18929     1  07:21:52  /opt/homebrew/bin/tmux      <- orphaned tmux SERVER
    18930 18929  07:21:52  /tmp/repro-tozg/bin2/bash
    19135 18960  07:21:48  claude                      <- a REAL Claude Code process

Both of the layers a test suite relies on against an immortal test
payload missed it, and each missed for its own reason:

1. **Every ownership-keyed layer was blind.** The supervisor, the per-test teardown and
   the spawn policy all key on "we created this". The process a test creates here is the
   tmux *client*, which exits in milliseconds; the server is forked by that client, calls
   ``setsid``, and is PPID 1 with a process group of its own before the client returns.
   Re-measured 2026-10-01 on this machine: a server started by ``tmux -S sock
   new-session -d`` reported ``ppid=1`` and ``pgid==pid`` within one second. So there is
   no parent to wait, and no group the launcher's own ``killpg`` can reach.
2. **The path-keyed** :mod:`fleet_testkit.residue` **guard looked in the wrong place.**
   It scans the run's scratch root; a tmux server inherits its cwd from the client that
   started it, and that client's cwd was the agent's worktree. Measured in the same probe:
   with the launch cwd outside the scratch root, ``residue.find(scratch_root)`` returned
   ``[]`` while ``residue.find(launch_cwd)`` returned the server and its children. The
   Darwin backend added later would therefore still have missed this one -- right
   method, wrong place.

What actually caught it was a worktree audit, incidentally, because the orphan's cwd
blocked a worktree reap. Had the agent worked in ``/tmp``, nothing would ever have looked.

THIS MODULE CLOSES BOTH HALVES, and neither half is optional:

* **The cwd is forced under the run's scratch root.** The payload is launched from a
  private directory inside ``scratch_root``, so whatever it daemonizes into inherits a cwd
  the existing path-keyed guard can already see. That is option (b) of the three the issue
  put up, and it closes the gap by construction rather than by remembering. Option (a) --
  teaching the scan to sweep the session's worktree roots -- is REJECTED and must stay
  rejected: several peer sessions are live on this machine at any time, a worktree root is
  shared state rather than a private uuid-named tree, and a scan that reaped there would
  kill another session's processes.
* **A self-destruct deadline is armed before the payload exists.** This is the layer that
  survives the owner's death, and the one the contract already required and did not have.
  The timer is a ``/bin/sh`` that sleeps once and then ``exec``s the caller's teardown
  command. It is bounded BY CONSTRUCTION -- one sleep, no loop, no retry, no respawn -- so
  the worst case is that the teardown runs late, never that nothing runs.

WHY THE TIMER IS DELIBERATELY EXEMPT FROM THE RESIDUE SCAN. Reaping the timer would
delete the only thing left that will kill the payload, so a path-keyed sweep that selected
it would make the leak it exists to prevent *more* likely. Its safety rests entirely on
being bounded, which is why the program it runs is three lines with no loop in them, and
why :func:`start` validates the deadline before it will arm anything.

The cwd of ``/`` is necessary for that exemption and WAS NOT SUFFICIENT. This
paragraph previously claimed the cwd was the whole of it. The scan also matches **argv**,
and the timer's argv carries the caller's teardown command, which routinely names a
pidfile inside the scratch root -- so on Linux the sweep selected the timer every time,
measured. The exemption is now enforced by :data:`fleet_testkit.residue.DEADLINE_ARGV0`,
which is why ``_TIMER_ARGV0`` below is imported from that module instead of written twice.

WHAT THIS CANNOT DO. It cannot cover a payload whose launch does not go through
:func:`start`; the only enforcement for that is the ``detached_payload`` fixture being the
documented way to start one. And it says nothing about a payload that ``chdir``s out of
the directory it was launched in -- that is the blind spot :mod:`fleet_testkit.residue`
already states, unchanged here.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import identity, policy, residue, spawn

#: Default self-destruct deadline. Long enough that no legitimate payload is cut off
#: mid-test, short enough that a leak is measured in minutes rather than the 7h21m that
#: prompted this module.
DEFAULT_DEADLINE_SECONDS = 600.0

_LAUNCH_TIMEOUT_SECONDS = 60.0
_TEARDOWN_TIMEOUT_SECONDS = 30.0

#: How long :meth:`DetachedPayload.close` waits for the teardown command's effect to
#: become visible in the process table before it forces the group itself. A teardown is
#: asynchronous -- ``tmux kill-server`` returns as soon as the server accepts the
#: command, not when its children are gone.
_SETTLE_SECONDS = 5.0
_POLL_SECONDS = 0.05

#: One sleep, then the teardown. No loop and no retry, which is the whole of the
#: boundedness argument: a reader can see the total lifetime from the source.
#:
#: ``$1`` is the deadline and the rest is the teardown argv. The sleep's exit status is
#: deliberately NOT tested: if ``sleep`` fails, running the teardown immediately is the
#: safe direction (the payload dies early and the owning test fails loudly), whereas
#: ``|| exit 0`` would leave a payload with no deadline at all and nothing to say so.
_TIMER_PROGRAM = 'sleep "$1"\nshift\nexec "$@"\n'

#: Imported rather than spelled again: :mod:`fleet_testkit.residue` exempts exactly this
#: token from its scan, so a second copy here could drift and silently re-expose the timer
#: to the sweep that must never reap it.
_TIMER_ARGV0 = residue.DEADLINE_ARGV0
_PAYLOAD_DIR_PREFIX = residue.DETACHED_DIR_PREFIX
_DEADLINE_RECORD = residue.DEADLINE_RECORD
_DEADLINE_SCHEMA = 1


class DeadlineRefused(RuntimeError):
    """The deadline could not be armed, so no payload was launched."""


@dataclass
class CloseRecord:
    """What :meth:`DetachedPayload.close` found, for the fixture to turn into a verdict.

    ``forced`` being non-empty means the caller's teardown command did not finish the job
    and this module had to signal the group -- a contract violation by the test, not a
    success to be swallowed.
    """

    teardown_returncode: int | None = None
    forced: list[residue.ReapOutcome] = field(default_factory=list)
    deadline_still_armed: bool = False

    @property
    def clean(self) -> bool:
        return (
            self.teardown_returncode == 0
            and not self.forced
            and not self.deadline_still_armed
        )

    def describe(self) -> str:
        parts = [f"teardown_returncode={self.teardown_returncode}"]
        if self.forced:
            parts.append(
                "forced="
                + ",".join(
                    f"pgid={outcome.pgid}(died={outcome.died})"
                    for outcome in self.forced
                )
            )
        if self.deadline_still_armed:
            parts.append("deadline_still_armed=True")
        return " ".join(parts)


class DetachedPayload:
    """A handle on a payload this process is neither the parent nor the owner of.

    There is deliberately no pid here. The payload's pid is unknowable to the launcher in
    the shape this module exists for -- the server forks itself away before the client
    returns -- so every statement made about it is made through its cwd, which is the one
    link the launcher does control.
    """

    def __init__(
        self,
        *,
        cwd: Path,
        teardown_argv: list[str],
        timer: subprocess.Popen,
        deadline_seconds: float,
        launch,
    ) -> None:
        self.cwd = cwd
        self.teardown_argv = teardown_argv
        self.deadline_seconds = deadline_seconds
        #: The ``CompletedProcess`` of the command that created the payload. A detaching
        #: launcher's own exit status is the only direct evidence the caller gets.
        self.launch = launch
        self._timer = timer
        self._closed: CloseRecord | None = None

    @property
    def timer_pid(self) -> int:
        return self._timer.pid

    @property
    def armed(self) -> bool:
        """Whether the self-destruct timer is still waiting to fire."""
        return self._timer.poll() is None

    def residue(self) -> list[residue.Residue]:
        """Live processes still rooted in this payload's directory.

        An unsupported platform answers ``[]`` rather than raising: :func:`start` is only
        reachable on a host that can run the supervisor, and an inconclusive read here
        must not be the thing that decides a group is alive.
        """
        found = residue.find(self.cwd)
        return [] if found == residue.UNSUPPORTED else found

    def close(self, *, settle: float = _SETTLE_SECONDS) -> CloseRecord:
        """Run the teardown, verify the payload is gone, and only then disarm.

        Idempotent: a second call returns the first call's record rather than tearing
        down a payload that has since been replaced by an unrelated pid.
        """
        if self._closed is not None:
            return self._closed
        record = CloseRecord(teardown_returncode=self._teardown())
        leftover = self._wait_until_empty(settle)
        if leftover:
            record.forced = residue.reap(leftover)
        gone = not leftover or all(outcome.died for outcome in record.forced)
        # The disarm is GATED on the payload being provably gone, not sequenced after an
        # attempt to remove it. A timer killed while its payload is still alive takes the
        # last remaining bound on that payload's life with it.
        if gone:
            self._disarm()
        record.deadline_still_armed = self.armed
        self._closed = record
        return record

    def __enter__(self) -> DetachedPayload:
        return self

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False

    # ------------------------------------------------------------------- internals

    def _teardown(self) -> int | None:
        """Run the caller's teardown command through the managed path.

        A teardown command is short-lived and ownable, so it goes through
        :mod:`fleet_testkit.spawn` like any other test subprocess. Its failure is
        recorded rather than raised: the caller still needs the rest of this method's
        verification, and the deadline is still armed behind it.
        """
        try:
            result = spawn.run(
                self.teardown_argv, timeout=_TEARDOWN_TIMEOUT_SECONDS, check=False
            )
        except Exception:  # noqa: BLE001 - a failed teardown is a RESULT here, and the
            # deadline remains armed behind it. Raising would skip the verification below
            # and leave the caller with no record at all.
            return None
        return result.returncode

    def _wait_until_empty(self, settle: float) -> list[residue.Residue]:
        deadline = time.monotonic() + settle
        while True:
            found = self.residue()
            if not found or time.monotonic() >= deadline:
                return found
            time.sleep(_POLL_SECONDS)

    def _disarm(self) -> None:
        """End the timer and reap it, so it leaves neither a process nor a zombie."""
        pid = self._timer.pid
        try:
            pgid = os.getpgid(pid)
        except OSError:
            pgid = pid
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if self._timer.poll() is not None:
                break
            try:
                os.killpg(pgid, sig)
            except (OSError, ProcessLookupError):
                break
            try:
                self._timer.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                continue
        try:
            self._timer.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def start(
    launch_argv,
    *,
    teardown_argv,
    scratch_root,
    deadline_seconds: float = DEFAULT_DEADLINE_SECONDS,
    env=None,
    launch_timeout: float = _LAUNCH_TIMEOUT_SECONDS,
) -> DetachedPayload:
    """Launch a detaching payload with a deadline already armed behind it.

    ``launch_argv`` is the command that CREATES the payload and is expected to exit
    promptly -- ``tmux new-session -d``, a daemonising launcher, a double-forking script.
    ``teardown_argv`` must end the payload and must be IDEMPOTENT: it is run by
    :meth:`DetachedPayload.close` and, independently, by the timer if the deadline is
    reached, so it will sometimes run against a payload that is already gone.

    Arming comes BEFORE the launch and the launch is gated on it. The reverse order
    leaves a window in which the payload exists with no bound on its life, which is the
    whole failure being fixed; and a launch that RAISES deliberately leaves the deadline
    armed, because a failed launch may still have detached something.
    """
    seconds = _validated_deadline(deadline_seconds)
    teardown = [str(part) for part in teardown_argv]
    if not teardown:
        raise DeadlineRefused(
            "a detached payload needs a teardown command: no external layer owns it, "
            "so there is nothing else for its deadline to run"
        )
    cwd = Path(scratch_root) / f"{_PAYLOAD_DIR_PREFIX}{uuid.uuid4().hex[:12]}"
    cwd.mkdir(parents=True, exist_ok=False)
    timer = _arm(teardown, seconds)
    _write_deadline_record(cwd, timer.pid, time.time() + seconds)
    launch = spawn.run(
        [str(part) for part in launch_argv],
        cwd=str(cwd),
        env=env,
        timeout=launch_timeout,
        check=False,
    )
    return DetachedPayload(
        cwd=cwd,
        teardown_argv=teardown,
        timer=timer,
        deadline_seconds=seconds,
        launch=launch,
    )


def _validated_deadline(seconds) -> float:
    """A deadline that cannot be armed is refused before anything is launched.

    Validated here rather than in the shell, because the timer program does not test
    ``sleep``'s exit status -- a non-numeric deadline there would make the teardown fire
    at once, which is loud but is not what the caller asked for.
    """
    try:
        value = float(seconds)
    except (TypeError, ValueError) as exc:
        raise DeadlineRefused(f"deadline is not a number: {seconds!r}") from exc
    # ``not (value > 0)`` also rejects NaN, which compares False against everything.
    if not (value > 0) or value == float("inf"):
        raise DeadlineRefused(
            f"deadline must be a positive, finite number of seconds: {seconds!r}"
        )
    return value


def _arm(teardown_argv: list[str], seconds: float) -> subprocess.Popen:
    """Start the bounded timer, in its own session and rooted outside every scratch tree.

    ``start_new_session=True`` is what lets it outlive this process, which is the point:
    the layer that covers an owner's death cannot be owned by that owner. The raw spawn is
    sanctioned for the same reason -- routing it through the managed API would register it
    with the supervisor, and the supervisor would reap it at session end, which is exactly
    the moment it is most needed.
    """
    argv = [
        "/bin/sh",
        "-c",
        _TIMER_PROGRAM,
        _TIMER_ARGV0,
        f"{seconds:g}",
        *teardown_argv,
    ]
    try:
        with policy.sanctioned():
            # fleet-testkit: allow -- deliberately unowned and bounded, see above.
            return subprocess.Popen(
                argv,
                cwd="/",
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
    except OSError as exc:
        raise DeadlineRefused(
            f"could not arm a self-destruct deadline, so no payload was launched: {exc}"
        ) from exc


def _write_deadline_record(cwd: Path, timer_pid: int, deadline_at: float) -> None:
    """Record which timer bounds this payload and when it fires.

    Not fatal when it cannot be written: the deadline is armed either way, and a missing
    record only makes a later sweep classify a survivor as ``leak``, the safe direction.
    """
    record = {
        "schema": _DEADLINE_SCHEMA,
        "timer_pid": timer_pid,
        "timer_start_token": identity.start_token(timer_pid),
        "boot_token": identity.boot_id(),
        "pid_ns": identity.pid_namespace(),
        "deadline_at": deadline_at,
    }
    try:
        (cwd / _DEADLINE_RECORD).write_text(
            json.dumps(record, sort_keys=True), encoding="utf-8"
        )
    except OSError:
        return
