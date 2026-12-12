"""A payload that detaches from every owner, and the two layers that must cover it.

The measured instance was a real tmux server that survived its test by 7h21m.
Nothing here uses tmux: it is not installed on every fleet host, and a `skipif` would make
the ABSENCE of this protection invisible on the hosts that matter -- which is the exact
mistake an earlier fix recorded. So the payload is the measured SHAPE, built from POSIX
primitives that exist everywhere: a double-forking launcher that leaves a grandchild with
``ppid=1``, its own session and process group, and the launcher's cwd.

That the shape is faithful is asserted, not assumed: every test below that depends on the
payload being unownable checks ``ppid == 1`` first. The real tmux measurement behind it was
taken by hand on macOS 2026-10-01 and is recorded in :mod:`fleet_testkit.detached` --
``tmux -S sock new-session -d`` produced a server at ``ppid=1, pgid==pid`` within a second,
with its cwd inherited from the client and ``residue.find(scratch_root)`` returning ``[]``.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fleet_testkit_nested_helpers import wait_gone

from fleet_testkit import (
    detached,
    incidents,
    ledger,
    residue,
    settings,
    spawn,
    temproot,
)

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX process groups and sessions only"
)

# Double-fork, setsid, detach the inherited fds, record the surviving pid, then sleep. The
# middle process exits, so the grandchild is reparented to init -- which is how a tmux
# server, and every other daemonising launcher, leaves nothing for an ownership-keyed layer
# to hold.
#
# The /dev/null redirection is NOT cosmetic and is what a real daemon does for the same
# reason. Measured while writing this: without it the grandchild keeps the managed
# launcher's capture pipes open, so `spawn.run`'s read-to-EOF never completes and every
# launch costs its full timeout. A payload that holds its launcher's stdout is a different
# bug from the one under test here, and letting it ride would have made every test in this
# file slow for a reason none of them name.
_DAEMONIZER = """
import os, sys, time
pidfile, lifetime = sys.argv[1], float(sys.argv[2])
if os.fork():
    os._exit(0)
os.setsid()
if os.fork():
    os._exit(0)
# Its own group leader, so the pid it records below IS its pgid. Measured on macOS: a
# real tmux server comes out `pgid == pid` the same way. Without this the grandchild
# inherits the middle process's group, the recorded pid names no group at all, and a
# teardown that signals `-$pid` silently kills nothing -- which is how the first version
# of this file "passed" its teardown and was caught only by close()'s own cwd scan.
os.setpgid(0, 0)
null = os.open(os.devnull, os.O_RDWR)
for fd in (0, 1, 2):
    os.dup2(null, fd)
with open(pidfile, "w") as handle:
    handle.write(str(os.getpid()))
    handle.flush()
    os.fsync(handle.fileno())
time.sleep(lifetime)
"""

# Idempotent by construction: a missing pidfile and an already-dead group both succeed,
# because this same command runs from close() AND, independently, from the deadline.
_KILL_RECORDED_GROUP = """
[ -f "$1" ] || exit 0
kill -9 -"$(cat "$1")" 2>/dev/null
exit 0
"""

_DEFAULT_LIFETIME = 120.0


def _launch_argv(pidfile: Path, lifetime: float = _DEFAULT_LIFETIME) -> list[str]:
    return [sys.executable, "-c", _DAEMONIZER, str(pidfile), str(lifetime)]


def _teardown_argv(pidfile: Path) -> list[str]:
    return ["/bin/sh", "-c", _KILL_RECORDED_GROUP, "teardown", str(pidfile)]


def _wait_for_pid(pidfile: Path, timeout: float = 20.0) -> int:
    """The detached payload's own pid, read from the file it writes after setsid.

    A handshake rather than a sleep: without it a fast host and a slow host test different
    things, and a test that proceeds before the payload has detached is not testing the
    shape it names.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            raw = pidfile.read_text(encoding="utf-8").strip()
        except OSError:
            raw = ""
        if raw.isdigit():
            return int(raw)
        time.sleep(0.02)
    raise AssertionError(f"the payload never recorded its pid in {pidfile}")


def _alive(pid: int) -> bool:
    """Alive means running, not merely present.

    A zombie still answers ``kill(pid, 0)``, and since the supervisor became a child
    subreaper a payload that ``close()`` kills sits as the supervisor's
    zombie until its next adopted-zombie wait. Where procfs exists the state field decides;
    elsewhere the signal probe is the best answer available.
    """
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    if not residue.PROCFS_ROOT.exists():
        return True
    try:
        stat_line = (residue.PROCFS_ROOT / str(pid) / "stat").read_text()
    except OSError:
        return False
    _, _, after_comm = stat_line.rpartition(")")
    fields = after_comm.split()
    return not fields or fields[0] != "Z"


def _orphaned_from_us(pid: int) -> bool:
    """The payload's parent is nothing this test process still owns.

    Before the subreaper that meant ``ppid == 1``. Since the supervisor arms
    ``PR_SET_CHILD_SUBREAPER`` on Linux, a payload whose launcher exited reparents onto the
    supervisor instead: adopted, and reaped on run loss, which is the arm's purpose. Either
    adopter satisfies the shape these tests name, because nothing in this process tree owns
    the payload. What they must still refuse is a parent that is this process itself.
    """
    ppid = _ppid(pid)
    if ppid is None or ppid == os.getpid():
        return False
    if ppid == 1:
        return True
    try:
        cmdline = (residue.PROCFS_ROOT / str(ppid) / "cmdline").read_bytes()
    except OSError:
        return False
    return b"fleet_testkit.supervisor" in cmdline


def _ppid(pid: int) -> int | None:
    """``ppid`` through whichever backend this host has, never through argv."""
    backend = residue._backend()
    if backend is None:
        return None
    info = getattr(backend, "_bsdinfo", None)
    if info is not None:
        record = info(pid)
        return None if record is None else record.pbi_ppid
    try:
        stat_line = (residue.PROCFS_ROOT / str(pid) / "stat").read_text()
    except OSError:
        return None
    tail = stat_line.rpartition(")")[2].split()
    return int(tail[1]) if len(tail) >= 2 else None


def _reap_group(pid: int | None) -> None:
    """This test module's own cleanup, for the controls that are MEANT to leak.

    Refuses this process's own group explicitly. An earlier draft passed ``os.getpid()``
    as a "nothing to clean" sentinel, which would have SIGKILLed the whole test run -- the
    same self-kill :mod:`fleet_testkit.residue` makes unreachable by construction.
    """
    if pid is None or pid <= 1:
        return
    try:
        pgid = os.getpgid(pid)
    except (OSError, ProcessLookupError):
        return
    if pgid <= 1 or pgid == os.getpgid(0):
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        return
    wait_gone(pgid, timeout=5.0)


def _scanned_root(request) -> Path:
    """The tree the path-keyed layer actually scans, RESOLVED.

    The resolution is load-bearing on macOS and inert on Linux: ``_scanned_root`` builds
    its path from ``tempfile.gettempdir()``, which answers ``/var/folders/...`` there,
    while ``tmp_path`` is already resolved to ``/private/var/folders/...``. A containment
    test between the two unresolved spellings is false for a payload that is genuinely
    inside. :func:`fleet_testkit.residue._root_prefixes` carries both spellings for the
    same reason.
    """
    root = temproot._scanned_root(request.config)
    assert root is not None, (
        "this run has no scanned scratch root, so the path-keyed layer is not "
        "present and these tests cannot say anything about it"
    )
    return Path(os.path.realpath(root))


class TestTheEscapeThisModuleExistsFor:
    """The measurement, reproduced. These two document the gap rather than a fix."""

    def test_given_a_payload_launched_outside_the_scratch_root_then_no_layer_can_see_it(
        self, request, tmp_path
    ):
        """Both covering layers miss the same payload, each for its own reason.

        This is the 7h21m orphan in miniature: unownable because it is PPID 1, and
        invisible to the path-keyed guard because it inherited a cwd in the agent's
        worktree rather than in the run's scratch tree.

        THE PIDFILE MUST LIVE IN ``outside`` TOO, and that is the whole shape of the test
        rather than a detail. The guard's blind spot is "chdir'd out AND argv
        naming nothing inside the root" -- BOTH conjuncts. A pidfile under ``tmp_path``
        puts a scratch-root path straight into the payload's argv, so the argv rung sees
        it and the escape is not reproduced at all. That is what this arm did until now;
        it passed only on Darwin, where there is no argv rung to defeat, so the Linux
        reading of it was red for an honest reason.
        """
        outside = Path(tempfile.mkdtemp(prefix="k2cvb-outside-"))
        pidfile = outside / "control.pid"
        pid = None
        try:
            spawn.run(_launch_argv(pidfile), cwd=str(outside), timeout=30)
            pid = _wait_for_pid(pidfile)

            assert _orphaned_from_us(pid), (
                f"the payload is not orphaned (ppid={_ppid(pid)}, this process is "
                f"{os.getpid()}), so this test is not exercising the unownable shape it names"
            )
            scanned = _scanned_root(request)
            found = residue.find(scanned)
            assert found != residue.UNSUPPORTED
            assert all(entry.pid != pid for entry in found), (
                f"pid {pid} was launched outside {scanned} yet the scan selected it; "
                "this test no longer reproduces the escape"
            )
            outside_found = residue.find(outside)
            assert any(entry.pid == pid for entry in outside_found), (
                "the guard cannot see the payload in its OWN directory either, so the "
                f"gap is not the one measured: {outside_found}"
            )
        finally:
            _reap_group(pid)
            shutil.rmtree(outside, ignore_errors=True)

    def test_negative_control_given_no_deadline_then_the_same_payload_outlives_the_test(
        self, tmp_path
    ):
        """Without a deadline the payload simply survives.

        This is the control for every assertion below. If the payload died on its own,
        every "the deadline killed it" test in this file would pass against a no-op.
        """
        outside = Path(tempfile.mkdtemp(prefix="k2cvb-control-"))
        pidfile = tmp_path / "control.pid"
        pid = None
        try:
            spawn.run(_launch_argv(pidfile), cwd=str(outside), timeout=30)
            pid = _wait_for_pid(pidfile)

            time.sleep(3.0)

            assert _alive(pid), (
                "the unbounded payload died by itself within 3s, so the deadline tests "
                "below prove nothing"
            )
        finally:
            if pid is not None:
                _reap_group(pid)
            shutil.rmtree(outside, ignore_errors=True)


class TestTheDeadlineSurvivesTheOwnersDeath:
    def test_given_an_abandoned_payload_when_its_deadline_passes_then_it_kills_itself(
        self, tmp_path
    ):
        """The regression test. ``close()`` is never called, exactly as the agent that
        produced the measured orphan never called it, and no layer above owns the payload.

        The deadline is the only thing left -- and the control above proves the payload
        would otherwise have run for its full 120 seconds.
        """
        pidfile = tmp_path / "abandoned.pid"
        detached.start(
            _launch_argv(pidfile),
            teardown_argv=_teardown_argv(pidfile),
            scratch_root=tmp_path,
            deadline_seconds=2.0,
        )
        pid = _wait_for_pid(pidfile)
        assert _orphaned_from_us(pid), (
            f"payload is not orphaned (ppid={_ppid(pid)}, this process is {os.getpid()})"
        )

        assert wait_gone(pid, timeout=30.0), (
            f"the abandoned payload (pid={pid}) outlived its 2s self-destruct deadline"
        )

    def test_given_a_payload_started_through_start_then_the_path_guard_can_see_it(
        self, request, tmp_path
    ):
        """The other half: the cwd is forced under the scanned root, so the layer that
        missed the measured orphan now covers this one too.

        Paired with the escape test above, which asserts the same scan does NOT see a
        payload launched anywhere else -- the two together are the before and after.
        """
        pidfile = tmp_path / "visible.pid"
        payload = detached.start(
            _launch_argv(pidfile),
            teardown_argv=_teardown_argv(pidfile),
            scratch_root=tmp_path,
            deadline_seconds=60.0,
        )
        try:
            pid = _wait_for_pid(pidfile)
            scanned = _scanned_root(request)

            found = residue.find(scanned)

            assert found != residue.UNSUPPORTED
            assert any(entry.pid == pid for entry in found), (
                f"pid {pid} runs in {payload.cwd} but the scan of {scanned} missed it"
            )
            assert payload.cwd.is_relative_to(scanned)
        finally:
            payload.close()

    def test_given_the_deadline_timer_then_the_path_guard_does_not_select_it(
        self, request, tmp_path
    ):
        """The timer must stay exempt. Reaping it would delete the only thing left that
        will kill the payload, so a scan that selected it would make the leak MORE likely
        -- and that exemption is load-bearing enough to pin."""
        pidfile = tmp_path / "exempt.pid"
        payload = detached.start(
            _launch_argv(pidfile),
            teardown_argv=_teardown_argv(pidfile),
            scratch_root=tmp_path,
            deadline_seconds=60.0,
        )
        try:
            _wait_for_pid(pidfile)
            found = residue.find(_scanned_root(request))

            assert found != residue.UNSUPPORTED
            assert all(entry.pid != payload.timer_pid for entry in found), (
                f"the scan selected the deadline timer itself (pid={payload.timer_pid})"
            )
        finally:
            payload.close()


class TestClose:
    def test_given_a_working_teardown_then_the_payload_and_the_timer_are_both_gone(
        self, tmp_path
    ):
        pidfile = tmp_path / "closed.pid"
        payload = detached.start(
            _launch_argv(pidfile),
            teardown_argv=_teardown_argv(pidfile),
            scratch_root=tmp_path,
            deadline_seconds=60.0,
        )
        pid = _wait_for_pid(pidfile)

        record = payload.close()

        assert record.clean, record.describe()
        assert not _alive(pid)
        assert not payload.armed
        assert not _alive(payload.timer_pid)

    def test_given_a_teardown_that_does_nothing_then_close_forces_the_group_and_says_so(
        self, tmp_path
    ):
        """A teardown command that returns 0 and leaves the payload running must not read
        as a clean close. The verification is the cwd scan, never the exit status."""
        pidfile = tmp_path / "ignored.pid"
        payload = detached.start(
            _launch_argv(pidfile),
            teardown_argv=["/bin/sh", "-c", "exit 0"],
            scratch_root=tmp_path,
            deadline_seconds=60.0,
        )
        pid = _wait_for_pid(pidfile)

        record = payload.close(settle=0.5)

        assert not record.clean
        assert record.teardown_returncode == 0
        assert record.forced, "close() reported a clean teardown of a live payload"
        assert all(outcome.died for outcome in record.forced)
        assert not _alive(pid)

    def test_given_a_group_that_cannot_be_killed_then_the_deadline_is_left_armed(
        self, tmp_path, monkeypatch
    ):
        """The disarm is GATED on the payload being gone.

        An unkillable group cannot be produced as the same uid -- SIGKILL always lands --
        so the reap's verdict is faked, which is the narrowest possible seam: everything
        downstream of ``died`` is the real code path.
        """
        pidfile = tmp_path / "stuck.pid"
        payload = detached.start(
            _launch_argv(pidfile),
            teardown_argv=["/bin/sh", "-c", "exit 0"],
            scratch_root=tmp_path,
            deadline_seconds=60.0,
        )
        pid = _wait_for_pid(pidfile)
        monkeypatch.setattr(
            detached.residue,
            "reap",
            lambda found: [
                residue.ReapOutcome(
                    pgid=entry.pgid,
                    pid=entry.pid,
                    cmd_digest=entry.cmd_digest,
                    matched_on=entry.matched_on,
                    signals=["SIGTERM", "SIGKILL"],
                    died=False,
                )
                for entry in found
            ],
        )
        try:
            record = payload.close(settle=0.5)

            assert record.deadline_still_armed, (
                "the timer was disarmed while its payload was reported as surviving, "
                "which removes the last bound on that payload's life"
            )
            assert payload.armed
        finally:
            monkeypatch.undo()
            payload._closed = None
            payload.close()
            _reap_group(pid)

    def test_given_close_called_twice_then_the_first_record_is_returned_unchanged(
        self, tmp_path
    ):
        """A second teardown would signal whatever pid the file now names, which after a
        pid-table wrap is somebody else's process."""
        pidfile = tmp_path / "twice.pid"
        payload = detached.start(
            _launch_argv(pidfile),
            teardown_argv=_teardown_argv(pidfile),
            scratch_root=tmp_path,
            deadline_seconds=60.0,
        )
        _wait_for_pid(pidfile)

        first = payload.close()

        assert payload.close() is first


class TestArmingPrecedesTheLaunch:
    def test_given_a_deadline_that_cannot_be_armed_then_nothing_is_launched(
        self, tmp_path
    ):
        """The launch is GATED on the arming, not merely sequenced after it: a payload
        that exists before its deadline does has a window with no bound on its life."""
        pidfile = tmp_path / "never.pid"

        with pytest.raises(detached.DeadlineRefused):
            detached.start(
                _launch_argv(pidfile),
                teardown_argv=_teardown_argv(pidfile),
                scratch_root=tmp_path,
                deadline_seconds=0,
            )

        assert not pidfile.exists(), "a payload was launched with no deadline behind it"

    @pytest.mark.parametrize("bad", [0, -1, "soon", float("inf"), float("nan"), None])
    def test_given_an_unusable_deadline_then_it_is_refused_before_anything_runs(
        self, tmp_path, bad
    ):
        with pytest.raises(detached.DeadlineRefused):
            detached.start(
                ["/bin/true"],
                teardown_argv=["/bin/true"],
                scratch_root=tmp_path,
                deadline_seconds=bad,
            )

    def test_given_no_teardown_command_then_the_payload_is_refused(self, tmp_path):
        """A deadline with nothing to run is not a deadline."""
        with pytest.raises(detached.DeadlineRefused):
            detached.start(["/bin/true"], teardown_argv=[], scratch_root=tmp_path)


class TestTheFixtureIsTheEnforcement:
    def test_given_the_fixture_then_a_closed_payload_leaves_nothing_behind(
        self, detached_payload, tmp_path
    ):
        pidfile = tmp_path / "fixture.pid"
        payload = detached_payload(
            _launch_argv(pidfile),
            teardown_argv=_teardown_argv(pidfile),
            deadline_seconds=60.0,
        )
        pid = _wait_for_pid(pidfile)
        assert _alive(pid)

        payload.close()

        assert not _alive(pid)

    def test_given_the_fixture_then_the_scratch_root_defaults_to_the_scanned_tree(
        self, request, detached_payload, tmp_path
    ):
        """The default is what makes the path-keyed layer cover the payload. A caller
        passing its own root could reopen the measured gap, so the DEFAULT matters."""
        pidfile = tmp_path / "default.pid"
        payload = detached_payload(
            _launch_argv(pidfile),
            teardown_argv=_teardown_argv(pidfile),
            deadline_seconds=60.0,
        )
        _wait_for_pid(pidfile)

        assert payload.cwd.is_relative_to(tmp_path)
        assert payload.cwd.is_relative_to(_scanned_root(request))


_ABANDONING_TEST = "tests/test_abandons.py::test_abandons_by_design"


def _dead_run_root(parent: Path, token: str, ledger_run_id: str) -> Path:
    """A run root whose run FINISHED (``finished_fail``) and is provably dead.

    ``finished_fail`` is the owner state that classifies as ``leak``, so whatever
    keeps a group out of ``leak`` below is the deadline and nothing else. A stale boot
    token is the deterministic DEAD verdict; a fabricated pid is not (see
    test_scratch_residue.py's retention tests).
    """
    root = parent / f"run-{token}"
    (root / "pytest").mkdir(parents=True)
    temproot._write_owner(
        root / "owner.json",
        {
            "schema": 2,
            "pid": 1,
            "start_token": "0",
            "boot_token": "boot-from-a-previous-uptime",
            "created_at": time.time(),
            "repo": "x",
            "state": "finished_fail",
            "ledger_run_id": ledger_run_id,
            "origin": {"schema": 2, "worktree": str(parent), "repo": "x"},
        },
    )
    return root


def _plant_spawn_record(ledger_run_id: str, payload: detached.DetachedPayload) -> None:
    """The dead run's own ledger, naming the test that spawned this payload.

    The digest is read off the LIVE payload rather than recomputed from its argv, so the
    join the sweep performs is the one it would perform on a real dead run's ledger.
    """
    found = payload.residue()
    assert found, f"the payload in {payload.cwd} is not visible to the scan"
    # pid and start token too, as the supervisor's own spawn record carries them: on a
    # backend with no argv rung that identity is the only join.
    ledger.Ledger(ledger_run_id).append(
        "spawn",
        pid=found[0].pid,
        start_token=found[0].start_token,
        cmd_digest=found[0].cmd_digest,
        nodeid=_ABANDONING_TEST,
    )


def _assert_the_no_argv_outcome(
    written: list[dict], pid: int, payload: detached.DetachedPayload
) -> None:
    """What a backend with no argv rung must record for an armed deadline: a leak.

    By design (``residue`` module docstring): argv is barred there, so the timer's marker
    is invisible, ``is_deadline_timer`` stays False and deferral -- the claim that needs
    proof -- fails toward acting. The deadline facts are still recorded, unconfirmed.
    """
    assert [incident.get("cause") for incident in written] == [incidents.LEAK], written
    groups = [group for incident in written for group in incident["groups"]]
    assert [group["pid"] for group in groups] == [pid], groups
    deadline = groups[0].get("deadline")
    assert isinstance(deadline, dict), f"no deadline facts recorded: {groups}"
    assert deadline["timer_pid"] == payload.timer_pid
    assert deadline["armed"] is False, deadline


def _sweep(tmp_path: Path, monkeypatch, parent: Path) -> None:
    """Run the REAL configure-time sweep over ``parent`` and nothing else on the host."""
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    own = parent / "run-own"
    own.mkdir(exist_ok=True)
    config = SimpleNamespace(rootpath=tmp_path, getini=lambda _name: "3")
    temproot._sweep_abandoned_roots(config, own)


def _residue_incidents(root: Path) -> list[dict]:
    records, _ = ledger.Ledger(temproot._residue_ledger_id(root)).read()
    return [record for record in records if record.get("kind") == "incident"]


class TestTheSweepDefersADeadlineOwnedPayload:
    """A payload its self-destruct deadline still owns is not a leak yet.

    Measured 2026-10-08 on a shared Linux build host: the host latch fired ``cause=leak`` naming
    ``TestTheDeadlineSurvivesTheOwnersDeath``, a test that abandons its payload BY DESIGN
    behind a 2 s deadline. Deferral is the claim that needs proof, so every arm that
    cannot prove the timer still owns the payload stays ``leak``.
    """

    def test_given_a_dead_runs_payload_whose_deadline_is_armed_when_the_sweep_finds_it_then_the_incident_names_the_timer_and_is_not_a_leak(
        self, tmp_path, monkeypatch
    ):
        parent = tmp_path / settings.DEFAULT_MANAGED_FAMILY
        root = _dead_run_root(parent, "armed", ledger_run_id="dead-run-armed")
        pidfile = root / "pytest" / "armed.pid"
        armed_at = time.time()
        payload = detached.start(
            _launch_argv(pidfile),
            teardown_argv=_teardown_argv(pidfile),
            scratch_root=root / "pytest",
            deadline_seconds=60.0,
        )
        try:
            pid = _wait_for_pid(pidfile)
            _plant_spawn_record("dead-run-armed", payload)

            _sweep(tmp_path, monkeypatch, parent)

            written = _residue_incidents(root)
            assert written, "the sweep found the payload but wrote no incident at all"
            if not residue.has_argv_rung():
                _assert_the_no_argv_outcome(written, pid, payload)
                return
            causes = [incident.get("cause") for incident in written]
            assert incidents.LEAK not in causes, (
                "a payload its armed deadline still owns was classified as a leak "
                f"against the test that abandoned it by design: {written}"
            )
            groups = [group for incident in written for group in incident["groups"]]
            assert [group["pid"] for group in groups] == [pid], groups
            deadline = groups[0].get("deadline")
            assert isinstance(deadline, dict), f"no deadline facts recorded: {groups}"
            assert deadline["timer_pid"] == payload.timer_pid
            assert abs(deadline["deadline_at"] - (armed_at + 60.0)) < 10.0, deadline
            assert deadline["armed"] is True
            assert ledger.open_incidents() == [], (
                "a deadline-owned incident was left open, so it can refuse its origin"
            )
        finally:
            payload.close()

    def test_given_a_payload_whose_timer_is_gone_and_whose_deadline_passed_when_the_sweep_finds_it_then_it_is_a_leak_naming_the_test(
        self, tmp_path, monkeypatch
    ):
        """The failure path: nothing bounds this payload any more, so it IS a leak."""
        parent = tmp_path / settings.DEFAULT_MANAGED_FAMILY
        root = _dead_run_root(parent, "unarmed", ledger_run_id="dead-run-unarmed")
        pidfile = root / "pytest" / "unarmed.pid"
        payload = detached.start(
            _launch_argv(pidfile),
            teardown_argv=_teardown_argv(pidfile),
            scratch_root=root / "pytest",
            deadline_seconds=1.0,
        )
        pid = None
        try:
            pid = _wait_for_pid(pidfile)
            payload._disarm()
            assert not payload.armed, "the timer this test spawned is still running"
            time.sleep(1.5)
            assert _alive(pid), "the payload died on its own; the arm is not exercised"
            _plant_spawn_record("dead-run-unarmed", payload)

            _sweep(tmp_path, monkeypatch, parent)

            written = _residue_incidents(root)
            assert [incident.get("cause") for incident in written] == [incidents.LEAK]
            (group,) = written[0]["groups"]
            assert group["nodeid"] == _ABANDONING_TEST, group
            assert group.get("deadline", {}).get("armed") is False, group
            assert [incident["run_id"] for incident in ledger.open_incidents()] == [
                temproot._residue_ledger_id(root)
            ]
        finally:
            _reap_group(pid)

    def test_given_a_deadline_record_whose_timer_identity_does_not_match_when_the_sweep_finds_the_payload_then_it_is_a_leak(
        self, tmp_path, monkeypatch
    ):
        """A recycled pid answers ``kill(pid, 0)``; only the start token tells the
        original timer from an impostor, and an unproved owner is no owner."""
        parent = tmp_path / settings.DEFAULT_MANAGED_FAMILY
        root = _dead_run_root(parent, "forged", ledger_run_id="dead-run-forged")
        pidfile = root / "pytest" / "forged.pid"
        payload = detached.start(
            _launch_argv(pidfile),
            teardown_argv=_teardown_argv(pidfile),
            scratch_root=root / "pytest",
            deadline_seconds=60.0,
        )
        try:
            _wait_for_pid(pidfile)
            record_path = payload.cwd / residue.DEADLINE_RECORD
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record["timer_start_token"] = "not-the-timer"
            record_path.write_text(json.dumps(record), encoding="utf-8")

            _sweep(tmp_path, monkeypatch, parent)

            written = _residue_incidents(root)
            assert [incident.get("cause") for incident in written] == [incidents.LEAK]
            assert written[0]["groups"][0]["deadline"]["armed"] is False
        finally:
            payload.close()
