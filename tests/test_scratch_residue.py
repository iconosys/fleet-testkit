"""The `scratch_residue` guard, driven against real leaking nested runs.

Every test here runs pytest inside pytest, for the reason the harness docstring
gives: "the run went red", "the controller was SIGKILLed" and "the next run
refused to start" are all statements about a run, and none can be made from inside
the run that has to report them.

The payload shape is the measured one, not an approximation of it: a
`/bin/sh` wrapper written into the run's own scratch tree, spawned with a RAW
`subprocess.Popen(start_new_session=True)` so the supervisor never owns it, with
SIGTERM masked and a `sleep` loop underneath. That is what a consumer's CLI wrapper
produces when the test that exercises its timeout path is killed mid-window.
"""

from __future__ import annotations

import os
import signal
import sys
import tempfile
import time
from pathlib import Path

import pytest
from fleet_testkit_nested_helpers import group_alive, wait_gone

from fleet_testkit import residue, scratch, settings, temproot

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX process groups and /proc only"
)

# Raw, unowned, SIGTERM-masked, rooted in tmp_path -- which lives under the managed
# run root, which is the only handle anything has on it once the run is gone.
UNOWNED_PAYLOAD = """
def test_abandons_an_unowned_payload(tmp_path):
    script = tmp_path / "payload.sh"
    script.write_text("trap '' TERM\\nwhile :; do sleep 5; done\\n")
    script.chmod(0o755)
    proc = subprocess.Popen(
        ["/bin/sh", str(script)],
        cwd=str(tmp_path),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    record(os.getpgid(proc.pid))
    time.sleep(0.5)
"""


def _isolated(nested, **overrides):
    """Nested env with its own private managed run-root family.

    Without this the nested run publishes into the real managed family under ``/tmp``,
    and its cross-run sweep would act on the developer's other roots.

    The private base is set through ``FLEET_TESTKIT_SCRATCH_ROOT``, not through ``TMPDIR``
    alone. ``TMPDIR`` used to be sufficient because ``_managed_parent`` read only
    ``tempfile.gettempdir()``; now the knob outranks it, so a helper that set
    only ``TMPDIR`` would have the run publish somewhere other than the directory this
    function hands back for inspection. ``TMPDIR`` is still set, because it isolates the
    child's other temporary files too.
    """
    tmpdir = nested.root.parent / "nested-tmp"
    tmpdir.mkdir(exist_ok=True)
    env = nested.env(TMPDIR=str(tmpdir), **{scratch.ENV_ROOT: str(tmpdir)}, **overrides)
    return env, tmpdir


def _run_roots(tmpdir: Path) -> list[Path]:
    return sorted((tmpdir / settings.DEFAULT_MANAGED_FAMILY).glob("run-*"))


class TestTheRunThatLeaksGoesRed:
    def test_given_an_unowned_payload_in_the_scratch_tree_when_the_session_finishes_then_it_is_reaped_and_the_run_is_red(
        self, nested, sentinel_source
    ):
        nested.write("test_sample.py", sentinel_source(UNOWNED_PAYLOAD))
        env, _tmpdir = _isolated(nested)

        result = nested.run(env=env)

        assert result.pgids, f"the sample never reported a pgid\n{result.output}"
        pgid = result.pgids[0]
        assert wait_gone(pgid), (
            f"the unowned payload survived the run (pgid={pgid})\n{result.output}"
        )
        assert result.returncode != 0, (
            f"the leak was reaped but the run stayed green -- silent reaping\n{result.output}"
        )
        assert "still alive inside this run's scratch tree" in result.output

    def test_negative_control_given_the_residue_scan_is_disabled_then_the_payload_survives_and_the_run_is_green(
        self, nested, sentinel_source
    ):
        # NEGATIVE CONTROL. Identical sample, one guarantee switched off. A PASS
        # here would mean the test above cannot be distinguished from a no-op.
        nested.write("test_sample.py", sentinel_source(UNOWNED_PAYLOAD))
        env, _tmpdir = _isolated(
            nested,
            FLEET_TESTKIT_NEGATIVE_CONTROL="1",
            FLEET_TESTKIT_DISABLE="residue_scan",
        )

        result = nested.run(env=env)

        assert result.pgids, f"the sample never reported a pgid\n{result.output}"
        pgid = result.pgids[0]
        assert group_alive(pgid), (
            "the control did not leak, so the guard above proves nothing "
            f"(pgid={pgid})\n{result.output}"
        )
        assert result.returncode == 0, (
            f"the control run went red for another reason\n{result.output}"
        )


class TestTheRunAfterAnAbruptDeathReportsIt:
    def test_given_a_sigkilled_run_left_an_unowned_payload_when_the_next_run_starts_then_it_is_reaped_and_the_incident_blocks_the_run(
        self, nested, sentinel_source
    ):
        """The only arm that survives the owner's death, so the only one that
        covers what was actually measured: the run is SIGKILLed mid-payload, so no
        hook, fixture or ``finally`` of its own ever executes again."""
        nested.write("test_sample.py", sentinel_source(UNOWNED_PAYLOAD))
        env, tmpdir = _isolated(nested)

        killed = nested.run(env=env, kill_after=60)

        assert killed.returncode != 0
        pgid = killed.pgids[0]
        assert group_alive(pgid), (
            "the payload did not survive the SIGKILL, so this test is not "
            f"exercising the arm it names (pgid={pgid})"
        )
        abandoned = _run_roots(tmpdir)
        assert abandoned, "the killed run published no managed root to sweep"

        # A second run, in the same private TMPDIR: its configure-time sweep is the
        # only thing left that can act.
        nested.write("test_sample.py", "def test_noop():\n    pass\n")
        second = nested.run(env=env)

        assert wait_gone(pgid), (
            f"the next run's sweep did not reap the abandoned payload (pgid={pgid})\n"
            f"{second.output}"
        )
        incidents = [
            record
            for record in nested.ledger_records("incident")
            if record.get("detected_by") == "scratch_residue_sweep"
        ]
        assert incidents, (
            f"the sweep reaped silently -- no incident recorded\n{second.output}"
        )
        # The dead root's owner record still said `running`: the run never reached its own
        # teardown, so this is a KILL, not a leaking test, and the record
        # carries the origin the owner record captured.
        assert all(record.get("cause") == "killed" for record in incidents), incidents
        assert all(
            isinstance(record.get("origin"), dict)
            and record["origin"].get("worktree") == str(nested.root)
            for record in incidents
        ), incidents
        # Not silent: the sweep said what it did, on the run that did it.
        assert "reaped" in second.output and "cause=killed" in second.output, (
            second.output
        )
        # AND IT NAMES THE TEST. The payload was a RAW spawn
        # the supervisor never owned, so the only link is the violation record the audit
        # hook persisted in the dead run's ledger; the sweep joined the reaped
        # group's digest to it. Before Phase 2 this group carried no nodeid at
        # all and the refusal read `owners=unknown`.
        groups = [group for record in incidents for group in record["groups"]]
        assert groups, incidents
        if residue.has_argv_rung():
            assert all(
                group["attribution"] == temproot.ATTRIBUTED_UNMANAGED
                for group in groups
            ), groups
            assert any(
                group["nodeid"] == "test_sample.py::test_abandons_an_unowned_payload"
                and str(group.get("file", "")).endswith("test_sample.py")
                for group in groups
            ), groups
        else:
            # No argv rung (Darwin): the group's digest is over `sh`, the violation's over
            # the full argv, and a raw spawn's record can carry no pid. The record must
            # SAY it could not attribute, never guess a test.
            assert all(
                group["attribution"] == temproot.ATTRIBUTED_UNATTRIBUTABLE
                and group["nodeid"] is None
                and group.get("attribution_reason")
                for group in groups
            ), groups
        # The ledger the incident landed in is the dead run's own, which the sweep
        # read off the root's name, not off a shared worker basename.
        [abandoned_root] = abandoned
        assert all(
            record["run_id"] == f"residue-{abandoned_root.name}" for record in incidents
        ), incidents

        # Recorded AND acknowledged by the system with the reason, so a THIRD run -- in
        # the same checkout -- starts. Before 2026-10-08 it exited 4 and every other
        # checkout on the host did too.
        acks = {
            record.get("incident_id")
            for record in nested.ledger_records("incident_ack")
            if isinstance(record.get("actor"), dict)
            and record["actor"].get("system") == "fleet-testkit"
        }
        assert {record["incident_id"] for record in incidents} <= acks, (
            "a killed-class residue incident was left open for a human to clear"
        )
        third = nested.run(env=env)
        assert third.returncode == 0, (
            f"a killed run's reaped residue still blocked the next run\n{third.output}"
        )


class TestResidueSelection:
    def test_given_the_callers_own_group_when_scanning_then_it_is_never_selected(
        self, tmp_path, monkeypatch
    ):
        """The reaper must be unable to kill its caller.

        `pkill -f` against a pattern naming this scratch root killed the operator's
        own shell during the original cleanup, because the shell's command line
        contained the pattern. This scan is path-keyed and additionally excludes its
        own process group, so that outcome is unreachable rather than unlikely.
        """
        monkeypatch.chdir(tmp_path)
        found = residue.find(tmp_path)

        assert found != residue.UNSUPPORTED
        own_pgid = os.getpgid(0)
        assert all(entry.pgid != own_pgid for entry in found), (
            f"the scan selected its own process group {own_pgid}: {found}"
        )

    def test_given_a_deleted_cwd_when_scanning_then_the_process_is_still_matched(
        self, tmp_path
    ):
        """The measured survivor held a DELETED cwd for 40 hours. A scan that reads
        readlink output literally sees `".../dir (deleted)"`, which matches no root."""
        scratch = tmp_path / "scratch"
        victim_dir = scratch / "gone"
        victim_dir.mkdir(parents=True)
        proc = _sh_in(victim_dir)
        try:
            victim_dir.rmdir()
            found = residue.find(scratch)
            assert found != residue.UNSUPPORTED
            assert any(entry.pid == proc.pid for entry in found), (
                f"a survivor holding a deleted cwd was not matched: {found}"
            )
        finally:
            _reap_pid_group(proc.pid)

    def test_given_a_root_spelled_through_a_symlink_when_scanning_then_the_process_is_still_matched(
        self, tmp_path
    ):
        """The scanned root may be an UNRESOLVED spelling of where the process really is.

        Not hypothetical, and not only a macOS concern though macOS is where it bites:
        `tempfile.gettempdir()` answers `/var/folders/...` there while the kernel reports
        that same cwd as `/private/var/folders/...`, because `/var` is a symlink
        (measured). `temproot` builds the managed run-root family from `gettempdir()`, so
        a root-prefix test on the unresolved spelling alone matches NOTHING -- the guard
        would have stayed inert for a second, quieter reason after the backend was fixed,
        and no existing test covered it because pytest's `tmp_path` is already resolved.
        """
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real)
        proc = _sh_in(real)
        try:
            found = residue.find(link)

            assert found != residue.UNSUPPORTED
            assert any(entry.pid == proc.pid for entry in found), (
                "a process inside the root was missed because the root was named "
                f"through a symlink: {found}"
            )
        finally:
            _reap_pid_group(proc.pid)

    def test_given_a_process_outside_the_root_when_scanning_then_it_is_not_selected(
        self, tmp_path
    ):
        outside = tmp_path / "outside"
        outside.mkdir()
        root = tmp_path / "root"
        root.mkdir()
        proc = _sh_in(outside)
        try:
            found = residue.find(root)
            assert found != residue.UNSUPPORTED
            assert all(entry.pid != proc.pid for entry in found), (
                f"a process outside the root was selected: {found}"
            )
        finally:
            _reap_pid_group(proc.pid)


class TestTheProcfsBackendIsDrivableFromAnyHost:
    """The procfs rung, driven through `procfs_root=` on a host that does not take it.

    A second backend was added, and a Mac now resolves the Darwin one for every
    call that does not inject a root -- so without these, every Linux-only behaviour in
    this module became unobserved here, which is the "a Darwin-only arm is unobserved,
    not covered" trap G101 recorded, pointed the other way. Both assert something the
    libproc backend deliberately CANNOT do, so neither can pass by accidentally
    resolving the wrong backend.
    """

    def test_given_a_synthetic_procfs_with_a_deleted_cwd_then_the_suffix_is_stripped_and_the_process_matches(
        self, tmp_path
    ):
        """Linux readlink appends " (deleted)" and Darwin does not, so the stripping is
        live code on one backend and must not exist on the other.

        The suffix sits on the ROOT ITSELF, which is the only shape where stripping it
        changes the answer: a suffix on a deeper path still satisfies the
        `startswith(root + sep)` test, so a first version of this test passed with the
        stripping deleted and proved nothing. Verified to fail with it deleted.
        """
        root = tmp_path / "root"
        root.mkdir()
        proc = _sh_in(tmp_path)
        try:
            fake_proc = _plant_procfs(
                tmp_path / "proc", proc.pid, cwd=f"{root}{residue._DELETED_SUFFIX}"
            )

            found = residue.find(root, procfs_root=fake_proc)

            assert found != residue.UNSUPPORTED
            mine = [entry for entry in found if entry.pid == proc.pid]
            assert mine, f"the deleted-cwd process was not matched: {found}"
            assert mine[0].matched_on == "cwd"
        finally:
            _reap_pid_group(proc.pid)

    def test_given_a_synthetic_procfs_whose_cwd_is_outside_but_argv_is_inside_then_it_matches_on_argv(
        self, tmp_path
    ):
        """`matched_on == "argv"` is reachable ONLY on procfs. The Darwin backend has no
        argv source it is allowed to read, and reports an empty match set rather than
        claiming a signal it does not have -- so this also pins that the two backends are
        not quietly sharing one code path."""
        root = tmp_path / "root"
        root.mkdir()
        proc = _sh_in(tmp_path)
        try:
            fake_proc = _plant_procfs(
                tmp_path / "proc",
                proc.pid,
                cwd="/somewhere/else",
                argv=["/bin/sh", str(root / "payload.sh")],
            )

            found = residue.find(root, procfs_root=fake_proc)

            mine = [entry for entry in found if entry.pid == proc.pid]
            assert mine, f"an argv-only match was missed: {found}"
            assert mine[0].matched_on == "argv"
        finally:
            _reap_pid_group(proc.pid)

    def test_given_the_deadline_timers_argv_then_it_is_exempt_even_though_it_names_the_root(
        self, tmp_path
    ):
        """The timer's argv ALWAYS names a path inside the scratch root.

        It carries the caller's teardown command, and a teardown needs the pidfile it is
        meant to kill -- which lives in the run's own tree. So the argv rung selected the
        one process whose death makes the leak permanent, while the module documented it
        as exempt on the strength of its cwd being ``/``.

        Driven through the procfs seam rather than through a real ``detached.start`` on
        purpose, for the reason this whole class exists: the defect was invisible on
        Darwin, where there is no argv rung to defeat, so a Linux-only arm would leave the
        Macs unobserved rather than covered -- and "unobserved" is how it shipped.
        """
        root = tmp_path / "root"
        root.mkdir()
        timer_argv = [
            "/bin/sh",
            "-c",
            'sleep "$1"\nshift\nexec "$@"\n',
            residue.DEADLINE_ARGV0,
            "60",
            "/bin/sh",
            "-c",
            'kill -9 -"$(cat "$1")"\n',
            "teardown",
            str(root / "payload.pid"),
        ]
        proc = _sh_in(tmp_path)
        try:
            fake_proc = _plant_procfs(
                tmp_path / "proc", proc.pid, cwd="/", argv=timer_argv
            )

            found = residue.find(root, procfs_root=fake_proc)

            assert found != residue.UNSUPPORTED
            assert all(entry.pid != proc.pid for entry in found), (
                "the deadline timer was selected; reaping it would delete the only thing "
                f"left that will kill the payload it bounds: {found}"
            )
        finally:
            _reap_pid_group(proc.pid)

    def test_control_given_the_same_argv_without_the_marker_then_it_is_selected(
        self, tmp_path
    ):
        """The arm that makes the one above mean something.

        Byte-identical to the timer's argv except that the marker token is replaced, so if
        this is not selected then the exemption is not what did the work up there and
        BOTH tests would pass against a scan that had simply stopped matching argv at all.
        """
        root = tmp_path / "root"
        root.mkdir()
        not_a_timer = [
            "/bin/sh",
            "-c",
            'sleep "$1"\nshift\nexec "$@"\n',
            "some-other-program",
            "60",
            "/bin/sh",
            "-c",
            'kill -9 -"$(cat "$1")"\n',
            "teardown",
            str(root / "payload.pid"),
        ]
        proc = _sh_in(tmp_path)
        try:
            fake_proc = _plant_procfs(
                tmp_path / "proc", proc.pid, cwd="/", argv=not_a_timer
            )

            found = residue.find(root, procfs_root=fake_proc)

            mine = [entry for entry in found if entry.pid == proc.pid]
            assert mine, (
                "the control was not selected, so the exemption above is untested and "
                f"the argv rung may be inert: {found}"
            )
            assert mine[0].matched_on == "argv"
        finally:
            _reap_pid_group(proc.pid)


class TestReapEscalates:
    def test_given_a_sigterm_masking_group_when_reaped_then_it_is_sigkilled_and_confirmed_dead(
        self, tmp_path
    ):
        """SIGTERM was masked on the measured leak and its `killpg` still returned
        success, so escalation must not be conditional on the TERM appearing to work.

        The payload ANNOUNCES that its trap is installed and this test waits for that
        before reaping, because otherwise the test silently stops testing escalation.
        The procfs scan took long enough that the shell had always finished starting by
        the time the TERM arrived; the Darwin backend does the same scan in ~35ms
        (measured), which began winning the race and TERM-killing a shell whose trap was
        not yet in place. The assertion below then failed for a reason with nothing to do
        with the property it names, which is the shape of a test that passes by accident
        on one platform.
        """
        ready = tmp_path / "trap-installed"
        script = tmp_path / "masked.sh"
        script.write_text(f"trap '' TERM\n: > '{ready}'\nwhile :; do sleep 5; done\n")
        proc = _sh_in(tmp_path, ["/bin/sh", str(script)])
        assert _wait_for_file(ready), (
            "the payload never announced its TERM trap, so this test cannot "
            "distinguish escalation from an ordinary TERM kill"
        )
        found = residue.find(tmp_path)
        assert found != residue.UNSUPPORTED
        mine = [entry for entry in found if entry.pid == proc.pid]
        assert mine, "the masked payload was not detected"

        outcomes = residue.reap(mine)

        assert [outcome.signals for outcome in outcomes] == [["SIGTERM", "SIGKILL"]]
        assert all(outcome.died for outcome in outcomes), (
            "the reap reported the group as surviving. A SIGKILLed CHILD of this "
            "process is a zombie until it is waited, and a zombie answers "
            "killpg(pgid, 0) -- the death check must not read that as alive."
        )
        assert not residue._live_members(outcomes[0].pgid)

    def test_given_a_reaped_group_when_recorded_then_the_record_carries_a_digest_not_the_argv(
        self, tmp_path
    ):
        """This record reaches the durable ledger, and an argv can carry a secret."""
        proc = _sh_in(tmp_path)
        try:
            found = residue.find(tmp_path)
            mine = [entry for entry in found if entry.pid == proc.pid]
            assert mine
            record = residue.reap(mine)[0].as_record()
            assert "/bin/sh" not in repr(record)
            assert len(record["cmd_digest"]) == 16
        finally:
            _reap_pid_group(proc.pid)


class TestScratchRetentionIsBounded:
    def test_given_more_dead_roots_than_the_retention_limit_then_the_oldest_are_deleted(
        self, tmp_path, monkeypatch
    ):
        """Before this, retention was "delete on green, keep forever otherwise", and
        this repo's suite has known-red tests -- so nothing was ever deleted. 71
        roots, 38.5 GB, on a volume that had reached 95%."""
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        parent = tmp_path / settings.DEFAULT_MANAGED_FAMILY
        parent.mkdir()
        roots = []
        for index in range(5):
            root = parent / f"run-dead{index}"
            (root / "pytest").mkdir(parents=True)
            # No owner record at all reads as UNKNOWN and is left alone. A stale
            # BOOT token is the deterministic way to say DEAD: a fabricated pid is
            # not, because `os.kill(1, 0)` as a non-root user raises PermissionError
            # and resolves UNKNOWN.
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
                },
            )
            os.utime(root, (index, index))
            roots.append(root)
        own = parent / "run-own"
        own.mkdir()

        config = _retention_config(tmp_path, keep=2)
        temproot._sweep_abandoned_roots(config, own)

        surviving = sorted(path.name for path in parent.glob("run-dead*"))
        assert surviving == ["run-dead3", "run-dead4"], surviving

    def test_given_a_root_whose_payload_could_not_be_killed_then_the_tree_is_kept(
        self, tmp_path, monkeypatch
    ):
        """Deleting a root out from under a live survivor recreates the exact state
        that made the original leak undiagnosable, so the deletion is GATED on the
        reap rather than merely sequenced after it."""
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        parent = tmp_path / settings.DEFAULT_MANAGED_FAMILY
        root = parent / "run-stuck"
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
            },
        )
        own = parent / "run-own"
        own.mkdir()
        monkeypatch.setattr(
            temproot.residue,
            "find_and_reap",
            lambda _root: [
                residue.ReapOutcome(
                    pgid=999999,
                    pid=999999,
                    cmd_digest="0" * 16,
                    matched_on="cwd",
                    signals=["SIGTERM", "SIGKILL"],
                    died=False,
                )
            ],
        )

        temproot._sweep_abandoned_roots(_retention_config(tmp_path, keep=0), own)

        assert root.is_dir(), "a root with an unkillable survivor was deleted anyway"


def _plant_dead_root(parent: Path, name: str) -> Path:
    root = parent / name
    (root / "pytest" / "payload").mkdir(parents=True)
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
        },
    )
    return root


class TestASiblingSessionsDeadRootsAreSwept:
    """On a Linux workstation four dead ``finished_fail`` roots, one of 272,424 entries, sat
    in one session's ``TMPDIR`` family while a retention-0 run from another session's
    ``TMPDIR`` kept every one. The sweep looked only under its own ``TMPDIR``, so a family
    was swept only by runs started from that same session."""

    def _sessions(self, nested):
        base = nested.root.parent / "session-tmp"
        mine = base / "hh-session-mine"
        mine.mkdir(parents=True)
        other = base / "hh-session-other" / settings.DEFAULT_MANAGED_FAMILY
        other.mkdir(parents=True)
        env = nested.env(TMPDIR=str(mine), **{scratch.ENV_ROOT: str(mine)})
        return env, base, other

    def test_given_a_dead_root_in_a_sibling_session_family_when_a_run_starts_then_it_is_removed(
        self, nested
    ):
        env, base, other = self._sessions(nested)
        dead = _plant_dead_root(other, "run-deadsibling")
        bare = _plant_dead_root(base / settings.DEFAULT_MANAGED_FAMILY, "run-deadbare")
        unowned = other / "run-unowned"
        (unowned / "pytest").mkdir(parents=True)
        nested.ini(
            testkit_scratch_retention_runs="0",
            testkit_scratch_session_prefixes="hh-session-",
        )
        nested.write("test_sample.py", "def test_noop():\n    pass\n")

        result = nested.run(env=env)

        assert result.returncode == 0, result.output
        assert not dead.exists(), "a sibling session's dead root survived the sweep"
        assert not bare.exists(), "the bare temp-dir family's dead root survived"
        assert unowned.is_dir(), "a root with no owner record was judged and deleted"

    def test_negative_control_given_no_session_prefix_then_a_sibling_family_is_left_alone(
        self, nested
    ):
        env, _base, other = self._sessions(nested)
        dead = _plant_dead_root(other, "run-deadsibling")
        nested.ini(testkit_scratch_retention_runs="0")
        nested.write("test_sample.py", "def test_noop():\n    pass\n")

        result = nested.run(env=env)

        assert result.returncode == 0, result.output
        assert dead.is_dir(), "a family outside the configured prefixes was swept"


class TestOneEscalationIsOneIncident:
    """Sessions starting together each swept the same dead root and each wrote
    an incident -- measured as two ``killed`` records 10 ms apart for one pgid, one with
    ``signals=["SIGTERM"]`` and one with ``signals=[]``. The second sweeper here starts
    while the first is mid-reap, which is the measured interleaving made deterministic."""

    def test_given_two_sweepers_on_one_dead_root_when_they_overlap_then_one_incident_is_written(
        self, tmp_path, monkeypatch
    ):
        from fleet_testkit import ledger

        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(tmp_path / "state"))
        parent = tmp_path / settings.DEFAULT_MANAGED_FAMILY
        root = parent / "run-dead"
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
            },
        )
        first_own, second_own = parent / "run-own-a", parent / "run-own-b"
        first_own.mkdir()
        second_own.mkdir()
        reaps: list[list[str]] = []

        def find_and_reap(_root):
            signals = ["SIGTERM"] if not reaps else []
            reaps.append(signals)
            if len(reaps) == 1:
                temproot._sweep_abandoned_roots(
                    _retention_config(tmp_path, keep=5), second_own
                )
            return [
                residue.ReapOutcome(
                    pgid=4242,
                    pid=4242,
                    cmd_digest="0" * 16,
                    matched_on="cwd",
                    signals=signals,
                    died=True,
                )
            ]

        monkeypatch.setattr(temproot.residue, "find_and_reap", find_and_reap)

        temproot._sweep_abandoned_roots(_retention_config(tmp_path, keep=5), first_own)

        incidents = [
            record
            for path in sorted(ledger.ledger_dir().glob("*.jsonl"))
            for record in ledger.read_file(path)[0]
            if record.get("kind") == "incident"
        ]
        assert len(incidents) == 1, incidents
        assert reaps == [["SIGTERM"]], reaps

    def test_given_a_dead_root_another_sweeper_holds_when_swept_then_it_is_left_to_the_holder(
        self, tmp_path, monkeypatch
    ):
        """The skip must not delete either: the holder decides the tree once its reap is
        known, and a skipped root is swept again by the next run."""
        from fleet_testkit import ledger

        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(tmp_path / "state"))
        parent = tmp_path / settings.DEFAULT_MANAGED_FAMILY
        root = parent / "run-held"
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
            },
        )
        own = parent / "run-own"
        own.mkdir()
        calls: list[Path] = []
        monkeypatch.setattr(
            temproot.residue, "find_and_reap", lambda r: calls.append(r) or []
        )
        fd = os.open(root / "owner.json", os.O_RDONLY)
        try:
            assert ledger.try_lock_exclusive(fd)
            temproot._sweep_abandoned_roots(_retention_config(tmp_path, keep=0), own)
            assert calls == [] and root.is_dir(), calls
        finally:
            os.close(fd)

        temproot._sweep_abandoned_roots(_retention_config(tmp_path, keep=0), own)
        assert calls == [root] and not root.exists(), calls


# ------------------------------------------------------------------------ helpers


def _sh_in(directory: Path, argv: list[str] | None = None):
    """A SIGTERM-masking shell in its own session, rooted in ``directory``.

    An UNOWNED payload is the subject under test. Routing it through the managed spawn
    API would register it with the supervisor, which is the one condition under which
    this guard is not the layer that has to catch it. Every caller reaps by process
    GROUP in a ``finally``, and the session-finish scan is the backstop if one does not.
    """
    import subprocess

    return subprocess.Popen(  # fleet-testkit: allow -- unowned by design, see above
        argv or ["/bin/sh", "-c", "trap '' TERM; while :; do sleep 5; done"],
        cwd=str(directory),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _plant_procfs(
    at: Path, pid: int, *, cwd: str, argv: list[str] | None = None
) -> Path:
    """A synthetic procfs holding one entry for a REAL, live ``pid``.

    The pid has to be real and live: `find` resolves its process group with
    `os.getpgid` and its start token through the capability ladder, neither of which the
    seam covers. Only the two files the procfs backend reads for MATCHING are synthetic,
    which is the narrowest possible fake -- and `cwd` is a dangling symlink because the
    backend uses `readlink`, so a regular file would not exercise the same call.
    """
    entry = at / str(pid)
    entry.mkdir(parents=True)
    os.symlink(cwd, entry / "cwd")
    (entry / "cmdline").write_bytes(
        b"".join(part.encode() + b"\0" for part in (argv or ["/bin/sh"]))
    )
    return at


def _wait_for_file(path: Path, timeout: float = 10.0) -> bool:
    """Whether ``path`` appears within ``timeout``. A handshake, not a sleep.

    A fixed sleep would be either flaky or slow depending on the host; this is neither,
    and it fails the test loudly rather than proceeding against a payload that is not
    yet in the state the test needs.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.02)
    return False


def _reap_pid_group(pid: int) -> None:
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass


class TestScannedRootLadder:
    """Each rung of `_scanned_root` was needed by a leak the others could not see."""

    def test_given_a_managed_wrapper_then_it_is_the_scanned_root(self, tmp_path):
        config = _LadderConfig(wrapper=tmp_path / "wrapper")

        assert temproot._scanned_root(config) == tmp_path / "wrapper"

    def test_given_an_explicit_basetemp_and_no_wrapper_then_the_basetemp_is_scanned(
        self, tmp_path
    ):
        config = _LadderConfig(basetemp=tmp_path / "requested")

        assert temproot._scanned_root(config) == tmp_path / "requested"

    def test_given_neither_then_pytests_own_default_basetemp_is_scanned(self, tmp_path):
        """A supervisor shell sat in `/tmp/pytest-of-ubuntu/...` for 1 day
        23 hours. That is pytest's default family, so rungs 1 and 2 cannot see it."""
        default = tmp_path / "pytest-of-someone" / "pytest-6"

        config = _LadderConfig(factory_basetemp=default)

        assert temproot._scanned_root(config) == default

    def test_given_a_factory_that_raises_then_the_ladder_yields_nothing_rather_than_failing(
        self,
    ):
        config = _LadderConfig(factory_raises=True)

        assert temproot._scanned_root(config) is None


class _LadderConfig:
    def __init__(
        self,
        wrapper: Path | None = None,
        basetemp: Path | None = None,
        factory_basetemp: Path | None = None,
        factory_raises: bool = False,
    ) -> None:
        if wrapper is not None:
            setattr(self, temproot._WRAPPER_ATTR, wrapper)
        self.option = _Option(basetemp)
        if factory_basetemp is not None or factory_raises:
            self._tmp_path_factory = _Factory(factory_basetemp, factory_raises)


class _Option:
    def __init__(self, basetemp: Path | None) -> None:
        self.basetemp = basetemp


class _Factory:
    def __init__(self, basetemp: Path | None, raises: bool) -> None:
        self._basetemp = basetemp
        self._raises = raises

    def getbasetemp(self) -> Path:
        if self._raises:
            raise RuntimeError("no temp path factory state")
        assert self._basetemp is not None
        return self._basetemp


class _RetentionConfig:
    def __init__(self, rootpath: Path, keep: int) -> None:
        self.rootpath = rootpath
        self._keep = keep

    def getini(self, name: str):
        if name == temproot._SESSION_PREFIXES_INI:
            return []
        assert name == temproot._RETENTION_INI
        return str(self._keep)


def _retention_config(rootpath: Path, keep: int):
    return _RetentionConfig(rootpath, keep)


@pytest.mark.skipif(sys.platform != "darwin", reason="the libproc backend is Darwin's")
def test_given_a_set_dyld_fallback_path_when_the_darwin_table_is_probed_then_libproc_is_still_read(
    tmp_path, monkeypatch
):
    # The pre-push gate exports DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib, which empties
    # ctypes.util.find_library("c") and with it every leak scan the gate ran.
    monkeypatch.setenv("DYLD_FALLBACK_LIBRARY_PATH", str(tmp_path))

    assert residue.supported(), residue.unsupported_reason()
