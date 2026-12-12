"""Regression coverage for the shared owner-record pytest plugin."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from fleet_testkit import identity, settings, temproot, worktree_registrations

# The reader is a standalone script that cannot import this package, so it carries its
# own literal 2 (G91). Naming the value here at least keeps this file's assertions from
# disagreeing with each other.
OWNER_SCHEMA = 2


def _config(root: Path, *, basetemp: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        rootpath=root,
        option=SimpleNamespace(basetemp=basetemp),
    )


class TestInitialBasetempClear:
    def test_pytest_child_starts_absent_and_owner_survives_child_cleanup(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        config = _config(tmp_path / "repo")
        config.rootpath.mkdir()
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

        temproot.pytest_configure(config)

        basetemp = temproot.managed_basetemp(config)
        assert basetemp is not None and not basetemp.exists()
        owner = basetemp.parent / "owner.json"
        assert json.loads(owner.read_text(encoding="utf-8"))["state"] == "running"
        basetemp.mkdir()
        basetemp.rmdir()
        assert owner.exists(), "pytest may clear its child, never the wrapper record"

    def test_explicit_basetemp_does_not_allocate_an_owner_record(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        config = _config(tmp_path / "repo", basetemp=tmp_path / "requested")
        config.rootpath.mkdir()
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

        temproot.pytest_configure(config)

        assert config.option.basetemp == tmp_path / "requested"
        assert not (tmp_path / settings.DEFAULT_MANAGED_FAMILY).exists()

    def test_xdist_worker_does_not_allocate_a_second_wrapper(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        config = _config(tmp_path / "repo")
        config.rootpath.mkdir()
        config.workerinput = {}
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

        temproot.pytest_configure(config)

        assert config.option.basetemp is None
        assert not (tmp_path / settings.DEFAULT_MANAGED_FAMILY).exists()


class TestAtomicWrapperPublication:
    def test_only_complete_wrapper_is_visible_after_publication(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        config = _config(tmp_path / "repo")
        config.rootpath.mkdir()
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

        wrapper, child = temproot._publish_wrapper(config)

        assert child == wrapper / "pytest"
        assert not child.exists()
        assert not list(wrapper.parent.glob(".run-*.staging"))
        record = json.loads((wrapper / "owner.json").read_text(encoding="utf-8"))
        assert set(record) == {
            "schema",
            "host",
            "pid",
            "start_token",
            "boot_token",
            "pid_ns",
            "created_at",
            "repo",
            "state",
            # who this run is, for the sweep to copy onto an incident after
            # the run is dead. `repo` here is a bare directory, so git answers nothing and
            # the branch is None; the worktree path is what the scope rule matches on.
            "origin",
        }
        assert record["schema"] == OWNER_SCHEMA and record["state"] == "running"
        assert record["origin"]["worktree"] == str(config.rootpath)
        assert record["origin"]["branch"] is None


class TestSessionfinishOrdering:
    def test_later_failure_marks_wrapper_failed_instead_of_removing_it(
        self, tmp_path: Path
    ) -> None:
        wrapper = tmp_path / "run"
        wrapper.mkdir()
        temproot._write_owner(wrapper / "owner.json", temproot._owner_record("repo"))
        config = SimpleNamespace()
        setattr(config, temproot._WRAPPER_ATTR, wrapper)
        session = SimpleNamespace(config=config, exitstatus=0)

        hook = temproot.pytest_sessionfinish(session, 0)
        next(hook)
        session.exitstatus = 1  # A sibling sessionfinish hook made the final call.
        try:
            next(hook)
        except StopIteration:
            pass

        assert (
            json.loads((wrapper / "owner.json").read_text())["state"] == "finished_fail"
        )

    def test_success_removes_the_wrapper(self, tmp_path: Path) -> None:
        wrapper = tmp_path / "run"
        wrapper.mkdir()
        temproot._write_owner(wrapper / "owner.json", temproot._owner_record("repo"))
        config = SimpleNamespace()
        setattr(config, temproot._WRAPPER_ATTR, wrapper)
        session = SimpleNamespace(config=config, exitstatus=0)

        hook = temproot.pytest_sessionfinish(session, 0)
        next(hook)
        try:
            next(hook)
        except StopIteration:
            pass

        assert not wrapper.exists()


class TestOwnerRecordIdentity:
    def test_a_real_record_on_this_host_carries_a_usable_process_reference(
        self,
    ) -> None:
        """G91: the point of schema 2 is that this passes on macOS as well as Linux.

        Schema 1 asserted only the degraded shape, so the record coming out all-None on
        every non-Linux host satisfied the suite exactly as well as a working one did.
        """
        record = temproot._owner_record("repo")

        assert record["pid"] == os.getpid()
        assert isinstance(record["start_token"], str) and record["start_token"]
        assert isinstance(record["boot_token"], str) and record["boot_token"]

    def test_record_without_a_start_token_withholds_the_pid_too(
        self, monkeypatch
    ) -> None:
        """Half a process reference is worse than none: a bare pid is forgeable."""
        monkeypatch.setattr(temproot.identity, "start_token", lambda _pid: None)

        record = temproot._owner_record("repo")

        assert record["pid"] is None
        assert record["start_token"] is None
        # Still a string, so a reader never has to tell two sentinels apart.
        assert isinstance(record["boot_token"], str) and record["boot_token"]


#: Above every platform's pid ceiling (Linux caps pid_max at 2**22), so ``kill(pid, 0)``
#: answers "no such process" without any process having to be started and reaped.
_NO_SUCH_PID = 2**30


def _dead_pid() -> int:
    return _NO_SUCH_PID


class TestAPidIsOnlyEvidenceInsideItsOwnNamespace:
    """A pid read from another pid namespace says nothing about the recorder.

    A sweeper whose pid namespace differs from the writer's looks the recorded pid up in
    the wrong process table: absent there reads as DEAD, and a different process there
    reads as a recycled pid, also DEAD. Either way a live run's root was deleted.
    """

    def test_given_a_dead_pid_recorded_in_this_namespace_then_it_reads_dead(
        self,
    ) -> None:
        record = temproot._owner_record("repo")
        record["pid"] = _dead_pid()

        assert worktree_registrations.record_liveness(record) is identity.Liveness.DEAD

    def test_given_a_pid_recorded_in_another_namespace_then_it_reads_unknown(
        self,
    ) -> None:
        record = temproot._owner_record("repo")
        record["pid"] = _dead_pid()
        record["pid_ns"] = "pid:[1]"

        assert (
            worktree_registrations.record_liveness(record) is identity.Liveness.UNKNOWN
        )

    def test_given_a_record_that_names_no_namespace_then_it_reads_unknown(
        self,
    ) -> None:
        record = temproot._owner_record("repo")
        record["pid"] = _dead_pid()
        del record["pid_ns"]

        assert (
            worktree_registrations.record_liveness(record) is identity.Liveness.UNKNOWN
        )

    def test_given_both_sides_could_not_read_their_namespace_then_it_reads_unknown(
        self, monkeypatch
    ) -> None:
        """Two unreadable namespaces are not evidence of one shared process table."""
        monkeypatch.setattr(identity, "pid_namespace", lambda **_: "unknown")
        record = temproot._owner_record("repo")
        record["pid"] = _dead_pid()
        assert record["pid_ns"] == "unknown"

        assert (
            worktree_registrations.record_liveness(record) is identity.Liveness.UNKNOWN
        )

    def test_given_a_kernel_without_pid_namespaces_then_a_dead_pid_still_reads_dead(
        self, monkeypatch
    ) -> None:
        """macOS: one process table is the only one, so the pid is still evidence there."""
        monkeypatch.setattr(
            identity, "pid_namespace", lambda **_: identity.NO_PID_NAMESPACES
        )
        record = temproot._owner_record("repo")
        record["pid"] = _dead_pid()

        assert record["pid_ns"] == identity.NO_PID_NAMESPACES
        assert worktree_registrations.record_liveness(record) is identity.Liveness.DEAD

    def test_given_linux_with_the_namespace_link_hidden_then_it_answers_unknown(
        self, tmp_path: Path
    ) -> None:
        assert identity.pid_namespace(procfs_root=tmp_path, platform="linux") == (
            "unknown"
        )
        assert (
            identity.pid_namespace(procfs_root=tmp_path, platform="darwin")
            == identity.NO_PID_NAMESPACES
        )
