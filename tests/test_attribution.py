"""Attributing a reaped residue group to a test, and naming the ledger it lands in.

The sweep that reaps a dead run's residue has only the run root in hand, so
the owner record carries the supervisor's run id, the group's command digest is joined to
that ledger's ``spawn`` and ``violation`` records, and the residue ledger is named per
run and worker rather than per directory basename.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fleet_testkit import ledger, residue, temproot

DIGEST_MANAGED = ledger.cmd_digest(["bash", "-c", "managed"])
DIGEST_RAW = ledger.cmd_digest(["/bin/sh", "payload.sh"])
DIGEST_STRANGER = ledger.cmd_digest(["sleep", "5"])


def _group(digest: str) -> dict:
    return residue.ReapOutcome(
        pgid=4242, pid=4242, cmd_digest=digest, matched_on="cwd", died=True
    ).as_record()


def _owner_with_ledger(run_id: str | None) -> dict:
    record = temproot._owner_record("repo")
    if run_id is not None:
        record["ledger_run_id"] = run_id
    return record


def _run_root(parent: Path, token: str) -> Path:
    root = parent / f"run-{token}"
    root.mkdir(parents=True)
    temproot._write_owner(root / temproot._OWNER_NAME, temproot._owner_record("repo"))
    return root


class TestDigestJoin:
    """A group's digest joins to the owning run's own spawn records."""

    def test_given_a_matching_spawn_record_then_the_group_carries_that_nodeid(self):
        ledger.Ledger("run-x").append(
            "spawn", cmd_digest=DIGEST_MANAGED, nodeid="tests/test_a.py::test_one"
        )

        [group] = temproot._attribute_groups(
            [_group(DIGEST_MANAGED)], _owner_with_ledger("run-x")
        )

        assert group["nodeid"] == "tests/test_a.py::test_one"
        assert group["attribution"] == temproot.ATTRIBUTED_MANAGED

    def test_given_no_matching_record_then_nodeid_is_null_and_attribution_unmanaged(
        self,
    ):
        ledger.Ledger("run-x").append(
            "spawn", cmd_digest=DIGEST_MANAGED, nodeid="tests/test_a.py::test_one"
        )

        [group] = temproot._attribute_groups(
            [_group(DIGEST_STRANGER)], _owner_with_ledger("run-x")
        )

        assert group["nodeid"] is None
        assert group["attribution"] == temproot.ATTRIBUTED_UNMANAGED

    def test_given_a_matching_violation_then_the_group_names_file_line_and_nodeid(
        self,
    ):
        """record is what makes an UNMANAGED spawn attributable at all."""
        ledger.Ledger("run-x").append(
            "violation",
            event="subprocess.Popen",
            file="/repo/tests/test_b.py",
            line=17,
            nodeid="tests/test_b.py::test_raw",
            cmd_digest=DIGEST_RAW,
        )

        [group] = temproot._attribute_groups(
            [_group(DIGEST_RAW)], _owner_with_ledger("run-x")
        )

        assert group["attribution"] == temproot.ATTRIBUTED_UNMANAGED
        assert group["nodeid"] == "tests/test_b.py::test_raw"
        assert (group["file"], group["line"]) == ("/repo/tests/test_b.py", 17)

    def test_given_a_spawn_and_a_violation_for_one_digest_then_the_spawn_wins(self):
        ledger.Ledger("run-x").append(
            "violation",
            file="/repo/t.py",
            line=1,
            nodeid="t.py::raw",
            cmd_digest=DIGEST_RAW,
        )
        ledger.Ledger("run-x").append(
            "spawn", cmd_digest=DIGEST_RAW, nodeid="t.py::managed"
        )

        [group] = temproot._attribute_groups(
            [_group(DIGEST_RAW)], _owner_with_ledger("run-x")
        )

        assert group["attribution"] == temproot.ATTRIBUTED_MANAGED
        assert group["nodeid"] == "t.py::managed"

    def test_given_an_owner_naming_no_ledger_then_attribution_is_unknown_not_unmanaged(
        self,
    ):
        """No ledger means no search happened; `unmanaged` would assert one did."""
        [group] = temproot._attribute_groups(
            [_group(DIGEST_RAW)], _owner_with_ledger(None)
        )

        assert group["nodeid"] is None
        assert group["attribution"] == temproot.ATTRIBUTED_UNKNOWN

    def test_given_no_owner_at_all_then_attribution_is_unknown(self):
        [group] = temproot._attribute_groups([_group(DIGEST_RAW)], None)

        assert group["attribution"] == temproot.ATTRIBUTED_UNKNOWN

    def test_the_join_never_drops_a_field_the_reaper_recorded(self):
        [group] = temproot._attribute_groups([_group(DIGEST_RAW)], None)

        for key in ("pgid", "pid", "cmd_digest", "matched_on", "signals", "died"):
            assert key in group, key


def _comm_group(*, pid: int = 4242, start_token: str | None = "tok-1") -> dict:
    """A group as a backend with no argv rung records it: digest over ``p_comm``."""
    return residue.ReapOutcome(
        pgid=pid,
        pid=pid,
        cmd_digest=ledger.cmd_digest(["sh"]),
        matched_on="cwd",
        died=True,
        start_token=start_token,
        cmd_digest_of=residue.DIGEST_OF_COMM,
    ).as_record()


class TestABasenameDigestNeverJoins:
    """A ``comm`` digest is not comparable with the ledger's argv digests."""

    def test_given_a_record_whose_argv_digest_equals_the_basename_digest_then_the_group_is_unattributable(
        self,
    ):
        # The one way a basename digest can ever equal a recorded one: a spawn whose argv
        # was the single token `sh`. Joining it would name that test for any `sh` at all.
        ledger.Ledger("run-x").append(
            "violation",
            file="/repo/t.py",
            line=3,
            nodeid="t.py::spawned_bare_sh",
            cmd_digest=ledger.cmd_digest(["sh"]),
        )

        [group] = temproot._attribute_groups(
            [_comm_group()], _owner_with_ledger("run-x")
        )

        assert group["nodeid"] is None
        assert group["attribution"] == temproot.ATTRIBUTED_UNATTRIBUTABLE
        assert "no argv" in group["attribution_reason"]

    def test_given_a_spawn_record_with_the_groups_pid_and_start_token_then_it_joins_on_identity(
        self,
    ):
        ledger.Ledger("run-x").append(
            "spawn",
            pid=4242,
            start_token="tok-1",
            cmd_digest=DIGEST_MANAGED,
            nodeid="tests/test_a.py::spawned_it",
        )

        [group] = temproot._attribute_groups(
            [_comm_group()], _owner_with_ledger("run-x")
        )

        assert group["nodeid"] == "tests/test_a.py::spawned_it"
        assert group["attribution"] == temproot.ATTRIBUTED_MANAGED

    def test_given_a_spawn_record_for_a_recycled_pid_then_the_identity_join_refuses(
        self,
    ):
        ledger.Ledger("run-x").append(
            "spawn",
            pid=4242,
            start_token="tok-earlier-process",
            cmd_digest=DIGEST_MANAGED,
            nodeid="tests/test_a.py::spawned_it",
        )

        [group] = temproot._attribute_groups(
            [_comm_group()], _owner_with_ledger("run-x")
        )

        assert group["nodeid"] is None
        assert group["attribution"] == temproot.ATTRIBUTED_UNATTRIBUTABLE


class TestTheOwnerRecordCarriesTheJoinKey:
    def test_given_a_published_wrapper_when_the_run_id_is_recorded_then_the_owner_names_it(
        self, tmp_path: Path
    ):
        wrapper = _run_root(tmp_path, "abc")
        config = SimpleNamespace()
        setattr(config, temproot._WRAPPER_ATTR, wrapper)

        temproot.record_ledger_run(config, "supervisor-run-1")

        record = json.loads((wrapper / temproot._OWNER_NAME).read_text())
        assert record["ledger_run_id"] == "supervisor-run-1"
        # Everything the publish-time record said is still there: this is an addition,
        # never a rewrite, so every collector keyed on the schema-2 fields still works.
        assert record["schema"] == 2 and record["state"] == "running"

    def test_given_a_recorded_start_token_when_a_fresh_identity_differs_then_the_recorded_one_stands(
        self, tmp_path: Path
    ):
        """Completion fills a WITHHELD identity only; a recorded one is the proof, never redone."""
        wrapper = _run_root(tmp_path, "abc")
        before = json.loads((wrapper / temproot._OWNER_NAME).read_text())
        assert before["start_token"] is not None
        config = SimpleNamespace()
        setattr(config, temproot._WRAPPER_ATTR, wrapper)

        temproot.record_ledger_run(
            config,
            "supervisor-run-1",
            dict(before, start_token="a-different-start"),
        )

        record = json.loads((wrapper / temproot._OWNER_NAME).read_text())
        assert record["start_token"] == before["start_token"]
        assert record["pid"] == before["pid"]

    def test_given_no_wrapper_then_recording_is_a_no_op(self):
        temproot.record_ledger_run(SimpleNamespace(), "supervisor-run-1")

    def test_given_a_sweep_of_a_root_whose_owner_names_a_ledger_then_the_incident_is_attributed(
        self, tmp_path: Path
    ):
        """End to end at the unit level: owner -> ledger -> group, through the writer."""
        root = _run_root(tmp_path, "dead")
        config = SimpleNamespace()
        setattr(config, temproot._WRAPPER_ATTR, root)
        temproot.record_ledger_run(config, "dead-run")
        ledger.Ledger("dead-run").append(
            "spawn", cmd_digest=DIGEST_MANAGED, nodeid="tests/test_a.py::leaks"
        )
        owner = json.loads((root / temproot._OWNER_NAME).read_text())

        temproot._record_residue_incident(
            root,
            [residue.ReapOutcome(1, 1, DIGEST_MANAGED, "cwd", ["SIGTERM"], True)],
            cause="leak",
            origin=None,
            owner=owner,
        )

        [incident] = [
            record
            for record in ledger.Ledger("residue-run-dead").read()[0]
            if record["kind"] == "incident"
        ]
        assert incident["groups"][0]["nodeid"] == "tests/test_a.py::leaks"
        assert ledger.incident_owners(incident) == ["tests/test_a.py::leaks"]


class TestLedgerNaming:
    """One residue ledger per run (and worker), never per basename."""

    def test_given_two_runs_each_with_a_popen_gw5_root_then_two_ledgers_are_written(
        self, tmp_path: Path
    ):
        roots = []
        for token in ("one", "two"):
            run_root = _run_root(tmp_path, token)
            worker_root = run_root / "pytest" / "popen-gw5"
            worker_root.mkdir(parents=True)
            roots.append(worker_root)

        for worker_root in roots:
            temproot._record_residue_incident(
                worker_root,
                [residue.ReapOutcome(1, 1, DIGEST_RAW, "cwd", [], True)],
                cause="leak",
                origin=None,
                owner=None,
                worker_id="gw5",
            )

        names = sorted(path.name for path in ledger.ledger_dir().glob("residue-*"))
        assert names == ["residue-run-one-gw5.jsonl", "residue-run-two-gw5.jsonl"], (
            names
        )
        # And the basename the old scheme would have shared is written nowhere.
        assert not (ledger.ledger_dir() / "residue-popen-gw5.jsonl").exists()

    def test_the_sweep_name_for_a_run_root_is_unchanged(self, tmp_path: Path):
        """The controller's own root was already per-run; parity with Phase 1 records."""
        root = _run_root(tmp_path, "abc")

        assert temproot._residue_ledger_id(root) == "residue-run-abc"

    def test_a_worker_root_under_a_run_root_names_the_run_then_the_worker(
        self, tmp_path: Path
    ):
        root = _run_root(tmp_path, "abc") / "pytest" / "popen-gw3"
        root.mkdir(parents=True)

        assert temproot._residue_ledger_id(root, "gw3") == "residue-run-abc-gw3"

    def test_a_root_with_no_owning_run_falls_back_to_its_own_name(self, tmp_path: Path):
        root = tmp_path / "pytest-of-user" / "pytest-6" / "popen-gw1"
        root.mkdir(parents=True)

        assert temproot._residue_ledger_id(root, "gw1") == "residue-popen-gw1-gw1"

    def test_owner_lookup_stops_at_the_search_depth(self, tmp_path: Path):
        run_root = _run_root(tmp_path, "abc")
        deep = run_root / "a" / "b" / "c" / "d"
        deep.mkdir(parents=True)

        assert temproot._owner_for(run_root / "a" / "b") is not None
        assert temproot._owner_for(deep) is None


def _sweep_live_survivor(tmp_path, monkeypatch):
    """A real live payload under a planted dead owner, confined to this test's roots."""
    import sys

    from fleet_testkit import spawn

    root = _run_root(tmp_path, "spawn-log-dead")
    own = _run_root(tmp_path, "own")
    owner = temproot._owner_record("repo")
    owner.update(
        boot_token="a-previous-boot",
        state="finished",
        ledger_run_id="dead-spawn-log-run",
    )
    temproot._write_owner(root / temproot._OWNER_NAME, owner)
    monkeypatch.setattr(temproot, "_sweepable_parents", lambda family: [tmp_path])
    handle = spawn.popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], cwd=root
    )
    return root, own, handle


def test_residue_ledger_starts_with_the_scanned_root(tmp_path, monkeypatch):
    root, own, handle = _sweep_live_survivor(tmp_path, monkeypatch)
    config = SimpleNamespace(rootpath=tmp_path, getini=lambda _name: 3)
    try:
        assert handle.poll() is None
        temproot._sweep_abandoned_roots(config, own)
        records, errors = ledger.Ledger("residue-run-spawn-log-dead").read()
        assert not errors
        assert records[0]["kind"] == "run_root"
        assert records[0]["path"] == str(root.resolve())
        [incident] = [row for row in records if row["kind"] == "incident"]
        assert incident["groups"][0]["pid"] == handle.pid
        assert incident["groups"][0]["died"] is True
    finally:
        handle.reap()


class TestSweepThroughSpawnLogs:
    def test_identity_join_reads_the_spawn_log(self, tmp_path, monkeypatch):
        root, own, handle = _sweep_live_survivor(tmp_path, monkeypatch)
        book = ledger.Ledger("dead-spawn-log-run")
        # A deliberately different digest makes the identity join the only possible hit.
        book.directory.mkdir(parents=True, exist_ok=True)
        book.path.with_suffix(".spawns.ndjson").write_text(
            json.dumps(
                {
                    "kind": "spawn",
                    "pid": handle.pid,
                    "start_token": handle.start_token,
                    "cmd_digest": DIGEST_STRANGER,
                    "nodeid": "tests/test_dead.py::identity",
                }
            )
            + "\n"
        )
        try:
            temproot._sweep_abandoned_roots(
                SimpleNamespace(rootpath=tmp_path, getini=lambda _name: 3), own
            )
            [incident] = [
                row
                for row in ledger.Ledger("residue-run-spawn-log-dead").read()[0]
                if row["kind"] == "incident"
            ]
            [group] = incident["groups"]
            assert group["pid"] == handle.pid
            assert group["nodeid"] == "tests/test_dead.py::identity"
            assert group["attribution"] == temproot.ATTRIBUTED_MANAGED
        finally:
            handle.reap()

    @pytest.mark.skipif(
        not residue.has_argv_rung(),
        reason="this host's process table offers no argv, so a reaped group's digest is "
        "over its exec basename and never joins an argv digest",
    )
    def test_digest_join_reads_the_spawn_log(self, tmp_path, monkeypatch):
        root, own, handle = _sweep_live_survivor(tmp_path, monkeypatch)
        book = ledger.Ledger("dead-spawn-log-run")
        book.directory.mkdir(parents=True, exist_ok=True)
        # No process identity in this row: only the argv digest can name the test.
        book.path.with_suffix(".spawns.ndjson").write_text(
            json.dumps(
                {
                    "kind": "spawn",
                    "cmd_digest": ledger.cmd_digest(handle.args),
                    "nodeid": "tests/test_dead.py::digest",
                }
            )
            + "\n"
        )
        try:
            temproot._sweep_abandoned_roots(
                SimpleNamespace(rootpath=tmp_path, getini=lambda _name: 3), own
            )
            [incident] = [
                row
                for row in ledger.Ledger("residue-run-spawn-log-dead").read()[0]
                if row["kind"] == "incident"
            ]
            [group] = incident["groups"]
            if residue.has_argv_rung():
                assert group["cmd_digest_of"] == residue.DIGEST_OF_ARGV
                assert group["nodeid"] == "tests/test_dead.py::digest"
                assert group["attribution"] == temproot.ATTRIBUTED_MANAGED
            else:
                assert group["cmd_digest_of"] == residue.DIGEST_OF_COMM
                assert group["nodeid"] is None
                assert group["attribution"] == temproot.ATTRIBUTED_UNATTRIBUTABLE
        finally:
            handle.reap()

    def test_compacted_log_is_unknown_at_the_real_sweep(self, tmp_path, monkeypatch):
        root, own, handle = _sweep_live_survivor(tmp_path, monkeypatch)
        ledger.Ledger("dead-spawn-log-run").append("run_close", spawns=1)
        try:
            temproot._sweep_abandoned_roots(
                SimpleNamespace(rootpath=tmp_path, getini=lambda _name: 3), own
            )
            [incident] = [
                row
                for row in ledger.Ledger("residue-run-spawn-log-dead").read()[0]
                if row["kind"] == "incident"
            ]
            [group] = incident["groups"]
            assert group["pid"] == handle.pid
            assert group["nodeid"] is None
            assert group["attribution"] == temproot.ATTRIBUTED_UNKNOWN
            assert group["attribution_reason"] == "spawn log compacted"
        finally:
            handle.reap()


@pytest.mark.parametrize(
    "run_id,spawns,kept,full,reason",
    [
        ("compacted", 1, False, False, "spawn log compacted"),
        ("filtered", 1, True, False, "spawn log filtered"),
        ("empty", 0, False, False, None),
        ("legacy", None, False, False, None),
        ("full", 1, False, True, None),
        ("both", 1, True, True, None),
    ],
)
def test_missing_spawn_logs_distinguish_filtered_compacted_and_zero_spawns(
    run_id, spawns, kept, full, reason
):
    """Neither a violation hit nor a zero count becomes unknown after the split."""
    book = ledger.Ledger(run_id)
    book.append("run_close", spawns=spawns)
    book.append(
        "violation", cmd_digest=DIGEST_RAW, nodeid="test_raw", file="raw.py", line=9
    )
    if kept:
        (book.directory / f"{run_id}.spawns.kept.ndjson").write_text("")
    if full:
        book.path.with_suffix(".spawns.ndjson").write_text("")
    [missing, raw] = temproot._attribute_groups(
        [_group(DIGEST_STRANGER), _group(DIGEST_RAW)], _owner_with_ledger(run_id)
    )
    assert raw["attribution"] == temproot.ATTRIBUTED_UNMANAGED
    assert raw["nodeid"] == "test_raw"
    if reason:
        assert missing["attribution"] == temproot.ATTRIBUTED_UNKNOWN
        assert missing["attribution_reason"] == reason
    else:
        assert missing["attribution"] == temproot.ATTRIBUTED_UNMANAGED
        assert "attribution_reason" not in missing
    assert missing["nodeid"] is None


def test_a_missing_spawn_log_also_makes_a_comm_identity_miss_unknown():
    ledger.Ledger("compacted-comm").append("run_close", spawns=1)

    [group] = temproot._attribute_groups(
        [_comm_group()], _owner_with_ledger("compacted-comm")
    )

    assert group["attribution"] == temproot.ATTRIBUTED_UNKNOWN
    assert group["attribution_reason"] == "spawn log compacted"
