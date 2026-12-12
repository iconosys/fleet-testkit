"""Guard contract, ledger semantics, process identity, and collateral safety."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from fleet_testkit_nested_helpers import NestedRunner
from fleet_testkit import acknowledge, guards, identity, ledger, plugin
from fleet_testkit.guards.base import Guard, Outcome, ProbeResult
from fleet_testkit import spawn

SRC = Path(guards.__file__).resolve().parents[1]


# ------------------------------------------------------------------ the contract


def test_given_every_registered_guard_then_it_declares_the_full_contract():
    assert guards.REGISTRY, "the registry is empty"
    for guard in guards.REGISTRY:
        assert isinstance(guard, Guard)
        assert guard.name and guard.since
        assert callable(guard.probe)
        assert callable(guard.negative_control)


def test_given_a_guard_without_a_negative_control_then_the_suite_rejects_it():
    """A guard that cannot be observed failing must be a build failure.

    This is the lesson of a guard that could not fail, as an executable rule rather than a convention.
    """

    class GuardWithNoControl:
        name = "incomplete"
        phase = guards.Phase.IMPORT
        since = "0.1.0"

        def enforce(self, ctx):
            return guards.EnforceResult()

        def probe(self, victim):
            return ProbeResult.passed()

    assert not isinstance(GuardWithNoControl(), Guard), (
        "a guard missing negative_control satisfied the contract — the contract "
        "is not actually being checked"
    )


def test_given_probe_error_then_it_counts_as_failure_and_there_is_no_skip():
    assert Outcome.ERROR.is_failure
    assert Outcome.FAIL.is_failure
    assert not Outcome.PASS.is_failure
    assert not hasattr(Outcome, "SKIP"), (
        "an Outcome.SKIP would let an inconclusive probe read as a pass, which is "
        "exactly how the previous guard stayed green through real corruption"
    )


# --------------------------------------------------------------- no pattern kill


def test_given_the_package_source_then_no_pattern_wide_kill_exists_anywhere():
    """`pkill -f` matches other people's processes, not the caller's ownership tree.

    This fleet already shipped a broad sweep once and it killed the developer's
    own live Codex session. Ownership is proved by a registered group id here,
    so the primitives that cannot prove ownership must be absent, not merely
    unused.
    """
    banned = ("pkill", "killall", "pgrep")
    offenders = []
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in banned:
            for number, line in enumerate(text.splitlines(), start=1):
                if token in line and "no pattern" not in line.lower():
                    offenders.append(f"{path.name}:{number}: {line.strip()}")
    assert not offenders, (
        "pattern-wide kill primitive in package source:\n" + "\n".join(offenders)
    )


def test_given_the_package_source_then_killpg_is_never_called_on_pid_zero_or_one():
    """`killpg(0, ...)` signals the CALLER's own process group — including pytest.

    Guarded centrally rather than at each call site, because getting this wrong
    once turns a cleanup into a self-inflicted outage.
    """
    from fleet_testkit.supervisor import _killpg

    assert _killpg(0, 15) is False
    assert _killpg(1, 15) is False
    assert _killpg(-1, 15) is False
    assert identity.group_alive(0) is False
    assert identity.group_alive(1) is False


# -------------------------------------------------------------------- identity


def test_given_a_live_process_then_liveness_is_alive_and_token_is_stable():
    proc = subprocess.Popen(["bash", "-c", "sleep 5"], start_new_session=True)
    try:
        token = identity.start_token(proc.pid)
        assert token, "no start token for a live process"
        assert (
            identity.liveness(proc.pid, token, None, identity.pid_namespace())
            is identity.Liveness.ALIVE
        )
        assert identity.start_token(proc.pid) == token
    finally:
        os.killpg(proc.pid, 9)
        proc.wait()


def test_given_a_dead_process_then_liveness_is_dead():
    proc = subprocess.Popen(["bash", "-c", "true"], start_new_session=True)
    token = identity.start_token(proc.pid)
    proc.wait()
    assert (
        identity.liveness(proc.pid, token, None, identity.pid_namespace())
        is identity.Liveness.DEAD
    )


def test_given_a_mismatched_start_token_then_liveness_is_dead_not_alive():
    """A recycled pid must never be read as the original process still running."""
    proc = subprocess.Popen(["bash", "-c", "sleep 5"], start_new_session=True)
    try:
        assert (
            identity.liveness(
                proc.pid,
                "definitely-not-the-real-token",
                None,
                identity.pid_namespace(),
            )
            is identity.Liveness.DEAD
        )
    finally:
        os.killpg(proc.pid, 9)
        proc.wait()


def test_given_an_unknown_token_then_liveness_is_unknown_not_dead():
    """UNKNOWN is a real third answer and must not collapse into either side."""
    proc = subprocess.Popen(["bash", "-c", "sleep 5"], start_new_session=True)
    try:
        assert identity.liveness(proc.pid, None) is identity.Liveness.UNKNOWN
    finally:
        os.killpg(proc.pid, 9)
        proc.wait()


def test_given_a_different_boot_id_then_liveness_is_dead_without_a_process_lookup():
    # pid 1 is always alive, so a DEAD answer here can only come from the boot check.
    assert (
        identity.liveness(1, "irrelevant", recorded_boot="some-other-boot")
        is identity.Liveness.DEAD
    )


# ---------------------------------------------------------------------- ledger


def test_given_records_when_read_then_round_trips(tmp_path):
    book = ledger.Ledger("run-a", tmp_path)
    book.append("spawn", pgid=123)
    book.append("reaped", pgid=123, signals=["SIGTERM"])
    records, quarantined = book.read()
    assert [r["kind"] for r in records] == ["spawn", "reaped"]
    assert quarantined == []


def test_given_a_torn_final_line_then_it_is_quarantined_and_the_rest_still_parses(
    tmp_path,
):
    """A torn last line is the signature of a kill mid-write; it must not poison
    every earlier record in the file."""
    book = ledger.Ledger("run-b", tmp_path)
    book.append("spawn", pgid=1)
    book.append("spawn", pgid=2)
    with open(book.path, "a") as handle:
        handle.write('{"kind": "spaw')
    records, quarantined = book.read()
    assert len(records) == 2
    assert len(quarantined) == 1


def test_given_an_unwritable_ledger_then_append_raises_so_spawn_fails_closed(tmp_path):
    blocked = tmp_path / "blocked"
    blocked.mkdir(mode=0o500)
    try:
        with pytest.raises(ledger.LedgerUnwritable):
            ledger.Ledger("run-c", blocked / "sub").append("spawn", pgid=1)
    finally:
        blocked.chmod(0o700)


def test_given_an_argv_then_only_a_digest_is_stored(tmp_path):
    """A durable file must never quote a command line — it can carry a credential."""
    secret = ["curl", "-H", "Authorization: Bearer HUNTER2"]
    book = ledger.Ledger("run-d", tmp_path)
    book.append("spawn", cmd_digest=ledger.cmd_digest(secret))
    assert "HUNTER2" not in book.path.read_text()


def test_given_an_incident_then_it_is_open_until_acknowledged(tmp_path):
    book = ledger.Ledger("run-e", tmp_path)
    book.append("incident", incident_id="i1", groups=[{"pgid": 7, "nodeid": "t::a"}])
    assert len(ledger.open_incidents(tmp_path)) == 1
    assert ledger.acknowledge_all(tmp_path) == 1
    assert ledger.open_incidents(tmp_path) == []


def _ack_records(directory: Path, run_id: str) -> list[dict]:
    records, _ = ledger.Ledger(run_id, directory).read()
    return [r for r in records if r.get("kind") == "incident_ack"]


def test_given_an_acknowledgement_then_the_record_names_its_actor(tmp_path):
    """The ledger is host-wide: an ack clears every session's latch, so it must say who.
    An explicit actor is stored verbatim; the default one names this process."""
    ledger.Ledger("run-g", tmp_path).append(
        "incident", incident_id="i1", groups=[{"pgid": 7}]
    )
    assert (
        ledger.acknowledge_all(tmp_path, actor={"session": "session-test", "pid": 4242})
        == 1
    )
    (ack,) = _ack_records(tmp_path, "run-g")
    assert ack["actor"] == {"session": "session-test", "pid": 4242}

    ledger.Ledger("run-h", tmp_path).append(
        "incident", incident_id="i2", groups=[{"pgid": 8}]
    )
    assert ledger.acknowledge_all(tmp_path) == 1
    (ack,) = _ack_records(tmp_path, "run-h")
    assert ack["actor"]["pid"] == os.getpid()
    assert set(ack["actor"]) >= {"pid", "ppid", "cwd", "user", "session"}


def test_given_a_listed_incident_a_peer_acknowledged_first_then_it_is_reported_as_theirs_and_not_acked_twice(
    tmp_path,
):
    """REGRESSION (measured 2026-10-08 on a shared Linux build host): the CLI listed one incident, a peer
    acknowledged it between the listing and the write, and the CLI then printed
    `acknowledged 0 incident(s)` under its own listing of one. The call must act on the
    set it listed and say which of those a peer already cleared, naming the peer."""
    ledger.Ledger("run-i", tmp_path).append(
        "incident", incident_id="i1", groups=[{"pgid": 7}]
    )
    ledger.Ledger("run-j", tmp_path).append(
        "incident", incident_id="i2", groups=[{"pgid": 8}]
    )
    listed = ledger.open_incidents(tmp_path)
    assert len(listed) == 2
    # The peer's acknowledgement lands after our listing and before our write.
    peer = {"session": "chassis-peer", "pid": 999}
    ledger.Ledger("run-i", tmp_path).append(
        "incident_ack", incident_id="i1", actor=peer
    )

    result = ledger.acknowledge(
        listed, tmp_path, actor={"session": "session-me", "pid": 1}
    )

    assert [i["incident_id"] for i in result.acknowledged] == ["i2"]
    assert [
        (i["incident_id"], prior["actor"]) for i, prior in result.already_acknowledged
    ] == [("i1", peer)]
    assert len(_ack_records(tmp_path, "run-i")) == 1, (
        "a peer's ack must not be duplicated"
    )
    assert ledger.open_incidents(tmp_path) == []


def test_given_a_residue_group_without_a_nodeid_then_owners_render_unknown_not_None():
    """A scratch_residue_sweep group carries a cmd_digest and no nodeid. Both
    the gate and the CLI printed `owners=None` for it, the word for a Python null leaking
    into a report. The shared renderer says `unknown`, as both already did for a malformed
    group, and keeps a real nodeid verbatim."""
    residue = {"groups": [{"pgid": 7, "cmd_digest": "ca8ff631cd4fc311"}]}
    assert ledger.incident_owners(residue) == ["unknown"]
    assert ledger.incident_owners({"groups": [{"pgid": 7, "nodeid": "t::a"}, 3]}) == [
        "t::a",
        "unknown",
    ]
    # A torn record's `groups` that is not a list yields nothing, leaving the caller's
    # own `or 'unknown'` fallback in charge, exactly as the gate already behaved.
    assert ledger.incident_owners({"groups": 1}) == []
    assert ledger.incident_owners({}) == []


def test_given_the_cli_acknowledges_a_residue_incident_then_it_prints_unknown_and_what_it_did(
    tmp_path, monkeypatch, capsys
):
    state = tmp_path / "state"
    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(state))
    (tmp_path / "pyproject.toml").write_text(
        '[tool.fleet-testkit]\nsession_id_env = "TESTKIT_SESSION"\n', encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TESTKIT_SESSION", "session-cli-test")
    ledger.Ledger("residue-run-x", ledger.ledger_dir()).append(
        "incident",
        incident_id="i1",
        detected_by="scratch_residue_sweep",
        groups=[{"pgid": 7, "cmd_digest": "ca8ff631cd4fc311"}],
        acknowledged=False,
    )

    assert acknowledge.main(["--yes", "--run-id", "residue-run-x"]) == 0
    out = capsys.readouterr().out
    assert "owners=unknown" in out
    assert "owners=None" not in out
    assert "acknowledged 1 incident(s)" in out
    (ack,) = _ack_records(ledger.ledger_dir(), "residue-run-x")
    assert ack["actor"]["session"] == "session-cli-test"
    assert ledger.open_incidents(ledger.ledger_dir()) == []


def _two_origin_ledger(tmp_path, monkeypatch):
    """A scratch ledger holding one incident per origin, as measured on 2026-12-05:
    a worker_lost incident from the invoking checkout and a leak from another one."""
    from fleet_testkit import incidents as incidents_mod

    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(tmp_path / "state"))
    mine_root = tmp_path / "mine"
    mine_root.mkdir()
    monkeypatch.setattr(acknowledge, "_checkout_root", lambda: mine_root)
    mine = incidents_mod.capture_origin(mine_root)
    other = {
        **mine,
        "worktree": str(tmp_path / "theirs"),
        "repo": "theirs",
        "branch": "wt/other",
    }
    ledger.Ledger("run-mine", ledger.ledger_dir()).append(
        "incident",
        incident_id="i1",
        detected_by="worker_lost",
        groups=[{"pgid": 7, "nodeid": "t::a"}],
        origin=mine,
        acknowledged=False,
    )
    ledger.Ledger("run-theirs", ledger.ledger_dir()).append(
        "incident",
        incident_id="i2",
        detected_by="scratch_residue_sweep",
        groups=[{"pgid": 8}],
        origin=other,
        acknowledged=False,
    )


def _open_run_ids():
    return sorted(str(i["run_id"]) for i in ledger.open_incidents(ledger.ledger_dir()))


def test_given_two_checkouts_incidents_when_yes_then_only_the_invoking_checkouts_is_cleared(
    tmp_path, monkeypatch, capsys
):
    _two_origin_ledger(tmp_path, monkeypatch)

    assert acknowledge.main(["--yes"]) == 0

    out = capsys.readouterr().out
    assert "acknowledged 1 incident(s)" in out
    assert "left open: 1 incident(s) from other checkouts: run-theirs" in out
    assert _open_run_ids() == ["run-theirs"]


def test_given_another_checkouts_incident_when_named_by_run_id_then_it_is_cleared_too(
    tmp_path, monkeypatch, capsys
):
    _two_origin_ledger(tmp_path, monkeypatch)

    assert acknowledge.main(["--yes", "--run-id", "run-theirs"]) == 0

    assert "acknowledged 2 incident(s)" in capsys.readouterr().out
    assert _open_run_ids() == []


def test_given_only_another_checkouts_incident_when_yes_then_nothing_is_cleared(
    tmp_path, monkeypatch, capsys
):
    _two_origin_ledger(tmp_path, monkeypatch)
    ledger.acknowledge(
        [
            i
            for i in ledger.open_incidents(ledger.ledger_dir())
            if i["run_id"] == "run-mine"
        ]
    )

    assert acknowledge.main(["--yes"]) == 1

    assert (
        "none of the 1 open incident(s) is this checkout's" in capsys.readouterr().err
    )
    assert _open_run_ids() == ["run-theirs"]


def test_given_the_listing_then_each_incident_is_marked_yours_or_another_checkouts(
    tmp_path, monkeypatch, capsys
):
    _two_origin_ledger(tmp_path, monkeypatch)

    assert acknowledge.main([]) == 1

    captured = capsys.readouterr()
    assert "run_id=run-mine" in captured.out and "[yours]" in captured.out
    assert "[other checkout, worktree=" in captured.out
    assert "1 would be acknowledged by --yes" in captured.err
    assert _open_run_ids() == ["run-mine", "run-theirs"]


def test_given_a_run_id_matching_no_open_incident_then_nothing_is_cleared(
    tmp_path, monkeypatch, capsys
):
    _two_origin_ledger(tmp_path, monkeypatch)

    assert acknowledge.main(["--yes", "--run-id", "run-typo"]) == 2

    assert "matches no open incident: run-typo" in capsys.readouterr().err
    assert _open_run_ids() == ["run-mine", "run-theirs"]


def test_given_no_incidents_then_none_are_reported(tmp_path):
    # NEGATIVE CONTROL for incident detection: a clean ledger must be quiet, or
    # the "next run refuses to green" check would fire on every run forever.
    ledger.Ledger("run-f", tmp_path).append("spawn", pgid=1)
    assert ledger.open_incidents(tmp_path) == []


def test_given_a_missing_ledger_directory_then_open_incidents_refuses_to_answer(
    tmp_path,
):
    """`[]` for a directory that was never read is not a measurement.

    A session read the empty list as "no open incidents" on a path it had not proved
    existed; the empty list over a missing directory was byte-identical to the one over a
    clean directory. The API now says which one it is.
    """
    missing = tmp_path / "never-created"
    with pytest.raises(ledger.LedgerDirectoryMissing) as caught:
        ledger.open_incidents(missing)
    assert caught.value.directory == missing
    assert str(missing) in str(caught.value)


def test_given_a_missing_ledger_directory_when_a_top_level_run_checks_then_it_starts(
    monkeypatch, tmp_path
):
    """The one caller that may collapse the distinction: nothing can have been killed
    before anything was recorded, so the first run on a machine starts clean."""
    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(tmp_path / "fresh"))
    assert not ledger.ledger_dir().exists()
    plugin._check_open_incidents(nested=False)  # must not raise


def _origin_at(path: Path, branch: str | None = "main") -> dict:
    """An origin whose worktree EXISTS, so the moot-expiry rule cannot judge it moot and discharge it."""
    return {
        "schema": 2,
        "worktree": str(path),
        "repo": path.name,
        "branch": branch,
        "git_common_dir": None,
        "session": "session-test",
    }


def _force_open(monkeypatch, *records: dict) -> None:
    monkeypatch.setattr(
        plugin.ledger, "open_incidents", lambda directory=None: list(records)
    )


def _force_one_open_incident(monkeypatch):
    """A schema-1 record: no origin and no cause, as every record before 2026-10-08."""
    _force_open(
        monkeypatch,
        {
            "run_id": "residue-run-abc",
            "detected_by": "scratch_residue_sweep",
            "groups": [{"pgid": 7, "nodeid": "tests/test_x.py::t"}],
        },
    )


def _leak_at(path: Path, run_id: str = "residue-run-abc") -> dict:
    return {
        "run_id": run_id,
        "detected_by": "scratch_residue_sweep",
        "cause": "leak",
        "origin": _origin_at(path),
        "groups": [{"pgid": 7, "nodeid": "tests/test_x.py::t"}],
    }


def test_given_a_leak_incident_from_this_checkout_when_a_top_level_run_checks_then_it_is_refused(
    monkeypatch, tmp_path
):
    """The gate still has teeth where they belong: the checkout whose
    test leaked is refused until it acknowledges. The incident's run id is named."""
    _force_open(monkeypatch, _leak_at(tmp_path))

    with pytest.raises(pytest.exit.Exception) as caught:
        plugin._check_open_incidents(nested=False, origin=_origin_at(tmp_path))

    assert "residue-run-abc" in str(caught.value)
    assert "cause=leak" in str(caught.value)


def test_given_a_leak_incident_from_another_checkout_when_a_top_level_run_checks_then_it_starts_with_a_banner(
    monkeypatch, tmp_path
):
    """One checkout's incident used to exit
    every other checkout's run at 4 before collection. It is one banner line now, and the
    banner names the origin so the reader knows whose it is."""
    theirs = tmp_path / "theirs"
    theirs.mkdir()
    mine = tmp_path / "mine"
    mine.mkdir()
    _force_open(monkeypatch, _leak_at(theirs))
    lines: list[str] = []

    plugin._check_open_incidents(
        nested=False, origin=_origin_at(mine), announce=lines.append
    )  # must not raise

    assert len(lines) == 1, lines
    assert "residue-run-abc" in lines[0]
    assert str(theirs) in lines[0]
    assert "cause=leak" in lines[0]


def test_given_a_killed_incident_from_this_checkout_when_a_top_level_run_checks_then_it_starts(
    monkeypatch, tmp_path
):
    """A run killed from outside (timeout, coordinator, OOM, contention) left residue the
    sweep reaped. That is not a defect in this checkout's tests, so even the origin is not
    refused; the record is a banner at most."""
    killed = dict(_leak_at(tmp_path), cause="killed")
    _force_open(monkeypatch, killed)
    lines: list[str] = []

    plugin._check_open_incidents(
        nested=False, origin=_origin_at(tmp_path), announce=lines.append
    )

    assert len(lines) == 1 and "cause=killed" in lines[0], lines


def test_given_a_schema_one_incident_without_an_origin_when_a_top_level_run_checks_then_it_is_banner_only(
    monkeypatch, tmp_path
):
    """A record that cannot name who could act refuses nobody. The pre-2026-10-08 ledgers
    on every host are full of these; after the change none of them blocks a run."""
    _force_one_open_incident(monkeypatch)
    lines: list[str] = []

    plugin._check_open_incidents(
        nested=False, origin=_origin_at(tmp_path), announce=lines.append
    )

    assert len(lines) == 1 and "origin=unknown" in lines[0], lines


def test_given_a_leak_incident_on_the_same_branch_in_a_different_worktree_then_it_is_refused(
    monkeypatch, tmp_path
):
    """second match arm: the worktree that leaked may have been reaped and recreated;
    the repository plus a real branch name still identifies the checkout that can act."""
    old = tmp_path / "repo"
    new = tmp_path / "elsewhere" / "repo"
    new.mkdir(parents=True)
    old.mkdir()
    incident = _leak_at(old)
    incident["origin"]["branch"] = "wt/feature"
    _force_open(monkeypatch, incident)
    mine = _origin_at(new, branch="wt/feature")

    with pytest.raises(pytest.exit.Exception):
        plugin._check_open_incidents(nested=False, origin=mine)

    # A detached checkout never matches on the branch arm, only on the worktree path.
    incident["origin"]["branch"] = "detached"
    plugin._check_open_incidents(
        nested=False, origin=dict(mine, branch="detached"), announce=lambda _m: None
    )


def test_given_a_refusal_then_its_remedy_names_the_ledger_this_run_actually_read(
    monkeypatch, tmp_path
):
    """THE REMEDY MUST BE RUNNABLE, not merely present.

    `conftest.py` pins `XDG_STATE_HOME` to a sandbox for every pytest process, so the
    ledger this gate reads is not the one a bare `python -m fleet_testkit.acknowledge`
    reads. Measured 2026-10-04 while blocked by exactly this: the incident sat in
    a per-user XDG state sandbox, the bare command printed "fleet-testkit: no open
    incidents." and exited 0, and the gate kept refusing -- so the refusal was right, the
    machine was safe, and the one action it named did nothing. `--yes` was the second
    half: the CLI exits 1 and re-prints without it.

    Asserted against the RESOLVED state dir rather than a literal, so the message cannot
    drift from `ledger.state_dir()`, and the env var is `FLEET_TESTKIT_STATE_DIR` because
    that is the direct override -- correct however the dir resolved.
    """
    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(tmp_path))
    _force_open(monkeypatch, _leak_at(tmp_path))

    with pytest.raises(pytest.exit.Exception) as caught:
        plugin._check_open_incidents(nested=False, origin=_origin_at(tmp_path))

    message = str(caught.value)
    assert f"FLEET_TESTKIT_STATE_DIR={ledger.state_dir()}" in message, message
    assert "--yes" in message, message
    assert str(ledger.ledger_dir()) in message, message


def test_given_an_open_incident_when_a_nested_run_checks_then_it_is_not_refused(
    monkeypatch,
):
    """A pytest nested inside an already-guarded run must not inherit its verdict.

    `FLEET_TESTKIT_SOCKET` is in the environment only for a process running INSIDE
    another fleet-testkit run -- an xdist worker, or a pytest a test spawned as an
    instrument (tests/test_cross_tree_import_guard.py does exactly this). Such a
    process is not the reporter of a previous run's incident: the enclosing run
    already is, and it cannot act on the remedy either, because acknowledging would
    discard an incident its parent still has to report. Refusing there converted an
    unrelated test's positive control into exit 4 (measured
    2026-10-02 in a consumer's import-guard test).

    `nested` arrives as a PARAMETER rather than being read from the environment here,
    because `GuardPlugin.start()` publishes `FLEET_TESTKIT_SOCKET` into the top-level
    run's own environment before this check runs -- so reading it at check time made
    every top-level run look nested. Both of these tests passed throughout that
    regression, which is the point: they constrain the function, and the defect was in
    its caller.
    """
    _force_one_open_incident(monkeypatch)

    plugin._check_open_incidents(nested=True)  # must not raise


def test_given_an_open_incident_when_a_real_top_level_pytest_starts_then_it_refuses(
    nested,
):
    """The CALL SITE, which neither unit test above can reach.

    `pytest_configure` decides `nested` for itself, and that decision is the thing that
    broke: `GuardPlugin.start()` writes `FLEET_TESTKIT_SOCKET` into the configuring
    process's own environment, so a check that re-read it saw every top-level run as
    nested and the refusal became inert (measured 2026-10-02: exit 4 and the
    incident named before the regression, exit 0 and a passing test after it).

    `NestedRunner` is a faithful instrument here precisely because it POPS that variable
    from the child's environment, so the child is a real top-level run with its own
    private ledger, not a nested one.
    """
    ledger.Ledger("residue-planted", nested.state_dir / "ledger").append(
        "incident",
        incident_id="k2cvb-callsite",
        detected_by="scratch_residue_sweep",
        groups=[{"pgid": 4242, "nodeid": "tests/test_x.py::t"}],
        acknowledged=False,
        cause="leak",
        # The nested run's rootpath IS nested.root, so this incident is that run's own.
        origin=_origin_at(nested.root, branch=None),
    )
    nested.write("test_sample.py", "def test_noop():\n    pass\n")

    result = nested.run()

    assert result.returncode != 0, (
        "a top-level run started clean over its own checkout's unacknowledged leak, so a "
        f"leaked test's forced cleanup is now a silent green\n{result.output}"
    )
    assert "residue-planted" in result.output, (
        f"the refusal did not name the incident it is reporting\n{result.output}"
    )


def test_given_another_checkouts_open_incident_when_a_real_top_level_pytest_starts_then_it_runs_and_banners(
    nested, tmp_path
):
    """The call site for the origin-only refusal's other half: a different checkout's incident is
    a banner in this run's output and never its exit code. The planted origin names a
    directory that exists, so the moot-expiry rule cannot judge it moot and the banner arm is what is
    exercised."""
    theirs = tmp_path / "another-checkout"
    theirs.mkdir()
    ledger.Ledger("residue-theirs", nested.state_dir / "ledger").append(
        "incident",
        incident_id="theirs-1",
        detected_by="scratch_residue_sweep",
        groups=[{"pgid": 4242, "cmd_digest": "deadbeef00000000"}],
        acknowledged=False,
        cause="leak",
        origin=_origin_at(theirs, branch="wt/theirs"),
    )
    nested.write("test_sample.py", "def test_noop():\n    pass\n")

    result = nested.run()

    assert result.returncode == 0, (
        "another checkout's incident exited this run before collection, which is the "
        f"host-wide latch that the origin-only refusal removes\n{result.output}"
    )
    assert "residue-theirs" in result.output and str(theirs) in result.output, (
        f"the run started but did not banner the open incident it saw\n{result.output}"
    )


def test_given_one_leak_incident_on_a_shared_ledger_when_two_checkouts_start_then_only_its_origin_is_refused_and_the_other_banners(
    nested, tmp_path
):
    """Measured with TWO origins over ONE host ledger.

    The two halves above each plant their own ledger, so neither shows that the same
    record refuses one checkout and only banners the other. Here both real top-level runs
    read one state dir: the incident's origin (the main tree in the measured case) exits
    non-zero naming it, and a different checkout runs green and prints the banner. The
    banner is pinned rather than silence because ``_check_open_incidents`` announces every
    non-refusing open incident. A 2026-10-08 sibling run showed no banner; that
    reading does not say whether the incident existed yet when it ran, so it is not
    evidence of a silent arm.
    """
    ledger.Ledger("residue-shared", nested.state_dir / "ledger").append(
        "incident",
        incident_id="bot97-two-origins",
        detected_by="scratch_residue_sweep",
        groups=[{"pgid": 4242, "nodeid": "tests/test_x.py::t"}],
        acknowledged=False,
        cause="leak",
        origin=_origin_at(nested.root, branch=None),
    )
    sibling = NestedRunner(tmp_path / "sibling-checkout")
    for runner in (nested, sibling):
        runner.write("test_sample.py", "def test_noop():\n    pass\n")

    in_origin = nested.run()
    elsewhere = sibling.run(
        env=sibling.env(FLEET_TESTKIT_STATE_DIR=str(nested.state_dir))
    )

    assert in_origin.returncode != 0, (
        f"the incident's own checkout started clean over it\n{in_origin.output}"
    )
    assert "residue-shared" in in_origin.output, in_origin.output
    assert elsewhere.returncode == 0, (
        "a different checkout was refused on another checkout's leak, which is the "
        f"host-wide latch that the origin-only refusal removed\n{elsewhere.output}"
    )
    banner = [
        line
        for line in elsewhere.output.splitlines()
        if "open incident run_id=residue-shared" in line
    ]
    assert banner and str(nested.root) in banner[0], (
        f"the other checkout did not banner the open incident\n{elsewhere.output}"
    )


def test_given_a_malformed_incident_record_when_a_top_level_run_checks_then_it_refuses_and_names_it_instead_of_crashing(
    monkeypatch, tmp_path
):
    """A record this check cannot parse must still STOP the run.

    The check reads records written by a process that may have been ``SIGKILL``ed
    mid-append, so a truncated or wrong-shaped record is exactly the case it exists
    to cover. Raising ``TypeError`` out of ``pytest_configure`` turns that into an
    INTERNALERROR that names neither the incident nor the remedy -- a reader sees a
    crash in the guard rather than the report the guard owes them.

    ``groups`` is the integer 1 here and one element of the second record is a bare
    string: both are read defensively, the owners they cannot resolve are reported
    as ``unknown``, and the well-formed owner alongside them is still listed. Both
    records carry THIS checkout's origin, so they reach the refusal arm;
    a malformed record from elsewhere would be a banner, read just as defensively.
    """
    monkeypatch.setattr(
        plugin.ledger,
        "open_incidents",
        lambda directory=None: [
            {
                "run_id": "malformed-groups-int",
                "detected_by": "scratch_residue_sweep",
                "groups": 1,
                "cause": "leak",
                "origin": _origin_at(tmp_path),
            },
            {
                "run_id": "malformed-group-element",
                "detected_by": "session_sweep",
                "groups": ["not-a-mapping", {"pgid": 9, "nodeid": "tests/t.py::ok"}],
                "cause": "unknown",
                "origin": _origin_at(tmp_path),
            },
        ],
    )

    with pytest.raises(pytest.exit.Exception) as caught:
        plugin._check_open_incidents(nested=False, origin=_origin_at(tmp_path))

    message = str(caught.value)
    assert "malformed-groups-int" in message, message
    assert "scratch_residue_sweep" in message, message
    assert "owners=unknown" in message, message
    assert "malformed-group-element" in message, message
    assert "tests/t.py::ok" in message, message


def test_given_a_mixed_groups_list_then_the_refusal_lists_the_well_formed_owner_and_reports_the_rest_unknown(
    monkeypatch, tmp_path
):
    """Partial attribution, asserted as the rendered owner list.

    The oracle here is the WHOLE ``owners=`` field rather than two substring hits,
    and that is the difference that makes it a test of partial attribution. ``owners=unknown``
    and ``owners=tests/test_x.py::t`` can both appear in a refusal that dropped the
    other group entirely, or that reported one record twice; only the joined field
    says "the malformed element degraded to ``unknown`` AND the well-formed one
    beside it survived". The unparseable-record test asserts the substrings across two records; this
    asserts the composition within one.

    Discriminating, not a pin: against the earlier ``plugin.py`` this list raised
    ``AttributeError: 'int' object has no attribute 'get'`` out of the owner
    comprehension. The red arm is recorded in the Implementation Audit.
    """
    monkeypatch.setattr(
        plugin.ledger,
        "open_incidents",
        lambda directory=None: [
            {
                "run_id": "mixed-groups-run",
                "detected_by": "scratch_residue_sweep",
                "groups": [1, {"nodeid": "tests/test_x.py::t"}],
                "cause": "leak",
                "origin": _origin_at(tmp_path),
            }
        ],
    )

    with pytest.raises(pytest.exit.Exception) as caught:
        plugin._check_open_incidents(nested=False, origin=_origin_at(tmp_path))

    message = str(caught.value)
    assert "owners=tests/test_x.py::t, unknown" in message, message
    assert "TypeError" not in message, message
    assert "AttributeError" not in message, message


def test_given_a_well_formed_incident_then_the_refusal_line_is_byte_identical_to_the_pinned_text(
    monkeypatch, tmp_path
):
    """A PARITY PIN. Green on both arms, deliberately.

    A later change made the owner read defensive, and the thing a defensive read can silently
    cost is the refusal's existing wording for the records that are fine. The
    surrounding oracle tests would not notice: they assert that a ``run_id``
    appears, which survives almost any rewording. So the line is pinned here
    character for character, two leading spaces included, against the text the
    check produced BEFORE that change -- that byte-for-byte equality is the parity claim,
    and this test is the only place it is falsifiable.

    It passes on both arms by construction. It is not a regression test and must not
    be counted as one; its job is to fail on the NEXT change to this text. It did its
    job on 2026-10-08: the line gained a `cause=` field between
    `detected_by` and `groups`, and this pin was re-set to the new text deliberately.
    """
    monkeypatch.setattr(
        plugin.ledger,
        "open_incidents",
        lambda directory=None: [
            {
                "run_id": "residue-run-abc",
                "detected_by": "scratch_residue_sweep",
                "groups": [{"pgid": 4242, "nodeid": "tests/test_x.py::t"}],
                "cause": "leak",
                "origin": _origin_at(tmp_path),
            }
        ],
    )

    with pytest.raises(pytest.exit.Exception) as caught:
        plugin._check_open_incidents(nested=False, origin=_origin_at(tmp_path))

    expected = (
        "  run_id=residue-run-abc detected_by=scratch_residue_sweep cause=leak "
        "groups=1 owners=tests/test_x.py::t"
    )
    assert expected in str(caught.value), (
        f"the refusal line for a WELL-FORMED record changed\nexpected: {expected!r}\n"
        f"actual:\n{caught.value}"
    )


# --------------------------------------------------------- audit event inventory


def test_given_cpython_process_creation_apis_then_every_event_is_in_the_inventory():
    """Observe the events CPython actually raises and require we hook them all.

    This is a real probe rather than a restatement of the constant: it calls each
    process-creation API under a recording hook in a child interpreter and
    compares what fired against the inventory. It cannot detect a gateway nobody
    has thought of, and that limit is stated rather than papered over.
    """
    probe = r"""
import os, subprocess, sys
seen = set()
sys.addaudithook(lambda event, args: seen.add(event))
try:
    subprocess.run(["true"], capture_output=True)
except Exception:
    pass
try:
    os.system("true")
except Exception:
    pass
pid = os.posix_spawn("/usr/bin/true", ["true"], os.environ)
os.waitpid(pid, 0)
interesting = {e for e in seen if any(
    k in e for k in ("Popen", "system", "spawn", "fork", "exec")
)}
print("\n".join(sorted(interesting)))
"""
    out = spawn.run([sys.executable, "-c", probe], check=True)
    observed = {line for line in out.stdout.split() if line}
    from fleet_testkit.policy import PROCESS_CREATION_EVENTS

    missing = observed - set(PROCESS_CREATION_EVENTS)
    assert not missing, (
        f"CPython raises process-creation audit events we do not hook: {sorted(missing)}"
    )


# --------------------------------------------------------------- runtime dirs


def test_given_a_clean_run_when_its_supervisor_exits_then_its_runtime_dir_is_gone(
    nested,
):
    """One ``runs/<run_id>`` per run, never removed (10,224 on a shared Linux build host)."""
    import time

    nested.write("test_sample.py", "def test_noop():\n    pass\n")
    assert nested.run().returncode == 0
    runs = nested.state_dir / "runs"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and any(runs.iterdir()):
        time.sleep(0.1)
    assert not any(runs.iterdir()), sorted(path.name for path in runs.iterdir())


def test_given_a_supervisor_that_wrote_to_stderr_when_it_exits_then_its_runtime_dir_is_kept(
    monkeypatch, tmp_path
):
    from fleet_testkit import client, supervisor

    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(tmp_path))
    quiet, noisy = client.runtime_dir("quiet"), client.runtime_dir("noisy")
    for directory, text in ((quiet, ""), (noisy, "Traceback ...\n")):
        directory.mkdir(parents=True)
        (directory / "supervisor.err").write_text(text, encoding="utf-8")

    supervisor.retire_runtime_dir("quiet")
    supervisor.retire_runtime_dir("noisy")

    assert not quiet.exists()
    assert (noisy / "supervisor.err").read_text(encoding="utf-8") == "Traceback ...\n"
