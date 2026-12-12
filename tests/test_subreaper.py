"""The supervisor as child subreaper.

Containment, not mitigation: an unmanaged grandchild whose parent exits reparents onto
the supervisor instead of init, so when the run dies the supervisor can kill it. The
hard rule is that the arm signals only what it adopted (or created) and never a group
that also holds a process it has no claim on. :func:`select_targets` is that rule as a
pure function over a process table, which is what most of this module holds it to.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from fleet_testkit import ledger
from fleet_testkit import supervisor as sv

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX process groups only"
)

ME = 100  # the supervisor's own pid in the synthetic tables below


def _table(*rows: tuple[int, int, int, str]) -> dict[int, sv.ProcEntry]:
    return {
        pid: sv.ProcEntry(pid, ppid, pgid, state) for pid, ppid, pgid, state in rows
    }


def _no_digest(_pid: int) -> str | None:
    return None


class TestTheHardRule:
    """A group is signalled whole only when every live member is a target."""

    def test_given_an_adopted_leader_with_its_own_group_then_the_group_is_the_target(
        self,
    ):
        table = _table((200, ME, 200, "S"), (201, 200, 200, "S"), (1, 0, 1, "S"))

        [target] = sv.select_targets({200}, table, digest_of=_no_digest)

        assert target.scope == "group"
        assert target.pgid == 200 and target.pids == {200, 201}
        assert target.leader == 200

    def test_given_an_adopted_pid_in_a_group_with_a_stranger_then_only_the_pid_is_signalled(
        self,
    ):
        # 300 was adopted; 51 shares its process group but descends from init, not us.
        # This is the foreground-shell shape: a raw spawn without a new session shares
        # pytest's group, and pytest's group may be the shell's.
        table = _table((300, ME, 50, "S"), (51, 1, 50, "S"), (50, 1, 50, "S"))

        [target] = sv.select_targets({300}, table, digest_of=_no_digest)

        assert target.scope == "pid"
        assert target.pids == {300}
        assert 51 not in target.pids and 50 not in target.pids

    def test_descendants_of_an_adopted_pid_are_targets_even_in_another_group(self):
        table = _table(
            (400, ME, 400, "S"),
            (401, 400, 401, "S"),  # setsid'd child of the orphan: its own group
            (402, 401, 401, "S"),
        )

        targets = sv.select_targets({400}, table, digest_of=_no_digest)

        by_group = {t.pgid: t for t in targets}
        assert set(by_group) == {400, 401}
        assert by_group[401].scope == "group" and by_group[401].pids == {401, 402}

    def test_a_zombie_is_never_a_target(self):
        table = _table((500, ME, 500, "Z"), (501, ME, 501, "S"))

        targets = sv.select_targets({500, 501}, table, digest_of=_no_digest)

        assert [t.pids for t in targets] == [{501}]

    def test_a_group_id_at_or_below_one_is_never_signalled_as_a_group(self):
        table = _table((600, ME, 1, "S"))

        [target] = sv.select_targets({600}, table, digest_of=_no_digest)

        assert target.scope == "pid" and target.pids == {600}

    def test_nothing_adopted_yields_nothing(self):
        assert (
            sv.select_targets(set(), _table((1, 0, 1, "S")), digest_of=_no_digest) == []
        )


class TestAdoptionIsTheComplementOfCreation:
    def test_a_child_this_process_forked_is_never_adopted(self, tmp_path: Path):
        me = os.getpid()
        supervisor = sv.Supervisor("unit-run", tmp_path / "s.sock")
        supervisor.direct_pids.add(7000)
        table = _table(
            (7000, me, 7000, "S"), (7001, me, 7001, "S"), (7002, me, 7002, "Z")
        )

        assert supervisor._adopted(table) == {7001}

    def test_without_a_subreaper_the_arm_signals_nothing(self, tmp_path: Path):
        supervisor = sv.Supervisor("unit-run", tmp_path / "s.sock")
        supervisor.subreaper = False

        assert supervisor._reap_adopted("run_lost") == []


class TestTheLedgerSaysWhetherTheArmExists:
    def test_unavailable_is_recorded_with_the_canonical_words(self, tmp_path: Path):
        supervisor = sv.Supervisor("unit-run", tmp_path / "s.sock")

        supervisor._record_subreaper(
            False, "platform darwin has no PR_SET_CHILD_SUBREAPER"
        )

        [record] = [
            r for r in ledger.Ledger("unit-run").read()[0] if r["kind"] == "subreaper"
        ]
        assert record["state"] == "unavailable"
        assert record["detail"].startswith(sv.SUBREAPER_UNAVAILABLE)

    def test_armed_is_recorded(self, tmp_path: Path):
        supervisor = sv.Supervisor("unit-run", tmp_path / "s.sock")

        supervisor._record_subreaper(True, "armed")

        [record] = [
            r for r in ledger.Ledger("unit-run").read()[0] if r["kind"] == "subreaper"
        ]
        assert record["state"] == "armed"


class TestTheProcessTable:
    @pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs procfs")
    def test_this_process_is_in_the_table_with_its_real_parent(self):
        table = sv.proc_table()

        assert table[os.getpid()].ppid == os.getppid()
        assert table[os.getpid()].pgid == os.getpgid(0)

    def test_a_missing_procfs_yields_an_empty_table(self, tmp_path: Path):
        assert sv.proc_table(tmp_path / "absent") == {}

    def test_a_comm_with_spaces_and_parens_still_parses(self, tmp_path: Path):
        row = tmp_path / "4242"
        row.mkdir()
        (row / "stat").write_text("4242 (my (odd) name) S 7 9 9 0 -1 4194560 0\n")

        table = sv.proc_table(tmp_path)

        assert (table[4242].ppid, table[4242].pgid, table[4242].state) == (7, 9, "S")


ARMS_ITSELF = """
def test_this_disposable_process_can_become_a_subreaper():
    from fleet_testkit.supervisor import arm_subreaper
    assert arm_subreaper() == (True, "armed")
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="prctl is Linux only")
def test_arming_succeeds_on_this_kernel_in_a_process_that_is_not_this_test_process(
    nested,
):
    """Proved in a NESTED pytest, never in-process: a test process that becomes a
    subreaper would adopt orphans of every other test in the same worker. The nested
    run's own supervisor also arms, so its ledger carries the `subreaper` record."""
    nested.write("test_sample.py", ARMS_ITSELF)

    result = nested.run()

    assert result.returncode == 0, result.output
    armed = nested.ledger_records("subreaper")
    assert armed and armed[0]["state"] == "armed", armed
