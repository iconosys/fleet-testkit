"""`group_snapshot` tells "no survivors" from "could not look".

A function-level test, by the value gate: the `None` branch is the contract the timeout
message depends on, and it is unreachable through `ManagedTimeout` on any host that has
`/proc`. The `procfs_root` seam is what the start-identity inventory requires of a
registered `procfs-only-inventory`, and this is the test that seam exists for.
"""

from __future__ import annotations

from fleet_testkit import residue
from fleet_testkit.spawn import group_snapshot


def _proc(root, pid, *, pgid, state="S", args=b"sleep\x0060"):
    (root / str(pid)).mkdir()
    (root / str(pid) / "stat").write_text(f"{pid} (sl) ep) {state} 1 {pgid} {pgid} 0")
    (root / str(pid) / "cmdline").write_bytes(args)


def test_given_a_procfs_root_when_snapshotting_a_group_then_only_its_members_are_listed(
    tmp_path,
):
    (tmp_path / "self").mkdir()
    _proc(tmp_path, 41, pgid=40, state="R")
    _proc(tmp_path, 40, pgid=40)
    _proc(tmp_path, 50, pgid=50)
    (tmp_path / "stat").write_text("cpu 0\n")  # the system file, not a pid

    assert group_snapshot(40, procfs_root=tmp_path) == [
        {"pid": 40, "state": "S", "args": "sleep 60"},
        {"pid": 41, "state": "R", "args": "sleep 60"},
    ]
    assert group_snapshot(60, procfs_root=tmp_path) == []


def test_given_no_procfs_when_snapshotting_then_it_answers_could_not_look(
    tmp_path, monkeypatch
):
    # Darwin's libproc is the second backend; with it gone too nothing can look.
    monkeypatch.setattr(residue._LibprocBackend, "available", lambda _self: False)
    assert group_snapshot(40, procfs_root=tmp_path) is None
