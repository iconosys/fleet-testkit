"""The supervisor's kill-notice claim is made only where it is safe, and logged when not.

``FLEET_TESTKIT_KILL_NOTICE`` is an environment variable, so
any caller can point it anywhere. The supervisor writes ``<notice>.claim.<controller pid>``
beside it at bind and removes it at shutdown. It may do so only in a directory that is its
own realpath, owned by this uid and writable by nobody else (what ``mktemp -d`` makes),
exclusively and without following a symlink. Anything already standing there is left as it
was, and every skip is a ledger line naming which test failed.

Each test starts a real supervisor from this process, so this process is its controller
and the claim path is known in advance, and each waits for that supervisor to shut down
whatever happens.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest
from fleet_testkit import client, policy, supervisor
from fleet_testkit.incidents import KILL_NOTICE_ENV

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX supervisor only"
)

SHUTDOWN_BOUND = 60.0
NOTICE = "test-gate-tier2.kill-notice"


def _private_dir(path: Path) -> Path:
    path.mkdir()
    path.chmod(0o700)
    return path


def _claim_in(directory: Path) -> Path:
    return directory / f"{NOTICE}.claim.{os.getpid()}"


def _skips(state: Path) -> list[dict]:
    records = []
    for path in sorted((state / "ledger").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("kind") == "kill_notice_claim":
                records.append(record)
    return records


def _run_supervisor(tmp_path: Path, monkeypatch, notice: Path, while_live=None) -> Path:
    """One supervisor lifetime with ``notice`` as its kill notice; returns its state dir."""
    state = tmp_path / "state"
    monkeypatch.setenv(KILL_NOTICE_ENV, str(notice))
    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(state))
    with policy.sanctioned():
        _run_id, sock_path = client.start_supervisor()
    try:
        lease = client.LeaseClient(sock_path, role="run")
        try:
            if while_live is not None:
                while_live()
        finally:
            lease.close()
    finally:
        deadline = time.monotonic() + SHUTDOWN_BOUND
        while sock_path.exists():
            assert time.monotonic() < deadline, "the supervisor never shut down"
            time.sleep(0.05)
    return state


def test_given_a_private_directory_when_a_supervisor_runs_then_it_holds_the_claim_and_removes_it(
    tmp_path, monkeypatch
):
    gate_tmp = _private_dir(tmp_path / "gate-tmp")
    claim = _claim_in(gate_tmp)
    seen = []
    state = _run_supervisor(
        tmp_path,
        monkeypatch,
        gate_tmp / NOTICE,
        while_live=lambda: seen.append(claim.read_text(encoding="utf-8")),
    )
    assert seen and seen[0].strip().isdigit(), seen
    assert not claim.exists(), "the supervisor left its own claim behind"
    assert _skips(state) == []


def test_given_a_symlink_planted_at_the_claim_path_when_a_supervisor_runs_then_it_is_neither_followed_nor_removed(
    tmp_path, monkeypatch
):
    gate_tmp = _private_dir(tmp_path / "gate-tmp")
    target = tmp_path / "tracked.txt"
    target.write_text("original\n", encoding="utf-8")
    claim = _claim_in(gate_tmp)
    claim.symlink_to(target)
    state = _run_supervisor(
        tmp_path,
        monkeypatch,
        gate_tmp / NOTICE,
        while_live=lambda: None,
    )
    assert claim.is_symlink(), "the supervisor removed a claim path it did not create"
    assert os.readlink(claim) == str(target)
    assert target.read_text(encoding="utf-8") == "original\n"
    assert [r["reason"] for r in _skips(state)] == ["create: EEXIST"]


def test_given_a_regular_file_at_the_claim_path_when_a_supervisor_runs_then_it_is_left_as_it_was(
    tmp_path, monkeypatch
):
    gate_tmp = _private_dir(tmp_path / "gate-tmp")
    claim = _claim_in(gate_tmp)
    claim.write_text("someone else's\n", encoding="utf-8")
    state = _run_supervisor(tmp_path, monkeypatch, gate_tmp / NOTICE)
    assert claim.read_text(encoding="utf-8") == "someone else's\n"
    assert [r["reason"] for r in _skips(state)] == ["create: EEXIST"]


def test_given_a_symlinked_parent_directory_when_a_supervisor_runs_then_no_claim_is_made_and_it_is_logged(
    tmp_path, monkeypatch
):
    real = _private_dir(tmp_path / "real")
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    seen = []
    state = _run_supervisor(
        tmp_path,
        monkeypatch,
        linked / NOTICE,
        while_live=lambda: seen.extend(real.iterdir()),
    )
    assert seen == [], "a claim was made through a symlinked directory"
    assert list(real.iterdir()) == []
    assert [r["reason"].split(":")[0] for r in _skips(state)] == ["realpath"]


def test_given_a_group_writable_parent_directory_when_a_supervisor_runs_then_no_claim_is_made_and_it_is_logged(
    tmp_path, monkeypatch
):
    shared = _private_dir(tmp_path / "shared")
    shared.chmod(0o770)
    seen = []
    state = _run_supervisor(
        tmp_path,
        monkeypatch,
        shared / NOTICE,
        while_live=lambda: seen.extend(shared.iterdir()),
    )
    assert seen == [], "a claim was made in a group-writable directory"
    assert [r["reason"] for r in _skips(state)] == [
        "mode: 0o770 is group- or world-writable"
    ]


def test_given_an_ancestor_swapped_for_a_symlink_after_the_realpath_check_then_no_claim_is_made_and_it_is_logged(
    tmp_path, monkeypatch
):
    """The realpath check and the directory open are two path walks.

    The hook point is ``os.path.realpath``: it answers truly, then swaps an ancestor of
    the notice's directory for a symlink to another private directory of this uid, which
    the owner and mode checks would pass. No claim may land in that other directory.
    """
    ancestor = tmp_path / "ancestor"
    _private_dir(ancestor)
    gate_tmp = _private_dir(ancestor / "gate-tmp")
    elsewhere = _private_dir(tmp_path / "elsewhere")
    decoy = _private_dir(elsewhere / "gate-tmp")
    real_realpath = os.path.realpath
    swapped = []

    def realpath_then_swap(path, *args, **kwargs):
        answer = real_realpath(path, *args, **kwargs)
        if str(path) == str(gate_tmp) and not swapped:
            ancestor.rename(tmp_path / "ancestor-moved")
            ancestor.symlink_to(elsewhere, target_is_directory=True)
            swapped.append(True)
        return answer

    state = tmp_path / "state"
    monkeypatch.setenv(KILL_NOTICE_ENV, str(gate_tmp / NOTICE))
    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(state))
    run = supervisor.Supervisor("pzboa-swap", tmp_path / "unused.sock")
    run.controller_pid = os.getpid()
    monkeypatch.setattr(os.path, "realpath", realpath_then_swap)
    try:
        run._hold_kill_notice_claim()
        landed = list(decoy.iterdir())
    finally:
        monkeypatch.setattr(os.path, "realpath", real_realpath)
        run._release_kill_notice_claim()
        run.selector.close()

    assert swapped, "the hook never ran, so the race was not exercised"
    assert landed == [], "a claim was made through an ancestor swapped for a symlink"
    reasons = [r["reason"] for r in _skips(state)]
    assert len(reasons) == 1 and reasons[0].startswith("walk: "), reasons
