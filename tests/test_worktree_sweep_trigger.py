"""The supervisor runs the consumer's configured sweeper when a run dies.

The sweeper here is a stand-in that deregisters, with real git, every worktree under the
temp roots it is given. What is under test is the trigger: the configured argv is completed
by the plugin, run by the supervisor after the pytest parent is SIGKILLed, and its outcome is
written to the ledger whichever way it went. The sweeper's own safety rules are its owner's
to test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from fleet_testkit import scratch, spawn
from fleet_testkit import supervisor as supervisor_module
from fleet_testkit_nested_helpers import wait_for_records

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX process groups and git worktrees only"
)

ENV_REPO = "TESTKIT_NESTED_REPO"
ENV_SCRATCH_RECORD = "TESTKIT_SCRATCH_RECORD"
ENV_ARGV_RECORD = "TESTKIT_SWEEPER_ARGV"

STAND_IN_SWEEPER = """
import argparse, json, os, pathlib, subprocess, sys

parser = argparse.ArgumentParser()
parser.add_argument("--mode", default="sweep")
parser.add_argument("--repo", required=True)
parser.add_argument("--temp-root", action="append", default=[])
args = parser.parse_args()
pathlib.Path(os.environ["TESTKIT_SWEEPER_ARGV"]).write_text(json.dumps(sys.argv))
if args.mode == "fail":
    print("stand-in refused", file=sys.stderr)
    sys.exit(3)
if args.mode == "list":
    print("[1, 2]")
    sys.exit(0)
roots = [pathlib.Path(root).resolve() for root in args.temp_root]
listing = subprocess.run(
    ["git", "-C", args.repo, "worktree", "list", "--porcelain"],
    capture_output=True, text=True, check=True,
).stdout
swept = []
for line in listing.splitlines():
    if not line.startswith("worktree "):
        continue
    path = pathlib.Path(line.removeprefix("worktree ")).resolve()
    if any(path.is_relative_to(root) for root in roots):
        subprocess.run(
            ["git", "-C", args.repo, "worktree", "remove", "--force", str(path)],
            check=True, capture_output=True,
        )
        swept.append(str(path))
print(json.dumps({
    "repo": args.repo, "temp_roots": args.temp_root, "candidates": len(swept),
    "swept": len(swept), "pruned": 0, "live": 0, "unknown": 0,
    "git_prune": {"ran": False}, "details": [],
}))
"""

REGISTERS_UNDER_THIS_RUN = """
def test_registers_a_scratch_worktree(tmp_path):
    repo = pathlib.Path(os.environ["TESTKIT_NESTED_REPO"])
    for argv in (
        ["init", "-q", "--initial-branch", "main"],
        ["-c", "user.email=trigger@example.invalid", "-c", "user.name=Trigger Test",
         "commit", "-q", "--allow-empty", "-m", "nested checkout"],
    ):
        subprocess.run(["git", "-C", str(repo), *argv], check=True, capture_output=True)
    scratch_path = tmp_path / "scratch"
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "--detach", str(scratch_path), "HEAD"],
        check=True,
        capture_output=True,
    )
    pathlib.Path(os.environ["TESTKIT_SCRATCH_RECORD"]).write_text(str(scratch_path))
    handle = spawn.popen(["/bin/sh", "-c", "while :; do sleep 1; done"])
    record(handle.pgid)
    time.sleep(120)
"""


def _git(repo: Path, *args: str) -> str:
    return spawn.run(["git", "-C", str(repo), *args], timeout=120, check=True).stdout


def _registered_paths(repo: Path) -> set[str]:
    return {
        line.removeprefix("worktree ")
        for line in _git(repo, "worktree", "list", "--porcelain").splitlines()
        if line.startswith("worktree ")
    }


def _sweep_records(
    nested, kind: str = "worktree_sweep", timeout: float = 20.0
) -> list[dict]:
    return wait_for_records(nested, kind, timeout)


def _prepare(nested, sentinel_source, sweeper_argv: list[str] | None, **overrides):
    repo = nested.root
    nested.write("stand_in_sweeper.py", STAND_IN_SWEEPER)
    table = "[tool.fleet-testkit]\n"
    if sweeper_argv is not None:
        table += f"worktree_sweeper_argv = {json.dumps(sweeper_argv)}\n"
    nested.write("pyproject.toml", table)
    nested.write("test_sample.py", sentinel_source(REGISTERS_UNDER_THIS_RUN))
    tmpdir = nested.root.parent / "nested-tmp"
    tmpdir.mkdir(exist_ok=True)
    env = nested.env(
        TMPDIR=str(tmpdir),
        **{scratch.ENV_ROOT: str(tmpdir)},
        **{
            ENV_REPO: str(repo),
            ENV_SCRATCH_RECORD: str(nested.root / "scratch-path.txt"),
            ENV_ARGV_RECORD: str(nested.root.parent / "sweeper-argv.json"),
        },
        **overrides,
    )
    return repo, env


def _scratch_path(nested) -> Path:
    record = nested.root / "scratch-path.txt"
    assert record.is_file(), "the nested run never registered a worktree"
    return Path(record.read_text(encoding="utf-8").strip())


STAND_IN_ARGV = ["{python}", "stand_in_sweeper.py", "--mode", "sweep"]


class TestTheConfiguredSweeperRunsWhenTheRunDies:
    def test_given_a_configured_sweeper_and_a_sigkilled_run_when_the_supervisor_exits_then_the_sweeper_ran_and_the_registration_is_gone(
        self, nested, sentinel_source
    ):
        repo, env = _prepare(nested, sentinel_source, STAND_IN_ARGV)

        killed = nested.run(env=env, kill_after=120)

        assert killed.returncode != 0, killed.output
        scratch_path = _scratch_path(nested)
        records = _sweep_records(nested)
        assert [record["status"] for record in records] == ["ok"], records
        assert records[0]["swept"] == 1, records
        assert records[0]["trigger"] == "supervisor_shutdown", records
        assert records[0]["repo"] == str(repo), records
        assert str(scratch_path) not in _registered_paths(repo)
        argv = json.loads(Path(env[ENV_ARGV_RECORD]).read_text(encoding="utf-8"))
        assert argv[0] == "stand_in_sweeper.py", argv
        assert argv[1:5] == ["--mode", "sweep", "--repo", str(repo)], argv
        assert "--temp-root" in argv, argv

    def test_negative_control_given_the_sweep_is_disabled_then_the_same_kill_leaves_it_registered(
        self, nested, sentinel_source
    ):
        repo, env = _prepare(
            nested,
            sentinel_source,
            STAND_IN_ARGV,
            FLEET_TESTKIT_NEGATIVE_CONTROL="1",
            FLEET_TESTKIT_DISABLE="worktree_sweep",
        )

        killed = nested.run(env=env, kill_after=120)

        assert killed.returncode != 0, killed.output
        scratch_path = _scratch_path(nested)
        records = _sweep_records(nested)
        assert [record["status"] for record in records] == ["negative_control"], records
        assert str(scratch_path) in _registered_paths(repo)
        assert not Path(env[ENV_ARGV_RECORD]).exists()

    def test_given_no_sweeper_configured_when_the_run_is_killed_then_nothing_is_armed_or_run(
        self, nested, sentinel_source
    ):
        repo, env = _prepare(nested, sentinel_source, None)

        killed = nested.run(env=env, kill_after=120)

        assert killed.returncode != 0, killed.output
        scratch_path = _scratch_path(nested)
        assert _sweep_records(nested, "worktree_sweep_armed", timeout=5.0) == []
        assert _sweep_records(nested, timeout=5.0) == []
        assert str(scratch_path) in _registered_paths(repo)


class TestEveryOutcomeIsRecorded:
    @pytest.mark.parametrize(
        ("argv", "status", "detail"),
        [
            (
                ["{python}", "stand_in_sweeper.py", "--mode", "fail"],
                "failed",
                "exit 3: stand-in refused",
            ),
            (
                ["{python}", "stand_in_sweeper.py", "--mode", "list"],
                "failed",
                "not a JSON object",
            ),
            (
                ["./no-such-sweeper"],
                "unavailable",
                "cannot launch the sweeper './no-such-sweeper'",
            ),
        ],
        ids=["non-zero-exit", "no-json-object", "cannot-launch"],
    )
    def test_given_a_sweeper_that_cannot_sweep_when_the_run_is_killed_then_one_record_names_why(
        self, nested, sentinel_source, argv, status, detail
    ):
        repo, env = _prepare(nested, sentinel_source, argv)

        killed = nested.run(env=env, kill_after=120)

        assert killed.returncode != 0, killed.output
        records = _sweep_records(nested)
        assert [record["status"] for record in records] == [status], records
        assert detail in records[0]["detail"], records
        assert records[0]["repo"] == str(repo), records
        assert str(_scratch_path(nested)) in _registered_paths(repo)


class TestArmingIsTheRunsAlone:
    """Who may arm the trigger, what it refuses, and what an armed sweep records.

    Driven against a real ``Supervisor`` instance with no socket bound: these are
    statements about one handler's argument checking and its record.
    """

    def _supervisor(self, tmp_path: Path):
        return supervisor_module.Supervisor("run-under-test", tmp_path / "unused.sock")

    def _lease(self, role: str):
        lease = supervisor_module.Lease("lease-under-test", conn=None)
        lease.role = role
        return lease

    def _spec(self, tmp_path: Path, argv: list[str]) -> dict:
        return {"argv": argv, "repo": str(tmp_path), "cwd": str(tmp_path)}

    def test_given_a_worker_lease_when_it_tries_to_arm_the_sweep_then_it_is_refused(
        self, tmp_path
    ):
        supervisor = self._supervisor(tmp_path)

        reply = supervisor._op_arm_worktree_sweep(
            self._lease("worker"), {"spec": self._spec(tmp_path, ["true"])}, []
        )

        assert reply["ok"] is False, reply
        assert "only the run lease" in reply["error"], reply
        assert supervisor.worktree_sweep_spec is None

    @pytest.mark.parametrize(
        "spec",
        [{"argv": ["true"]}, {"repo": "/nowhere"}, {"argv": [], "repo": "/nowhere"}],
        ids=["no-repo", "no-argv", "empty-argv"],
    )
    def test_given_a_spec_missing_its_argv_or_repo_when_arming_then_it_is_refused_rather_than_guessed(
        self, tmp_path, spec
    ):
        supervisor = self._supervisor(tmp_path)

        reply = supervisor._op_arm_worktree_sweep(
            self._lease("run"), {"spec": spec}, []
        )

        assert reply["ok"] is False, reply
        assert "knows nothing about any checkout" in reply["error"], reply
        assert supervisor.worktree_sweep_spec is None

    def test_given_no_armed_spec_when_the_supervisor_shuts_down_then_nothing_is_recorded(
        self, tmp_path
    ):
        supervisor = self._supervisor(tmp_path)

        assert supervisor._sweep_worktrees("supervisor_shutdown") is None
        assert supervisor.ledger.read()[0] == []
