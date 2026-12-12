"""Helpers the nested-run tests import by name, kept out of ``conftest.py`` on purpose.

A test module that writes ``from conftest import X`` gets whichever module pytest imported
first under the bare name ``conftest``. In one invocation that lists this directory AFTER
``tests/`` that is the repo's ``tests/conftest.py``, and collection fails. A
uniquely named module resolves to this file whatever the argument order.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from fleet_testkit import scratch, spawn


# A Bash loop that repeatedly creates `sleep` grandchildren. This is the exact
# shape of the live leak: signalling only the Bash pid leaves the current
# `sleep` reparented, so cleanup has to address the process group.
SENTINEL = "while true; do sleep 1; done"
CHECKOUT_SRC = Path(__file__).resolve().parents[1] / "src"


@dataclass
class NestedResult:
    returncode: int
    stdout: str
    stderr: str
    pgids: list[int]

    @property
    def output(self) -> str:
        return self.stdout + self.stderr


def group_alive(pgid: int) -> bool:
    """True while any member of `pgid` lives. Ownership by group id, never a pattern."""
    if pgid <= 1:
        return False
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    return True


def wait_gone(pgid: int, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not group_alive(pgid):
            return True
        time.sleep(0.05)
    return not group_alive(pgid)


def wait_path_gone(path: Path, timeout: float = 60.0) -> bool:
    """Poll until ``path`` no longer exists; a supervisor removes its socket as it exits."""
    deadline = time.monotonic() + timeout
    while path.exists():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def wait_for_reap(runner, pgid: int, reason: str, timeout: float = 10.0) -> list[dict]:
    """Poll the ledger for a `reaped` record naming `pgid` and `reason`; [] on timeout.

    A single read is NOT equivalent. The supervisor is an external process, so its ledger
    append happens on its own timeline, and `wait_gone` returning only proves the group is
    gone -- it says nothing about the record having landed. Measured on the
    controller-SIGKILL case: a single read after `wait_gone` saw an empty ledger, and the
    record appeared within ~250ms of the first poll.

    A single read is sound only where the nested run OUTLIVES the read, which is why the
    worker-death test above gets away with one: its controller is still running. Anything
    whose subject is the run's own collapse must poll.
    """
    deadline = time.monotonic() + timeout
    while True:
        found = [
            r
            for r in runner.ledger_records("reaped")
            if r.get("pgid") == pgid and r.get("reason") == reason
        ]
        if found or time.monotonic() >= deadline:
            return found
        time.sleep(0.1)


def wait_for_records(runner, kind: str, timeout: float = 20.0) -> list[dict]:
    """Poll the ledger for records of ``kind``; [] on timeout.

    Same reasoning as :func:`wait_for_reap`: the supervisor writes on its own timeline,
    after the controller is dead.
    """
    deadline = time.monotonic() + timeout
    while True:
        found = runner.ledger_records(kind)
        if found or time.monotonic() >= deadline:
            return found
        time.sleep(0.1)


def wait_for_incident(runner, detected_by: str, timeout: float = 10.0) -> list[dict]:
    """Poll the ledger for `incident` records with this `detected_by`; [] on timeout.

    Same reasoning as :func:`wait_for_reap`: the supervisor writes the incident one
    append after the reap records, on its own timeline, after the controller is dead.
    """
    deadline = time.monotonic() + timeout
    while True:
        found = [
            r
            for r in runner.ledger_records("incident")
            if r.get("detected_by") == detected_by
        ]
        if found or time.monotonic() >= deadline:
            return found
        time.sleep(0.1)


def run_isolated(source: str, *, cwd: Path, env: dict, timeout: float = 120):
    """Run ``source`` in a managed ``-I -S`` interpreter: no site, no user path."""
    return spawn.run(
        [sys.executable, "-I", "-S", "-c", source], cwd=cwd, env=env, timeout=timeout
    )


def reap(pgid: int) -> None:
    """This harness's own cleanup for sentinels a negative control left behind."""
    if pgid <= 1:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            return
        time.sleep(0.3)


class NestedRunner:
    def __init__(
        self,
        tmp_path: Path,
        *,
        root: Path | None = None,
        src_dir: Path | None = None,
    ) -> None:
        self.root = root if root is not None else tmp_path / "nested"
        self.root.mkdir(parents=True, exist_ok=True)
        self.src_dir = src_dir if src_dir is not None else CHECKOUT_SRC
        self.state_dir = tmp_path / "fpg-state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        # Inside this test's own tree, so the nested run's scratch is reaped with the outer
        # run and lands on whatever filesystem the outer run was configured for. MEASURED:
        # without this, three nested wrappers (`"repo": "nested"`) were published straight
        # to the platform temp directory -- `/` on this host -- by a suite whose entire
        # purpose was to keep scratch off it.
        self.scratch_root = tmp_path / "nested-scratch"
        self.pgid_file = self.root / "pgids.txt"
        self.planted: list[int] = []

    # ------------------------------------------------------------------ writing

    def write(self, name: str, source: str) -> Path:
        path = self.root / name
        path.write_text(source, encoding="utf-8")
        return path

    def ini(self, **options) -> None:
        body = "\n".join(f"{key} = {value}" for key, value in options.items())
        (self.root / "pytest.ini").write_text(f"[pytest]\n{body}\n", encoding="utf-8")

    # ------------------------------------------------------------------ running

    def env(self, **overrides) -> dict:
        env = dict(os.environ)
        env["FLEET_TESTKIT_STATE_DIR"] = str(self.state_dir)
        env[scratch.ENV_ROOT] = str(self.scratch_root)
        env["TESTKIT_PGID_FILE"] = str(self.pgid_file)
        env.pop("PYTEST_CURRENT_TEST", None)
        env.pop("PYTEST_XDIST_WORKER", None)
        env.pop("FLEET_TESTKIT_SOCKET", None)
        env.pop("FLEET_TESTKIT_RUN_ID", None)
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(self.src_dir), env.get("PYTHONPATH")))
        )
        env.update({key: str(value) for key, value in overrides.items()})
        return env

    def run(self, *args, env=None, timeout=180, kill_after=None) -> NestedResult:
        argv = [
            sys.executable,
            "-m",
            "pytest",
            # The entry-point NAME, not the module path: pytest resolves `-p` via
            # entry points first, so this registers under the same name autoload
            # would use and the two cannot double-register.
            "-p",
            "fleet_testkit",
            "-p",
            "no:host_hygiene",
            "-q",
            "-p",
            "no:cacheprovider",
            *args,
        ]
        proc = subprocess.Popen(
            argv,
            cwd=self.root,
            env=env if env is not None else self.env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            if kill_after is not None:
                # Fault injection: SIGKILL the controller mid-run. Nothing
                # in-process can respond to this — no hook, no fixture, no
                # `finally`. Only the external supervisor can.
                self._wait_for_sentinel(timeout=kill_after)
                os.kill(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate()
        pgids = self.read_pgids()
        self.planted.extend(pgids)
        return NestedResult(proc.returncode, stdout, stderr, pgids)

    def _wait_for_sentinel(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.read_pgids():
                time.sleep(0.3)  # let the payload settle past its own startup
                return
            time.sleep(0.05)
        raise AssertionError("nested suite never reported a sentinel pgid")

    def ledger_records(self, kind: str | None = None) -> list[dict]:
        """Every record the supervisor wrote for this nested run.

        Read the ledger rather than scraping terminal output: the ledger is the
        durable artefact the design relies on, and terminal text changes shape
        depending on which layer did the reaping.
        """
        directory = self.state_dir / "ledger"
        records: list[dict] = []
        for path in sorted(directory.glob("*.jsonl")) if directory.is_dir() else []:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if kind is None or record.get("kind") == kind:
                    records.append(record)
        return records

    def read_pgids(self) -> list[int]:
        try:
            raw = self.pgid_file.read_text(encoding="utf-8")
        except OSError:
            return []
        return [int(line) for line in raw.split() if line.strip().isdigit()]

    def cleanup(self) -> None:
        for pgid in self.planted:
            reap(pgid)
