"""Run the consumer's own fixture-worktree sweeper, on a trigger rather than a schedule.

WHY THIS IS A SUBPROCESS AND NOT AN IMPORT. Deregistering a scratch worktree safely needs a
judgment this package cannot make: whether the worktree's owner is still alive, and whether
the path is a checkout someone relies on. That judgment belongs to the consuming repository,
which names its sweeper in ``[tool.fleet-testkit] worktree_sweeper_argv``. Running it as a
subprocess keeps one implementation of a safety rule that is allowed to say no, and keeps a
sweeper that raises or hangs out of the supervisor's own process.

WHY THE SUPERVISOR IS THE TRIGGER. The leak being closed is a scratch worktree still
REGISTERED in a real repo after the run that made it was killed. Nothing inside that run can
clean up: ``subprocess.run(timeout=...)`` kills with SIGKILL and a pytest timeout is the
common case. The supervisor is the one process that survives it -- it runs in its own
session, so a signal aimed at the pytest process group never reaches it, and it holds the run
lease as an open socket, so the KERNEL tells it the parent is gone. That makes "the parent
exited, for any reason" an event this process observes, which is what lets the cleanup be a
trigger instead of an interval.

THE SWEEPER'S CONTRACT. The configured argv runs from the directory holding the table, with
``--repo <rootdir>`` and one ``--temp-root <dir>`` per scratch root appended. An element that
is exactly ``{python}`` is replaced by the interpreter running the tests. The sweeper prints
one JSON object on stdout (``repo``, ``temp_roots``, ``candidates``, ``swept``, ``pruned``,
``live``, ``unknown``, ``git_prune`` and a ``details`` list whose entries carry ``outcome``,
``worktree`` and ``why``) and exits 0.

NOTHING HERE RAISES INTO THE SUPERVISOR'S EXIT PATH. This runs while a run is already ending;
a sweep that cannot run must produce a RECORD saying so, never an exception that costs the
ledger its ``run_close``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

PYTHON_PLACEHOLDER = "{python}"

#: A bound, not an estimate. The sweep reads administrative entries and one owner record per
#: candidate; what this stops is the supervisor's own exit being held open by a wedged child.
TIMEOUT_SECONDS = 60.0

#: How many per-candidate reasons reach the ledger line. "swept N / skipped M with reasons"
#: needs the reasons, and an unbounded list would let one pathological run write a megabyte
#: into an append-only file.
MAX_DETAILS = 20

STATUS_OK = "ok"
STATUS_UNAVAILABLE = "unavailable"
STATUS_FAILED = "failed"


def spec_for(
    repo: Path,
    temp_roots: list[Path],
    sweeper_argv: Sequence[str] | None,
    cwd: Path | None = None,
) -> dict | None:
    """What the requester sends, or ``None`` when the consumer configures no sweeper.

    A repo without a sweeper is not a fault: most consumers never register a worktree
    anywhere. The argv is completed HERE, by the process that knows the checkout and the
    interpreter, so the supervisor runs exactly what the plugin built.
    """
    if not sweeper_argv:
        return None
    argv = [
        sys.executable if item == PYTHON_PLACEHOLDER else item for item in sweeper_argv
    ]
    argv += ["--repo", str(repo)]
    for root in temp_roots:
        argv += ["--temp-root", str(root)]
    return {
        "argv": argv,
        "cwd": str(cwd if cwd is not None else repo),
        "repo": str(repo),
        "temp_roots": [str(root) for root in temp_roots],
    }


def valid_spec(spec: object) -> bool:
    if not isinstance(spec, dict) or not spec.get("repo"):
        return False
    argv = spec.get("argv")
    return (
        isinstance(argv, list)
        and bool(argv)
        and all(isinstance(item, str) and item for item in argv)
    )


def run(spec: dict, *, timeout: float = TIMEOUT_SECONDS) -> dict:
    """Sweep once and return a record that is legible whatever happened.

    Four outcomes, and they are deliberately distinguishable: a sweep that ran and found
    nothing, a sweep that ran and deregistered something, a sweep that could not be launched,
    and a sweep that was launched and failed. A single "0 swept" for all four is an
    ambiguous zero.
    """
    argv = list(spec["argv"])
    try:
        completed = subprocess.run(  # noqa: S603 - argv from the consumer's own table, no shell
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            cwd=spec.get("cwd") or spec.get("repo"),
        )
    except FileNotFoundError as exc:
        return {
            "status": STATUS_UNAVAILABLE,
            "detail": f"cannot launch the sweeper {argv[0]!r}: {exc}",
            "repo": spec.get("repo"),
        }
    except subprocess.TimeoutExpired:
        return {
            "status": STATUS_FAILED,
            "detail": f"the sweep did not return within {timeout:.0f}s",
            "repo": spec.get("repo"),
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "status": STATUS_FAILED,
            "detail": f"{type(exc).__name__}: {exc}",
            "repo": spec.get("repo"),
        }
    if completed.returncode != 0:
        return {
            "status": STATUS_FAILED,
            "detail": (
                f"exit {completed.returncode}: "
                f"{(completed.stderr or completed.stdout).strip()[:400]}"
            ),
            "repo": spec.get("repo"),
        }
    try:
        result = json.loads(completed.stdout)
    except (json.JSONDecodeError, TypeError) as exc:
        return {
            "status": STATUS_FAILED,
            "detail": f"unparseable sweep output: {exc}",
            "repo": spec.get("repo"),
        }
    if not isinstance(result, dict):
        return {
            "status": STATUS_FAILED,
            "detail": f"the sweep printed {type(result).__name__}, not a JSON object",
            "repo": spec.get("repo"),
        }
    return summarise(result)


def summarise(result: dict) -> dict:
    """One flat record: what was examined, what went, what was skipped and WHY."""
    details = result.get("details")
    details = details if isinstance(details, list) else []
    skipped = [
        entry
        for entry in details
        if isinstance(entry, dict) and entry.get("outcome") == "KEPT"
    ]
    return {
        "status": STATUS_OK,
        "repo": result.get("repo"),
        "temp_roots": result.get("temp_roots"),
        "candidates": result.get("candidates"),
        "swept": result.get("swept"),
        "pruned": result.get("pruned"),
        "kept_live": result.get("live"),
        "kept_undecidable": result.get("unknown"),
        "git_prune": result.get("git_prune"),
        "skipped_reasons": [
            f"{entry.get('worktree')}: {entry.get('why')}"
            for entry in skipped[:MAX_DETAILS]
        ],
        "detail": (
            f"swept {result.get('swept')} pruned {result.get('pruned')} of "
            f"{result.get('candidates')} candidate(s); skipped {len(skipped)}"
        ),
    }
