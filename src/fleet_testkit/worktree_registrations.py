"""Deregister linked-worktree registrations that a test run left in a real repo.

WHY A SECOND MECHANISM EXISTS
-----------------------------
Some probes create a real linked worktree in the repo under test, on purpose, because the live
process shape is the thing being certified (a delegated tool's self-commit preflight is the measured case).
The producer's own trap tears that down on exit and on HUP/INT/TERM -- but **a trap cannot survive
SIGKILL**, and SIGKILL is precisely what a pytest timeout, an ``xdist`` worker death or a killed
run delivers. So the trap is not belt-and-braces here; it covers a different set of failures than
this sweep does, and neither covers the other's.

WHY IT KEYS ON THE PATH, NOT ON THE DIRECTORY BEING GONE
--------------------------------------------------------
``git worktree prune`` already drops registrations whose directory has disappeared. That is the
case that does *not* need help. The case that does is the one with the directory still sitting
there: an administrative entry under ``.git/worktrees/`` plus a live-looking working tree, which
``prune`` will never touch and which an editor with ``git.openRepositoryInParentFolders`` then
adopts into its Source Control view. So the only predicate here is *the registered path lies under
a fixture root* -- measured, not inferred from absence. Both states are handled by reading the
repo's administrative entries rather than walking the fixture tree, since a walk cannot see a
registration whose directory has already been deleted.

Removing the one administrative directory is deliberately surgical rather than a ``prune``: a
concurrent session's genuinely-missing worktree is not this sweep's to collect.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from . import identity

# Written by the producer INTO its scratch worktree, so a sweeper can establish liveness
# positively instead of inferring staleness from age. Age is not evidence: a probe that has been
# waiting 40 minutes on a slow delegation is indistinguishable by mtime from one killed 40 minutes
# ago, and several such runs share one host concurrently.
PROBE_OWNER_NAME = ".cx-probe-owner"

__all__ = [
    "PROBE_OWNER_NAME",
    "admin_dir_from_git_file",
    "deregister",
    "deregister_inside",
    "deregister_under",
    "git_common_dir",
    "probe_owner_liveness",
    "record_liveness",
    "registrations_under",
]


def record_liveness(record: object) -> identity.Liveness:
    """Resolve an owner record's process to ALIVE / DEAD / UNKNOWN.

    Shared by the pytest run-root records and the producer's per-worktree records so the two
    cannot drift into disagreeing about what "still running" means. UNKNOWN whenever the record
    withholds a pid or a start token: half a process reference is forgeable by a recycled pid, and
    acting on it would delete a live worktree.
    """
    if not isinstance(record, dict):
        return identity.Liveness.UNKNOWN
    pid = record.get("pid")
    if not isinstance(pid, int):
        return identity.Liveness.UNKNOWN
    token = record.get("start_token")
    boot = record.get("boot_token")
    pid_ns = record.get("pid_ns")
    return identity.liveness(
        pid,
        token if isinstance(token, str) else None,
        boot if isinstance(boot, str) else None,
        pid_ns if isinstance(pid_ns, str) else None,
    )


def probe_owner_liveness(worktree: Path) -> identity.Liveness:
    """Liveness of the process that created ``worktree``, from the record it left inside it.

    A missing or unparseable record is UNKNOWN, never DEAD. Fail-closed is the only safe direction
    here: the cost of skipping a dead worktree is a line of output, and the cost of removing a live
    one is a destroyed delegation.
    """
    try:
        raw = (worktree / PROBE_OWNER_NAME).read_text(encoding="utf-8")
    except OSError:
        return identity.Liveness.UNKNOWN
    record: dict[str, object] = {}
    for line in raw.splitlines():
        key, _, value = line.partition("=")
        value = value.strip()
        if not value:
            continue
        record[key.strip()] = (
            int(value) if key.strip() == "pid" and value.isdigit() else value
        )
    return record_liveness(record)


def read_owner_json(path: Path) -> object:
    """A pytest run root's ``owner.json``, or ``None`` when it cannot be read."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def admin_dir_from_git_file(dot_git: Path) -> Path | None:
    """The ``<common>/worktrees/<name>`` entry a linked worktree's ``.git`` FILE points at.

    This is the only route that does not need to know WHICH repo owns the worktree, and that turned
    out to matter: the repo running pytest is not necessarily the repo a probe registered into.
    Measured -- a session-scoped sweep keyed on ``config.rootpath`` left the registration in place
    and the end-to-end invariant test caught it.
    """
    try:
        if not dot_git.is_file():
            return None
        for line in dot_git.read_text(encoding="utf-8").splitlines():
            if not line.startswith("gitdir:"):
                continue
            admin = Path(line.split(":", 1)[1].strip())
            if not admin.is_absolute():
                admin = (dot_git.parent / admin).resolve()
            return admin if admin.parent.name == "worktrees" else None
    except OSError:
        return None
    return None


def git_common_dir(repo: Path) -> Path | None:
    """The directory holding ``worktrees/``, resolved for a main tree or a linked worktree.

    A linked worktree's ``.git`` is a FILE pointing at ``<common>/worktrees/<name>``, so a caller
    that assumed a directory would find no registrations at all when tests run from a worktree --
    which is the normal case in this fleet.
    """
    dot_git = repo / ".git"
    try:
        if dot_git.is_dir():
            return dot_git
    except OSError:
        return None
    admin = admin_dir_from_git_file(dot_git)
    return admin.parent.parent if admin is not None else None


def _is_under(candidate: Path, root: Path) -> bool:
    """True when ``candidate`` lies inside ``root``, as recorded or as resolved.

    Both forms are tried because a temp root reached through a symlink (``/tmp`` on macOS) records
    one spelling and resolves to another, and a mismatch here would silently under-match -- the
    direction that leaves the leak in place while reporting success.
    """
    for one, two in (
        (candidate, root),
        (Path(os.path.realpath(candidate)), Path(os.path.realpath(root))),
    ):
        try:
            if one.is_relative_to(two):
                return True
        except (OSError, ValueError):
            continue
    return False


def registrations_under(repo: Path, root: Path) -> list[tuple[Path, Path]]:
    """``(admin_dir, worktree_path)`` for every registration in ``repo`` recorded under ``root``."""
    common = git_common_dir(repo)
    if common is None:
        return []
    found: list[tuple[Path, Path]] = []
    try:
        entries = sorted((common / "worktrees").iterdir())
    except OSError:
        return []
    for admin in entries:
        try:
            recorded = (admin / "gitdir").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not recorded:
            continue
        # `gitdir` holds the worktree's own `.git` FILE, so the worktree is its parent.
        worktree = Path(recorded).parent
        if _is_under(worktree, root):
            found.append((admin, worktree))
    return found


def deregister(admin: Path) -> bool:
    """Drop ONE administrative entry. Idempotent, and safe against a concurrent sweep.

    Removing the entry directory is what ``git worktree remove`` does to deregister, and doing it
    directly is deliberately surgical: ``git worktree prune`` would also collect a concurrent
    session's genuinely-missing worktrees, which are not this sweep's to take. An already-removed
    entry reports success, so two sweeps racing each other both come out consistent.
    """
    shutil.rmtree(admin, ignore_errors=True)
    return not admin.exists()


def deregister_inside(root: Path) -> list[Path]:
    """Deregister every linked worktree whose DIRECTORY sits inside ``root``, whatever repo owns it.

    Repo-agnostic by construction, which is why it exists alongside :func:`deregister_under`: a
    probe registers into the checkout it is certifying, and that is not necessarily the repo pytest
    is running from -- keying on ``config.rootpath`` alone left a real leak in place.

    The trade is that this can only see a worktree whose directory still EXISTS, so it is the arm to
    run BEFORE deleting a tree; :func:`deregister_under` is the arm for a directory already gone.
    Together they cover both, and both key on the path rather than on absence.
    """
    deregistered: list[Path] = []
    try:
        candidates = sorted(root.rglob(".git"))
    except OSError:
        return deregistered
    for dot_git in candidates:
        admin = admin_dir_from_git_file(dot_git)
        if admin is not None and deregister(admin):
            deregistered.append(dot_git.parent)
    return deregistered


def deregister_under(repo: Path, root: Path) -> list[Path]:
    """Deregister every ``repo`` worktree recorded under ``root``; return the paths deregistered.

    The working tree itself is left alone. Whoever owns ``root`` owns its contents, and this sweep
    is called both before a caller deletes that tree and long after something else already did.
    """
    return [
        worktree
        for admin, worktree in registrations_under(repo, root)
        if deregister(admin)
    ]
