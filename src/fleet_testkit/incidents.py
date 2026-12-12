"""Incident origin, cause and scope (origin, cause, scope and expiry).

An incident used to be a host-wide fact with no author: any open record refused every
pytest run in every checkout on the machine until a human acknowledged it, and the record
could not say which checkout, branch or session had produced it, nor whether the run that
left the residue had been killed from outside or had finished and leaked. Under machine
contention that made one kill a standing outage for every session (seven
reports; measured 2026-10-08 on a shared Linux build host).

The design never asked for that. It
chose a banner plus a durable record and rejected failing the current run; its
acceptance criterion says the system shall not fail the current run. This module is what lets the gate honour
it without losing the signal:

* :func:`capture_origin` records who a run is (worktree, repository, branch, session,
  pid with start token) so a record can later be matched to the one checkout that can act.
* :func:`classify_cause` says whether the dead run was ``killed`` (no orderly finish,
  owner pid dead) or finished and ``leak``\\ed; ``unknown`` when its evidence is unreadable.
* :func:`refuses` is the origin-only refusal: refuse only in the origin, only for a leak (or an unreadable
  cause, fail-closed for the origin alone); everything else is a banner.
* :func:`expire_moot` is the moot-expiry rule's second half: a leak whose origin worktree is gone and whose
  branch is absent or merged has nobody left to act, so it is acknowledged by the system
  with the proof written into the ack. The first half, acknowledging ``killed`` incidents
  as they are written, lives with the writers (``temproot`` and ``supervisor``).

Nothing here touches the reap. Residue is still reaped unconditionally by whichever arm
finds it; this module only decides who is told, and how loudly.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path

from . import identity, ledger, settings

SCHEMA = 2
KILLED = "killed"
LEAK = "leak"
UNKNOWN = "unknown"
#: Every reaped group was a detached payload whose self-destruct deadline was still
#: provably armed: bounded by design, so not a leak, and refusing nobody.
DEADLINE_OWNED = "deadline_owned"
SYSTEM_ACTOR = "fleet-testkit"
DETACHED = "detached"

#: A path that whoever launched the run writes BEFORE it kills the run's own process group,
#: naming that group and why. The push test gate kills its pytest on a budget
#: timeout; without this the dead workers' survivors read as an unowned leak and refused the
#: next push. The file must exist before the kill, so a record written earlier keeps its cause.
KILL_NOTICE_ENV = "FLEET_TESTKIT_KILL_NOTICE"

_GIT_TIMEOUT = 10.0


def _git(args: list[str], cwd: Path) -> str | None:
    """One git read, or ``None`` for any failure. Never raises; this runs at configure."""
    # Local import: ``policy`` installs a process-creation audit hook, and this module is
    # imported by the supervisor process too, which has no policy to sanction against.
    from . import policy

    try:
        with policy.sanctioned():
            completed = subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=_GIT_TIMEOUT,
                check=False,
            )
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None
    if completed.returncode != 0:
        return None
    text = completed.stdout.strip()
    return text or None


def _session(root: Path) -> str | None:
    variable = settings.for_path(root).session_id_env
    return os.environ.get(variable) if variable else None


def capture_origin(rootpath: Path | str) -> dict:
    """Who this run is, measured now, for a record that will be read after it is dead.

    ``branch`` is ``detached`` for a detached checkout and ``None`` when git could not
    answer at all; both mean the branch arm of :func:`origin_matches` stays closed and
    only the worktree path can match. ``git_common_dir`` is the main repository's git dir,
    which outlives a reaped worktree, so :func:`is_moot` can still ask git about the branch
    after the worktree path is gone. ``session`` is the value of the one variable the
    checkout's ``session_id_env`` setting names, when both are set; never an environment dump.
    """
    root = Path(rootpath)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    if branch == "HEAD":
        branch = DETACHED
    common = _git(["rev-parse", "--git-common-dir"], root)
    if common is not None and not os.path.isabs(common):
        common = str((root / common).resolve())
    pid = os.getpid()
    token = identity.start_token(pid)
    return {
        "schema": SCHEMA,
        "worktree": str(root),
        "repo": root.name,
        "branch": branch,
        "git_common_dir": common,
        "session": _session(root),
        "host": socket.gethostname(),
        "pid": pid if token is not None else None,
        "start_token": token,
        "boot_token": identity.boot_id(),
        "captured_at": time.time(),
    }


def origin_from_owner(owner_record: object) -> dict | None:
    """The origin a run root's ``owner.json`` carries, or ``None`` for an older record."""
    if not isinstance(owner_record, dict):
        return None
    origin = owner_record.get("origin")
    return origin if isinstance(origin, dict) else None


def classify_cause(owner_record: object) -> str:
    """The cause rule, sweep arm: read the dead run's own owner record.

    ``running`` means the run never reached its own session finish -- it was killed, or
    crashed hard, before teardown could run -- so whatever was left is not evidence of a
    test defect. ``finished_fail`` means the run finished and its own residue scan already
    turned it red, so a survivor found later is a leak that outlived even that scan. A
    record that cannot be read gives ``unknown``, which :func:`refuses` treats as a leak for
    the origin only: fail-closed where it costs peers nothing.
    """
    if not isinstance(owner_record, dict):
        return UNKNOWN
    state = owner_record.get("state")
    if state == "running":
        return KILLED
    if state in ("finished_fail", "finished"):
        return LEAK
    return UNKNOWN


def kill_notice(controller_pid: int | None) -> str | None:
    """Why this run's launcher killed it, or ``None`` when it did not say so first.

    Honoured only when the notice names ``controller_pid``'s group: the gate starts pytest
    as a session leader, so its pid is the group it kills. A nested run inherits the
    variable but has a different controller, so a notice about its parent is not about it.
    """
    path = os.environ.get(KILL_NOTICE_ENV)
    if not path or controller_pid is None:
        return None
    try:
        notice = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(notice, dict) or notice.get("pgid") != controller_pid:
        return None
    reason = notice.get("reason")
    return reason if isinstance(reason, str) and reason else None


def kill_notice_claim(controller_pid: int | None) -> Path | None:
    """The file saying this run's supervisor may still read the kill notice.

    The supervisor runs in its own session and reads the notice only as it handles each
    dead lease, which on a loaded host can be after the launcher has exited and removed
    the directory holding the notice. So the supervisor holds this claim from bind until
    its last incident is written, and a launcher that killed the run waits for it to go
    before it removes the notice. Named per controller, so a nested run's supervisor,
    which inherits the variable, claims a different file.
    """
    path = os.environ.get(KILL_NOTICE_ENV)
    if not path or controller_pid is None:
        return None
    return Path(f"{path}.claim.{controller_pid}")


def _same_path(a: str, b: str) -> bool:
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except (OSError, ValueError):
        return a == b


def origin_matches(incident_origin: object, current: object) -> bool:
    """match order: worktree path first, then repository plus a real branch name."""
    if not isinstance(incident_origin, dict) or not isinstance(current, dict):
        return False
    theirs, mine = incident_origin.get("worktree"), current.get("worktree")
    if isinstance(theirs, str) and isinstance(mine, str) and _same_path(theirs, mine):
        return True
    branch = incident_origin.get("branch")
    if not isinstance(branch, str) or branch == DETACHED:
        return False
    return incident_origin.get("repo") == current.get("repo") and branch == current.get(
        "branch"
    )


def refuses(incident: dict, current: object) -> bool:
    """Whether ``current`` is the run this incident may refuse.

    A record with no origin (schema 1, or a writer that could not capture one) refuses
    nobody: it cannot name the one run that could act, so it is banner-only. A ``killed``
    record refuses nobody either -- it is normally already acknowledged by the system at
    write time, and if it is open for any reason it still describes a kill, not a defect.
    A ``deadline_owned`` record is the same: system-acknowledged at write, never a defect.
    """
    origin = incident.get("origin")
    if not isinstance(origin, dict):
        return False
    cause = incident.get("cause")
    if cause in (KILLED, DEADLINE_OWNED):
        return False
    return origin_matches(origin, current)


def system_actor(reason: str) -> dict:
    """The actor stamped on an acknowledgement nobody typed, with why."""
    return {"system": SYSTEM_ACTOR, "pid": os.getpid(), "reason": reason}


def is_moot(incident: dict) -> str | None:
    """The reason this incident has nobody left to act, or ``None`` while it does.

    Only the worktree's absence opens the question; while the origin checkout exists its
    next run is the actor and nothing here may discharge it. Once the worktree is gone,
    git is asked -- through the recorded common dir, which survives a worktree reap --
    whether the branch is absent or already contained in ``origin/main``. A branch that
    still exists unmerged keeps the record open: someone may recreate a worktree for it.
    """
    origin = incident.get("origin")
    if not isinstance(origin, dict):
        return None
    worktree = origin.get("worktree")
    if not isinstance(worktree, str) or Path(worktree).exists():
        return None
    common = origin.get("git_common_dir")
    if not isinstance(common, str) or not Path(common).exists():
        return "origin worktree and its repository are gone"
    branch = origin.get("branch")
    if not isinstance(branch, str) or branch == DETACHED:
        return "origin worktree is gone and its checkout was detached"
    common_path = Path(common)
    if (
        _git(
            [
                "--git-dir",
                common,
                "rev-parse",
                "--verify",
                "--quiet",
                f"refs/heads/{branch}",
            ],
            common_path,
        )
        is None
    ):
        return f"origin worktree is gone and branch {branch} is absent"
    merged = _git(
        [
            "--git-dir",
            common,
            "merge-base",
            "--is-ancestor",
            f"refs/heads/{branch}",
            "refs/remotes/origin/main",
        ],
        common_path,
    )
    # `--is-ancestor` prints nothing, so a successful run reads as None from `_git`; ask
    # the exit status directly instead of inferring from absent stdout.
    if merged is None and _is_ancestor(common, branch):
        return (
            f"origin worktree is gone and branch {branch} is contained in origin/main"
        )
    return None


def _is_ancestor(common: str, branch: str) -> bool:
    from . import policy

    try:
        with policy.sanctioned():
            completed = subprocess.run(
                [
                    "git",
                    "--git-dir",
                    common,
                    "merge-base",
                    "--is-ancestor",
                    f"refs/heads/{branch}",
                    "refs/remotes/origin/main",
                ],
                cwd=Path(common),
                capture_output=True,
                text=True,
                timeout=_GIT_TIMEOUT,
                check=False,
            )
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return False
    return completed.returncode == 0


def expire_moot(incidents: list[dict], directory: Path | None = None) -> list[dict]:
    """Acknowledge every moot incident with its proof; return the ones still live."""
    remaining: list[dict] = []
    for incident in incidents:
        reason = is_moot(incident)
        if reason is None:
            remaining.append(incident)
            continue
        try:
            ledger.acknowledge([incident], directory, actor=system_actor(reason))
        except ledger.LedgerUnwritable:
            remaining.append(incident)
    return remaining


def banner(incident: dict) -> str:
    """One line for a run that is NOT this incident's origin: informative, never a refusal."""
    origin = incident.get("origin") if isinstance(incident.get("origin"), dict) else {}
    parts = [
        f"FLEET-TESTKIT: open incident run_id={incident.get('run_id')}",
        f"cause={incident.get('cause') or UNKNOWN}",
        f"origin={origin.get('worktree') or 'unknown'}",
    ]
    if origin.get("branch"):
        parts.append(f"branch={origin['branch']}")
    if origin.get("session"):
        parts.append(f"session={origin['session']}")
    owners = ledger.incident_owners(incident)
    parts.append(f"owners={', '.join(owners) or 'unknown'}")
    parts.append(
        "-- not this run's to clear: its origin's next run is refused until acknowledged"
    )
    return " ".join(parts)
