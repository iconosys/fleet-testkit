"""Atomically published pytest temporary-root ownership records."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
import uuid
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from . import (
    identity,
    incidents,
    ledger,
    residue,
    scratch,
    settings,
    supervisor,
    worktree_registrations,
)

_WRAPPER_ATTR = "_fleet_testkit_temproot_wrapper"
_BASETEMP_ATTR = "_fleet_testkit_temproot_basetemp"
_ORIGIN_ATTR = "_fleet_testkit_temproot_origin"
_OWNER_NAME = "owner.json"
_LEASE_ATTR = "_fleet_testkit_temproot_lease"
_SIGNAL_HANDLERS_ATTR = "_fleet_testkit_temproot_signal_handlers"
_SOCKET_DIRS_ATTR = "_fleet_testkit_temproot_socket_dirs"
_RUN_TOKEN_LENGTH = 12
UNIX_SOCKET_PATH_MAX = 103
DEFAULT_SOCKET_NAME_BUDGET = 28
SOCKET_FAMILY = "ftk-s"

#: How many provably-dead run roots to keep for diagnosis. Before this existed the
#: rule was "delete on a green run, keep forever otherwise", and this repo's suite
#: has known-red tests -- so every run retained its whole tree. Measured 2026-09-28:
#: 71 roots, 38.5 GB, the largest single consumer on a 97 GB volume that had reached
#: 95%. Retention has to be bounded by *count*, not by the run's colour.
DEFAULT_RETAINED_DEAD_ROOTS = 3
_RETENTION_INI = "testkit_scratch_retention_runs"
_SESSION_PREFIXES_INI = "testkit_scratch_session_prefixes"


def _fsync_directory(path: Path) -> None:
    """Persist a directory entry; unsupported platforms deliberately no-op."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _owner_record(repo: str, origin: dict | None = None) -> dict[str, object]:
    """The ownership proof a collector reads before it may delete this run's tree.

    Schema 2 (G91). Schema 1 hardcoded ``/proc`` in a third copy of this package's own
    start-identity ladder, so on macOS every field of the proof came out ``None`` and
    the record said only "some host once ran something here" -- which is what let a
    collector fall through to a different proof entirely. :mod:`fleet_testkit.identity`
    is that ladder, already portable, and this is now its caller rather than its rival.

    No dual-path shim for schema 1: an unrecognised schema already reads as unknown to
    every collector, which is the safe direction, and pre-v1 this repo does not carry
    compatibility branches.

    ``origin`` is :func:`fleet_testkit.incidents.capture_origin`'s answer
    to "which checkout, branch and session is this run": the sweep that finds this root
    abandoned copies it onto the incident it writes, so the record can name the one run
    that may be refused on it -- without the dead run being there to say.
    """
    pid = os.getpid()
    token = identity.start_token(pid)
    return {
        "schema": 2,
        "host": socket.gethostname(),
        # A pid with no start token is worse than no pid at all -- it invites a reader
        # to act on a number that a recycled pid forges for free. Withhold both or
        # neither.
        "pid": pid if token is not None else None,
        "start_token": token,
        # Always a string, "unknown" at worst, so a reader can tell "before a reboot"
        # from "cannot say" without a second sentinel.
        "boot_token": identity.boot_id(),
        # The namespace the pid above is numbered in; a reader in another one cannot
        # judge it.
        "pid_ns": identity.pid_namespace(),
        "created_at": time.time(),
        "repo": repo,
        "state": "running",
        "origin": origin,
    }


def _write_owner(path: Path, record: dict[str, object]) -> None:
    """Replace an owner record only after its complete contents reached disk."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _managed_parent(config: pytest.Config) -> Path:
    return scratch.scratch_root() / settings.for_config(config).managed_family


def _sweepable_parents(family: str) -> list[Path]:
    """Every managed family a run must sweep: the configured base AND the old one.

    Sweeping only this run's own parent is the tempting shape and it is the uv-cache
    defect (see :mod:`fleet_testkit.scratch`): the moment a machine relocates its scratch
    root, every dead root still sitting at the platform temp dir stops being swept by the
    one collector that provably fires on this host -- a pytest session -- and becomes
    residue no tool is looking at.
    """
    return [base / family for base in scratch.scratch_roots()]


def _session_prefixes(config: pytest.Config) -> list[str]:
    getini = getattr(config, "getini", None)
    if getini is None:
        return []
    try:
        configured = getini(_SESSION_PREFIXES_INI)
    except (ValueError, KeyError, AttributeError):
        return []
    if not isinstance(configured, (list, tuple)):
        return []
    return [prefix for prefix in configured if isinstance(prefix, str) and prefix]


def _session_sibling_parents(config: pytest.Config) -> list[Path]:
    """The managed families of every per-session temp dir beside this run's own.

    A session-scoped ``TMPDIR`` such as ``/tmp/<tool>-session-<id>`` holds its own family, and a
    run sweeps only its own ``TMPDIR``, so a family was swept only by later runs from that
    same session. Measured on a Linux workstation: four dead roots, one of 272,424 entries,
    kept in one session's family while every other session's runs swept elsewhere. Each
    root is still judged by its own owner record, so a live peer's root is never touched.
    """
    found: list[Path] = []
    family = settings.for_config(config).managed_family
    uid = os.getuid() if hasattr(os, "getuid") else None
    for prefix in _session_prefixes(config):
        for base in scratch.scratch_roots():
            container = base.parent if base.name.startswith(prefix) else base
            candidates = [container / family]
            try:
                candidates.extend(
                    session / family for session in sorted(container.glob(f"{prefix}*"))
                )
            except OSError:
                continue
            for family in candidates:
                try:
                    if not family.is_dir() or (
                        uid is not None and family.stat().st_uid != uid
                    ):
                        continue
                except OSError:
                    continue
                if family not in found:
                    found.append(family)
    return found


def _publish_wrapper(config: pytest.Config) -> tuple[Path, Path]:
    """Publish one complete run wrapper and return it plus its absent pytest child."""
    parent = _managed_parent(config)
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:_RUN_TOKEN_LENGTH]
    staging = parent / f".run-{token}.staging"
    wrapper = parent / f"run-{token}"
    staging.mkdir(mode=0o700)
    lease = None
    try:
        # Never replace or reacquire this file after publication. An unlocked lease
        # then proves the publishing run ended, even across PID namespaces.
        _write_owner(
            staging / "run.lease",
            {"schema": 1, "host": socket.gethostname(), "run": wrapper.name},
        )
        lease = (staging / "run.lease").open("r+b")
        if not ledger.try_lock_exclusive(lease.fileno()):
            raise OSError("could not acquire the unpublished run lease")
        origin = incidents.capture_origin(config.rootpath)
        setattr(config, _ORIGIN_ATTR, origin)
        _write_owner(staging / _OWNER_NAME, _owner_record(config.rootpath.name, origin))
        _fsync_directory(staging)
        os.replace(staging, wrapper)
        _fsync_directory(parent)
    except Exception:
        if lease is not None:
            lease.close()
        shutil.rmtree(staging, ignore_errors=True)
        raise
    setattr(config, _LEASE_ATTR, lease)
    return wrapper, wrapper / "pytest"


def pytest_unconfigure(config: pytest.Config) -> None:
    """Release the run lease after all session-finish hooks, including failed runs."""
    handlers = getattr(config, _SIGNAL_HANDLERS_ATTR, None)
    if handlers is not None and threading.current_thread() is threading.main_thread():
        delattr(config, _SIGNAL_HANDLERS_ATTR)
        for signum, (previous, installed) in handlers.items():
            if signal.getsignal(signum) is installed:
                signal.signal(signum, previous)
    lease = getattr(config, _LEASE_ATTR, None)
    if lease is not None:
        lease.close()
        delattr(config, _LEASE_ATTR)


def _cleanup_own_socket_dirs(config: pytest.Config) -> None:
    dirs = getattr(config, _SOCKET_DIRS_ATTR, None)
    if not isinstance(dirs, set):
        return
    for path in list(dirs):
        shutil.rmtree(path, ignore_errors=True)
        dirs.discard(path)


def _remove_wrapper(config: pytest.Config, wrapper: Path) -> None:
    # Windows cannot remove a tree while its lease file is open.
    pytest_unconfigure(config)
    _cleanup_own_socket_dirs(config)
    shutil.rmtree(wrapper, ignore_errors=True)


def _install_signal_cleanup(config: pytest.Config, wrapper: Path) -> None:
    """Extend normal cleanup to catchable termination, then retain its disposition."""
    if threading.current_thread() is not threading.main_thread():
        return
    owner_pid = os.getpid()
    owner_token = identity.start_token(owner_pid)

    def cleanup(signum, _frame):
        try:
            # A fork inherits handlers and config, but never inherits ownership. Read
            # back the record too: a replaced/foreign root is not ours to remove.
            record = worktree_registrations.read_owner_json(wrapper / _OWNER_NAME)
            if (
                os.getpid() == owner_pid
                and owner_token is not None
                and isinstance(record, dict)
                and record.get("pid") == owner_pid
                and record.get("start_token") == owner_token
            ):
                _deregister_own_worktrees(config, wrapper)
                _remove_wrapper(config, wrapper)
        finally:
            # Also restore in a fork or when ownership could not be proved. Re-delivery
            # must never recurse into this handler, even if cleanup failed.
            pytest_unconfigure(config)
            signal.raise_signal(signum)

    handlers = {}
    setattr(config, _SIGNAL_HANDLERS_ATTR, handlers)
    for signum in (signal.SIGTERM, signal.SIGINT):
        previous = signal.getsignal(signum)
        if previous == signal.SIG_IGN:
            continue
        handlers[signum] = (previous, cleanup)
        signal.signal(signum, cleanup)


def managed_basetemp(config: pytest.Config) -> Path | None:
    """The managed pytest child, used by consumers' report headers."""
    value = getattr(config, _BASETEMP_ATTR, None)
    return value if isinstance(value, Path) else None


def _run_root_is_dead(root: Path) -> bool:
    """Whether the pytest run that owns ``root`` is provably over.

    Only a DEAD verdict from :mod:`fleet_testkit.identity` counts, and a root carrying no owner
    record at all is left alone rather than judged. That exclusion is deliberate: the sibling
    legacy-liveness predicate in a consumer's reaper is unsatisfiable in
    practice (any single ``OSError`` anywhere in ``/proc`` returns UNKNOWN, so it
    reclaims nothing), and reproducing it here would make this sweep equally vacuous.
    """
    record = worktree_registrations.read_owner_json(root / _OWNER_NAME)
    return worktree_registrations.record_liveness(record) is identity.Liveness.DEAD


def _deregister_own_worktrees(config: pytest.Config, wrapper: Path) -> None:
    """Drop registrations this run left behind, in WHATEVER repo they were made.

    Two arms, because one cannot cover the other. The walk is repo-agnostic and is the load-bearing
    one: a probe registers into the checkout it is certifying, which is not necessarily the repo
    pytest is running from -- keying on ``config.rootpath`` alone left a real leak in place, caught
    by the end-to-end invariant test. The repo scan then catches a registration whose directory was
    already deleted mid-session, which the walk cannot see.

    Never fatal to a test session: hygiene must not turn a green run red.
    """
    try:
        worktree_registrations.deregister_inside(wrapper)
    except Exception:  # noqa: BLE001
        pass
    try:
        worktree_registrations.deregister_under(Path(config.rootpath), wrapper)
    except Exception:  # noqa: BLE001
        pass


def _retained_dead_roots(config: pytest.Config) -> int:
    """The retention limit, defaulting whenever the config cannot answer.

    ``AttributeError`` is in the net deliberately, and not only for the sake of the
    fakes in this package's own suite: :mod:`fleet_testkit.temproot` is a standalone
    plugin, so there is no guarantee its ``pytest_addoption`` ran before a caller
    reaches here, and a config object that cannot answer must yield the default
    rather than take a green run down from a hygiene path.
    """
    getini = getattr(config, "getini", None)
    if getini is None:
        return DEFAULT_RETAINED_DEAD_ROOTS
    try:
        configured = int(getini(_RETENTION_INI))
    except (ValueError, KeyError, AttributeError):
        return DEFAULT_RETAINED_DEAD_ROOTS
    return max(0, configured)


#: How far above a scanned root the owning run root may sit. An xdist worker's scratch is
#: ``run-<token>/pytest/popen-gwN`` (two levels); anything deeper is not this package's.
_OWNER_SEARCH_DEPTH = 3

#: Attribution verdicts a residue group can carry.
ATTRIBUTED_MANAGED = "managed"
ATTRIBUTED_UNMANAGED = "unmanaged"
ATTRIBUTED_UNKNOWN = "unknown"
#: The ledger was read but nothing in it can be compared with this group: its digest is
#: over the exec basename (a backend with no argv rung) and no spawn record carries its
#: process identity. Not ``unmanaged``, which would claim the search came up empty.
ATTRIBUTED_UNATTRIBUTABLE = "unattributable"
_UNATTRIBUTABLE_REASON = (
    "this host's process table offers no argv, so the group's command digest is over its "
    "exec basename and cannot be compared with the ledger's argv digests; no spawn record "
    "carries its pid and start token"
)


def _owner_for(root: Path) -> tuple[Path, dict] | None:
    """The run root that owns ``root`` and its owner record, or ``None``.

    ``root`` may be the run root itself (the sweep, a controller's own scan) or a
    directory under it (an xdist worker's ``popen-gwN``). Every rung of the scanned-root
    ladder that is NOT under a managed run root -- an explicit ``--basetemp``, pytest's
    default family -- has no owner and yields ``None``, which is the honest answer: no
    record says which run that tree belonged to.
    """
    candidate = root
    for _ in range(_OWNER_SEARCH_DEPTH + 1):
        record = worktree_registrations.read_owner_json(candidate / _OWNER_NAME)
        if isinstance(record, dict) and candidate.name.startswith("run-"):
            return candidate, record
        if candidate.parent == candidate:
            break
        candidate = candidate.parent
    return None


def _residue_ledger_id(root: Path, worker_id: str | None = None) -> str:
    """Name the residue ledger per RUN, not per directory basename.

    Before this the ledger was ``residue-<root.name>``, and for an xdist worker's scratch
    that basename is ``popen-gw5`` -- shared by every xdist run on the host, so unrelated
    runs appended to one file and neither attribution nor expiry could tell them apart.
    The token comes from the owning run root's name; the worker id, when
    there is one, keeps a controller's own scan and a worker's apart. A scanned tree with
    no owning run root falls back to its own basename, which is all it has.
    """
    owner = _owner_for(root)
    token = owner[0].name if owner is not None else root.name
    return f"residue-{token}" + (f"-{worker_id}" if worker_id else "")


def record_ledger_run(
    config: pytest.Config, run_id: str, current: dict | None = None
) -> None:
    """Write the supervisor's run id into this run's owner record.

    The sweep that later finds this root abandoned has the root and nothing else: the
    supervisor's ledger -- where the ``spawn`` and ``violation`` records that can name the
    leaking test live -- is keyed by a run id this directory's name does not carry. This
    is the join key. Called from the plugin at session start, which is
    the first moment both the wrapper (temproot's configure) and the run id (the plugin's
    configure) are known whichever plugin configured first.

    ``current`` is a fresh :func:`_owner_record` taken by THIS process at session start.
    When the publish-time record withheld its pid and start token, this rewrite completes
    them from it. The start-token probe is a deadlined ``ps`` on hosts without
    procfs; measured in a loaded full-suite run on macOS, it ran out its 10 s deadline at
    configure and answered at session start 53 s later. Without the completion the record
    stayed UNKNOWN for the life of the root, so every collector, the supervisor's own
    worktree sweep included, correctly refused to reclaim anything the run left behind.
    Only a missing identity is filled, and only as the pair: a recorded token is never
    replaced.
    """
    wrapper = getattr(config, _WRAPPER_ATTR, None)
    if not isinstance(wrapper, Path):
        return
    owner = wrapper / _OWNER_NAME
    try:
        record = json.loads(owner.read_text(encoding="utf-8"))
        record["ledger_run_id"] = run_id
        if (
            record.get("start_token") is None
            and current is not None
            and current.get("pid") == os.getpid()
            and current.get("start_token") is not None
        ):
            record["pid"] = current["pid"]
            record["start_token"] = current["start_token"]
        _write_owner(owner, record)
    except (OSError, ValueError, TypeError):
        return


def _attribute_groups(groups: list[dict], owner: dict | None) -> list[dict]:
    """Name the test behind each reaped group from the owning run's own ledger.

    Four verdicts, and the differences among the last three are load-bearing:

    * ``managed`` -- the group's ``cmd_digest`` matches a ``spawn`` record, so the
      supervisor created it for ``nodeid`` and it outlived every reap the supervisor
      could perform (a run killed mid-spawn, or a payload that re-parented).
    * ``unmanaged`` -- no spawn record. If a ``violation`` record matches, the raw spawn
      was seen by the audit hook and the group is attributed to that record's file,
      line and nodeid; otherwise it is attributed to nothing, nodeid ``None``.
    * ``unknown`` -- the owner record names no ledger (a root published before this
      field existed, or a run the plugin never joined), or the run's spawn log was
      compacted or filtered and the remaining records do not name this group.

    * ``unattributable`` -- the ledger was read, but the group carries no key that can be
      compared with it (below). Said explicitly, with ``attribution_reason``.

    Two joins, tried in this order:

    * PROCESS IDENTITY. A ``spawn`` record carries the spawned pid and its start token, and
      the reaper records both for the group's first member, so equality of the pair names
      the very process the supervisor started. A recycled pid fails the token. Exact on
      every backend, and the only join a no-argv backend has.
    * DIGEST EQUALITY, only when the group's digest is over argv. The supervisor and the
      audit hook digest the argv they were handed; the reaper digests the live process's
      own command line; the two agree exactly when the process is the one that was
      spawned, and disagree for a grandchild, which is then attributed to nothing rather
      than to the wrong test.

    WHY A COMM DIGEST NEVER JOINS (decided by the implementing agent under
    the project's decision procedure; fleet-testkit internal and reversible). On Darwin the reaper's
    digest covers ``p_comm`` -- ``sh``, ``sleep`` -- because argv is barred there
    (:mod:`fleet_testkit.residue`). Options weighed: (a) a cwd join against a cwd the
    audit hook records -- rejected, a process can ``chdir`` into another test's directory
    and session-scoped directories are shared, so it can name the wrong test; (b) pgid plus
    start time -- adopted as the identity join above, but the audit hook fires BEFORE the
    process exists, so a raw spawn's violation record can never carry one; (c) keep joining
    the basename digest -- rejected, it matches only by collision (a recorded argv of one
    token equal to the basename) and so can only ever misattribute. A raw spawn on Darwin is
    therefore ``unattributable``: misattribution is worse than no attribution.
    """
    run_id = (owner or {}).get("ledger_run_id")
    if not isinstance(run_id, str) or not run_id:
        return [
            dict(group, nodeid=None, attribution=ATTRIBUTED_UNKNOWN) for group in groups
        ]
    book = ledger.Ledger(run_id)
    records, _quarantined = book.read()
    missing_reason = None
    if not book.spawn_path.exists() and any(
        record.get("kind") == "run_close"
        and isinstance(record.get("spawns"), int)
        and record["spawns"] > 0
        for record in records
    ):
        kept = book.directory / f"{run_id}.spawns.kept.ndjson"
        missing_reason = (
            "spawn log filtered" if kept.exists() else "spawn log compacted"
        )
    spawned: dict[str, dict] = {}
    violated: dict[str, dict] = {}
    by_identity: dict[tuple[int, str], dict] = {}
    for record in records:
        if record.get("kind") == "spawn":
            pid, token = record.get("pid"), record.get("start_token")
            if isinstance(pid, int) and isinstance(token, str) and token:
                by_identity.setdefault((pid, token), record)
        digest = record.get("cmd_digest")
        if not isinstance(digest, str):
            continue
        if record.get("kind") == "spawn":
            spawned.setdefault(digest, record)
        elif record.get("kind") == "violation":
            violated.setdefault(digest, record)
    attributed = []
    for group in groups:
        digest = group.get("cmd_digest")
        identity_hit = by_identity.get((group.get("pid"), group.get("start_token")))
        if identity_hit is not None:
            attributed.append(
                dict(
                    group,
                    nodeid=identity_hit.get("nodeid"),
                    attribution=ATTRIBUTED_MANAGED,
                )
            )
        elif group.get("cmd_digest_of") != residue.DIGEST_OF_ARGV:
            attributed.append(
                dict(
                    group,
                    nodeid=None,
                    attribution=(
                        ATTRIBUTED_UNKNOWN
                        if missing_reason
                        else ATTRIBUTED_UNATTRIBUTABLE
                    ),
                    attribution_reason=missing_reason or _UNATTRIBUTABLE_REASON,
                )
            )
        elif digest in spawned:
            attributed.append(
                dict(
                    group,
                    nodeid=spawned[digest].get("nodeid"),
                    attribution=ATTRIBUTED_MANAGED,
                )
            )
        elif digest in violated:
            hit = violated[digest]
            attributed.append(
                dict(
                    group,
                    nodeid=hit.get("nodeid"),
                    file=hit.get("file"),
                    line=hit.get("line"),
                    attribution=ATTRIBUTED_UNMANAGED,
                )
            )
        elif missing_reason:
            attributed.append(
                dict(
                    group,
                    nodeid=None,
                    attribution=ATTRIBUTED_UNKNOWN,
                    attribution_reason=missing_reason,
                )
            )
        else:
            attributed.append(
                dict(group, nodeid=None, attribution=ATTRIBUTED_UNMANAGED)
            )
    return attributed


def _record_residue_incident(
    root: Path,
    outcomes: list[residue.ReapOutcome],
    *,
    cause: str,
    origin: dict | None,
    owner: dict | None = None,
    worker_id: str | None = None,
) -> None:
    """Make a reaped leak durable, and route it to the one run that can act on it.

    The run that left the residue is, in the case the sweep arm exists for, already dead
    and cannot report anything. The record carries two things that decide who is told
    (origin, cause, scope and expiry):

    ``cause``. ``killed`` means the dead run never reached its own session finish -- a
    timeout, a coordinator's kill, the OOM killer, a contention episode -- so the survivor
    is not evidence of a test defect; the record is written for the ledger and
    acknowledged by the system in the same breath, with the reason, so it refuses nobody.
    ``leak`` means the run finished and the process outlived even its own residue scan,
    which IS a defect in that checkout's tests, so the record stays open until a human
    acknowledges it. ``unknown`` is read as a leak for the origin alone.

    ``origin``. Copied from the dead root's ``owner.json``: worktree, repository, branch,
    session. The gate refuses only a later run whose origin matches, and prints one banner
    line to everyone else. The ledger itself is still host-wide -- a leaked process holds
    a pid and a cwd whatever worktree spawned it -- but the REFUSAL is not, which is what
    the design's banner-not-failure decision and its acceptance criterion asked for and the first cut of this
    gate did not deliver (every run on the host exited 4 while any record was open).

    WHICH TEST leaked is answered by :func:`_attribute_groups` from the owning run's own
    ledger: each group carries a ``nodeid`` where the join
    succeeded and an ``attribution`` verdict either way. The ledger is named per run and
    worker, never per directory basename.

    A DEADLINE-OWNED GROUP IS NOT A LEAK YET. Each group carries ``deadline``
    -- the timer pid, its deadline and an ``armed`` verdict -- when it sits in a
    :mod:`fleet_testkit.detached` payload directory. Unless the run was ``killed`` (whose
    meaning is unchanged), groups whose timer is provably still armed are split into their
    own ``deadline_owned`` incident, acknowledged by the system like ``killed``: the payload
    was abandoned by design and its deadline had not yet passed. Every group whose timer
    cannot be proved armed keeps ``cause`` and so stays a leak naming its test.
    """
    try:
        groups = _attribute_groups([outcome.as_record() for outcome in outcomes], owner)
    except ledger.LedgerUnwritable:
        return
    for group, outcome in zip(groups, outcomes, strict=True):
        deadline = residue.deadline_owner(outcome.cwd)
        if deadline is not None:
            group["deadline"] = deadline
    owned = [group for group in groups if group.get("deadline", {}).get("armed")]
    if cause == incidents.KILLED or not owned:
        buckets = [(cause, groups)]
    else:
        rest = [group for group in groups if not group.get("deadline", {}).get("armed")]
        buckets = [(cause, rest), (incidents.DEADLINE_OWNED, owned)]
    for bucket_cause, bucket in buckets:
        if bucket:
            _append_residue_incident(
                root, bucket, cause=bucket_cause, origin=origin, worker_id=worker_id
            )


_SYSTEM_ACKS = {
    incidents.KILLED: "externally killed run; residue reaped by the next run's sweep",
    incidents.DEADLINE_OWNED: (
        "detached payload abandoned by design; its self-destruct deadline was still armed"
    ),
}


def _append_residue_incident(
    root: Path,
    groups: list[dict],
    *,
    cause: str,
    origin: dict | None,
    worker_id: str | None,
) -> None:
    try:
        book = ledger.Ledger(_residue_ledger_id(root, worker_id))
        if not book.path.exists():
            book.append("run_root", path=str(root.absolute()))
        record = book.append(
            "incident",
            incident_id=uuid.uuid4().hex,
            detected_by="scratch_residue_sweep",
            groups=groups,
            acknowledged=False,
            cause=cause,
            origin=origin,
        )
        if cause in _SYSTEM_ACKS:
            book.append(
                "incident_ack",
                incident_id=record["incident_id"],
                actor=incidents.system_actor(_SYSTEM_ACKS[cause]),
            )
    except ledger.LedgerUnwritable:
        return
    where = (origin or {}).get("worktree") or "an unknown checkout"
    if cause == incidents.KILLED:
        tail = (
            "The run was killed before its own teardown; recorded and acknowledged by the "
            "system, no action needed."
        )
    elif cause == incidents.DEADLINE_OWNED:
        tail = (
            "Each was a detached payload whose self-destruct deadline was still armed; "
            "recorded and acknowledged by the system, no action needed."
        )
    else:
        tail = "That checkout's next pytest run is refused until acknowledged."
    what = "" if cause == incidents.DEADLINE_OWNED else "leaked "
    print(
        f"FLEET-TESTKIT: reaped {len(groups)} {what}process group(s) under abandoned "
        f"run root {root.name} (cause={cause}, origin={where}). " + tail,
        file=sys.__stderr__,
        flush=True,
    )


def _sweep_abandoned_roots(config: pytest.Config, own_wrapper: Path) -> None:
    """Reclaim managed run roots whose owning run is gone: processes, then the tree.

    This is the SIGKILL arm, and it is the only automatic one: this host has no working systemd
    user manager, so a consumer's reaper script runs only when someone runs it by hand.
    Every pytest session is therefore the trigger, which is the one schedule that
    provably fires here.

    Order is fixed and not interchangeable. A process is reaped BEFORE its tree is
    deleted, because deleting first is precisely how the measured leak became
    undiagnosable: the survivor held a deleted cwd for 40 hours, so the only
    remaining link between the process and the test that started it was the path
    this sweep selects on. Deleting the tree first would destroy the evidence and
    leave the process.
    """
    # This run's OWN parent first and unconditionally. The ladder is re-resolved here, and
    # a configuration that changed since `pytest_configure` -- or a caller that redirected
    # the allocator -- would otherwise leave the one directory this run is certainly
    # answerable for out of its own sweep.
    parents = [own_wrapper.parent]
    for candidate in (
        *_sweepable_parents(settings.for_config(config).managed_family),
        *_session_sibling_parents(config),
    ):
        if candidate not in parents:
            parents.append(candidate)
    roots: list[Path] = []
    for parent in parents:
        try:
            roots.extend(sorted(parent.glob("run-*")))
        except OSError:
            continue
    dead = [root for root in roots if root != own_wrapper and _run_root_is_dead(root)]
    reclaimable = []
    for root in dead:
        try:
            worktree_registrations.deregister_inside(root)
            worktree_registrations.deregister_under(Path(config.rootpath), root)
        except Exception:  # noqa: BLE001 - see _deregister_own_worktrees
            continue
        if supervisor.disabled(supervisor.DISABLE_RESIDUE_SCAN):
            reclaimable.append(root)
            continue
        outcomes = _reap_dead_root_once(root)
        if outcomes is None:
            continue
        # The deletion is GATED on the reap, not merely sequenced after it. A root
        # deleted while a process still sits in it reproduces the exact state that
        # made the original leak undiagnosable -- a live survivor holding a deleted
        # cwd, with the only link to its owning test destroyed.
        if all(outcome.died for outcome in outcomes):
            reclaimable.append(root)
    keep = _retained_dead_roots(config)
    ordered = sorted(reclaimable, key=_root_age_key, reverse=True)
    for root in ordered[keep:] if keep else ordered:
        shutil.rmtree(root, ignore_errors=True)
    _sweep_abandoned_socket_dirs()


def _socket_fallback_root() -> Path:
    if os.name != "nt":
        posix_tmp = Path("/tmp")
        if posix_tmp.is_dir():
            return posix_tmp / SOCKET_FAMILY
    return Path(tempfile.gettempdir()) / SOCKET_FAMILY


def _fits_socket_budget(directory: Path, reserve_bytes: int) -> bool:
    return len(os.fsencode(str(directory))) + 1 + reserve_bytes <= UNIX_SOCKET_PATH_MAX


def _resolve_wrapper(
    config: pytest.Config | None, base_root: Path | None
) -> Path | None:
    if config is not None:
        wrapper = getattr(config, _WRAPPER_ATTR, None)
        if isinstance(wrapper, Path):
            return wrapper
        basetemp = getattr(getattr(config, "option", None), "basetemp", None)
        if basetemp:
            owned = _owner_for(Path(basetemp))
            if owned is not None:
                return owned[0]
    if base_root is not None:
        owned = _owner_for(base_root)
        if owned is not None:
            return owned[0]
    return None


def _sweep_abandoned_socket_dirs() -> None:
    root = _socket_fallback_root()
    try:
        candidates = sorted(root.iterdir()) if root.is_dir() else []
    except OSError:
        return
    for entry in candidates:
        if not entry.is_dir() or entry.is_symlink() or entry.name.startswith("."):
            continue
        if _run_root_is_dead(entry):
            shutil.rmtree(entry, ignore_errors=True)


def allocate_socket_dir(
    config: pytest.Config | None = None,
    *,
    base_root: Path | None = None,
    reserve_bytes: int = DEFAULT_SOCKET_NAME_BUDGET,
    fallback_root: Path | None = None,
) -> Path:
    """Allocate a short, owner-tracked directory safe for AF_UNIX sockets."""
    wrapper = _resolve_wrapper(config, base_root)
    token = uuid.uuid4().hex[:8]
    if wrapper is not None:
        candidate = wrapper / "s" / token
        if _fits_socket_budget(candidate, reserve_bytes):
            candidate.mkdir(mode=0o700, parents=True, exist_ok=True)
            return candidate
    parent = fallback_root if fallback_root is not None else _socket_fallback_root()
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging = parent / f".s-{token}.staging"
    target = parent / token
    if not _fits_socket_budget(target, reserve_bytes):
        raise ValueError(
            f"short socket directory {target} leaves fewer than {reserve_bytes} bytes "
            f"within the {UNIX_SOCKET_PATH_MAX}-byte AF_UNIX sun_path budget"
        )
    rootpath = getattr(config, "rootpath", None)
    repo = rootpath.name if isinstance(rootpath, Path) else "unknown"
    origin = getattr(config, _ORIGIN_ATTR, None) if config is not None else None
    if origin is None and isinstance(rootpath, Path):
        origin = incidents.capture_origin(rootpath)
    staging.mkdir(mode=0o700)
    try:
        _write_owner(staging / _OWNER_NAME, _owner_record(repo, origin))
        _fsync_directory(staging)
        os.replace(staging, target)
        _fsync_directory(parent)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if config is not None:
        tracked = getattr(config, _SOCKET_DIRS_ATTR, None)
        if not isinstance(tracked, set):
            tracked = set()
            setattr(config, _SOCKET_DIRS_ATTR, tracked)
        tracked.add(target)
    return target


@contextmanager
def short_socket_dir(
    config: pytest.Config | None = None,
    *,
    base_root: Path | None = None,
    reserve_bytes: int = DEFAULT_SOCKET_NAME_BUDGET,
    fallback_root: Path | None = None,
) -> Iterator[Path]:
    """Yield a short, owner-tracked directory safe for Unix-domain sockets."""
    sock_dir = allocate_socket_dir(
        config,
        base_root=base_root,
        reserve_bytes=reserve_bytes,
        fallback_root=fallback_root,
    )
    try:
        yield sock_dir
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
        if config is not None:
            tracked = getattr(config, _SOCKET_DIRS_ATTR, None)
            if isinstance(tracked, set):
                tracked.discard(sock_dir)


@pytest.fixture
def fleet_socket_dir(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Path]:
    """Provide a short, owner-tracked directory within the OS AF_UNIX sun_path budget."""
    with short_socket_dir(request.config, base_root=tmp_path) as sock_dir:
        yield sock_dir


def _reap_dead_root_once(root: Path) -> list[residue.ReapOutcome] | None:
    """Reap ``root`` and record its incident, unless another sweeper is already doing so.

    Every pytest session sweeps every dead root, so sessions starting together used to reap
    the same survivors concurrently and each record its own incident: measured on
    a shared Linux build host, one dead root produced two ``killed`` incidents 10 ms apart for the same
    pgid, one with ``signals=["SIGTERM"]`` and one with ``signals=[]`` because the first
    sweeper's SIGTERM had already landed. One escalation, two records.

    The root's ``owner.json`` is locked for the reap and the record, non-blocking, and a
    sweeper that cannot take the lock skips the root for this run (``None``): the holder is
    reaping it, and a sweeper that takes the lock afterwards finds its survivors already
    dead and records nothing. The lock is on the owner record rather than a new file so the
    root's mtime -- the retention order -- is not touched. A root whose owner record cannot
    be opened is skipped too: it was judged dead from that record a moment ago, so it is
    being removed under this sweep, and the next run judges it again.
    """
    owner_path = root / _OWNER_NAME
    try:
        fd = os.open(owner_path, os.O_RDONLY)
    except OSError:
        return None
    try:
        if not ledger.try_lock_exclusive(fd):
            return None
        outcomes = residue.find_and_reap(root)
        if outcomes:
            owner = worktree_registrations.read_owner_json(owner_path)
            _record_residue_incident(
                root,
                outcomes,
                cause=incidents.classify_cause(owner),
                origin=incidents.origin_from_owner(owner),
                owner=owner if isinstance(owner, dict) else None,
            )
        return outcomes
    finally:
        os.close(fd)


def _root_age_key(root: Path) -> float:
    try:
        return root.stat().st_mtime
    except OSError:
        return 0.0


def pytest_addoption(
    parser: pytest.Parser, pluginmanager: pytest.PytestPluginManager
) -> None:
    pluginmanager.register(_MainPluginGuard(), "fleet_testkit_temproot_main_guard")
    parser.addini(
        _RETENTION_INI,
        "How many provably-dead pytest scratch roots to keep for diagnosis before "
        "older ones are deleted. 0 keeps none.",
        default=str(DEFAULT_RETAINED_DEAD_ROOTS),
    )
    parser.addini(
        _SESSION_PREFIXES_INI,
        "Name prefixes of per-session temp dirs whose sibling scratch families this run "
        "also sweeps. Empty sweeps only this run's own temp dir.",
        type="linelist",
        default=[],
    )


def _scanned_root(config: pytest.Config) -> Path | None:
    """The tree whose residue this run is answerable for.

    A three-step ladder, and every rung was needed by a real leak:

    1. the managed wrapper, for an ordinary controller run;
    2. an explicit ``--basetemp``, because such a run leaks identically and exempting
       it would blind the guard to every invocation that passes the flag;
    3. **pytest's OWN default basetemp**, resolved from the temp-path factory. This
       rung is not theoretical: the second leak measured in this incident sat at
       ``/tmp/pytest-of-ubuntu/pytest-6/popen-gw1/test_given_real_supervisor_cra0/supervisor.sh``
       for 1 day 23 hours. That is pytest's default family, not this
       package's, so a scan keyed only on rungs 1 and 2 could not see it -- and
       ``/tmp/pytest-of-*`` is exactly where a run lands whenever the wrapper could not
       be published.

    Rung 3 goes through a private pytest attribute, so it is resolved defensively: a
    missing factory degrades this rung, never the run.
    """
    wrapper = getattr(config, _WRAPPER_ATTR, None)
    if isinstance(wrapper, Path):
        return wrapper
    basetemp = config.option.basetemp
    if basetemp:
        return Path(basetemp)
    factory = getattr(config, "_tmp_path_factory", None)
    try:
        return Path(factory.getbasetemp()) if factory is not None else None
    except Exception:  # noqa: BLE001 - a hygiene rung must not take the run down
        return None


_DISTRIBUTION = "fleet-testkit"
_MAIN_PLUGIN = "fleet_testkit"


def _requires_this_distribution(config: pytest.Config) -> bool:
    for spec in config.getini("required_plugins"):
        try:
            name = Requirement(spec).name
        except InvalidRequirement:
            continue
        if canonicalize_name(name) == _DISTRIBUTION:
            return True
    return False


def _refuse_blocked_main_plugin(config: pytest.Config) -> None:
    """Make ``required_plugins`` mean the supervising plugin, not just this sibling.

    pytest counts a distribution as present when ANY of its entry points loaded, so
    ``-p no:fleet_testkit`` alone used to drop the process guard while this module kept
    ``required_plugins = fleet-testkit`` satisfied and the run went green unguarded.
    """
    manager = config.pluginmanager
    if manager.get_plugin(_MAIN_PLUGIN) is not None:
        return
    main_module = sys.modules.get(f"{_MAIN_PLUGIN}.plugin")
    if main_module is not None and manager.is_registered(main_module):
        return
    if not _requires_this_distribution(config):
        return
    raise pytest.UsageError(
        f"fleet-testkit: the main {_MAIN_PLUGIN} plugin is blocked (for example by "
        f"-p no:{_MAIN_PLUGIN}) while required_plugins requires {_DISTRIBUTION}, so "
        "this run would go unguarded. To block it on purpose, also clear the "
        "requirement with -o required_plugins= , or block both entry points with "
        f"-p no:{_MAIN_PLUGIN} -p no:{_MAIN_PLUGIN}_temproot ."
    )


class _MainPluginGuard:
    """The refusal as its own configure hook, registered whenever this module loads.

    Kept apart from the module's ``pytest_configure`` so that hook stays allocation
    only: it is driven directly with stand-in configs that carry no plugin manager.
    """

    @staticmethod
    def pytest_configure(config: pytest.Config) -> None:
        _refuse_blocked_main_plugin(config)


def pytest_configure(config: pytest.Config) -> None:
    """Allocate only for controller defaults; explicit bases and workers are untouched."""
    try:
        settings.for_config(config)
    except settings.SettingsError as exc:
        raise pytest.UsageError(f"fleet-testkit: {exc}") from exc
    if getattr(config, "workerinput", None) is not None or config.option.basetemp:
        return
    try:
        wrapper, basetemp = _publish_wrapper(config)
    except OSError as exc:
        warnings.warn(
            "fleet-testkit temproot could not publish an owner record; using pytest's "
            f"default basetemp: {type(exc).__name__}: {exc}",
            stacklevel=1,
        )
        return
    config.option.basetemp = basetemp
    setattr(config, _WRAPPER_ATTR, wrapper)
    setattr(config, _BASETEMP_ATTR, basetemp)
    _install_signal_cleanup(config, wrapper)
    _sweep_abandoned_roots(config, wrapper)


def _fail_on_own_residue(session: pytest.Session) -> None:
    """Reap anything still rooted in this run's scratch tree, then turn the run red.

    Runs on this run's LAST breath, after the supervisor's own session sweep has
    already reclaimed every group it owns -- so whatever is left here is by
    construction a process no layer above could see. Safety action first, colour
    second: reaping without failing would make the guard a silent collector, which
    is the failure mode the process-ownership guard's own contract names.

    Never raises. A hygiene layer that can crash ``pytest_sessionfinish`` takes the
    run's real result down with it.
    """
    if supervisor.disabled(supervisor.DISABLE_RESIDUE_SCAN):
        return
    root = _scanned_root(session.config)
    if root is None:
        return
    found = residue.find(root)
    if found == residue.UNSUPPORTED:
        _warn_unsupported(root)
        return
    if not found:
        return
    outcomes = residue.reap(found)  # type: ignore[arg-type]
    # This run finished and the process outlived its teardown: a leak by definition,
    # and this run's own checkout is the origin that must acknowledge it. The owner
    # record is read back rather than taken from the config: an xdist worker scans its
    # own sub-root and never published one, but its controller's sits two levels up.
    owned = _owner_for(root)
    is_worker = getattr(session.config, "workerinput", None) is not None
    _record_residue_incident(
        root,
        outcomes,
        cause=incidents.LEAK,
        origin=getattr(session.config, _ORIGIN_ATTR, None)
        or (incidents.origin_from_owner(owned[1]) if owned else None),
        owner=owned[1] if owned else None,
        worker_id=os.environ.get("PYTEST_XDIST_WORKER") if is_worker else None,
    )
    session.exitstatus = 1
    detail = "; ".join(
        f"pgid={outcome.pgid} pid={outcome.pid} matched_on={outcome.matched_on} "
        f"signals={','.join(outcome.signals) or 'none'} "
        f"cmd_digest={outcome.cmd_digest} died={outcome.died}"
        for outcome in outcomes
    )
    print(
        f"FLEET-TESTKIT: {len(outcomes)} process group(s) were still alive inside this "
        f"run's scratch tree {root} at session finish. They have been reaped, so the "
        f"machine is safe, but the run is marked failed:\n  {detail}\n"
        "Nothing above this layer could have reaped them: they were created outside "
        "fleet_testkit.spawn, so the supervisor never owned them. End the payload "
        "before the run does, or spawn it through the managed API.",
        file=sys.__stderr__,
        flush=True,
    )


def _warn_unsupported(root: Path) -> None:
    """Announce that the scan could not look, naming what was missing.

    This used to say "this platform exposes no /proc" unconditionally, which on macOS
    was a true statement that was not the reason and gave nobody anything to fix.
    The reason now comes from the module that tried the rungs.
    """
    warnings.warn(
        f"fleet-testkit could not scan for leaked processes under {root}: "
        f"{residue.unsupported_reason()}. A leak here would go unreported.",
        stacklevel=1,
    )


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int):
    """Act after every sibling finish hook has made the final exit decision."""
    yield
    _fail_on_own_residue(session)
    wrapper = getattr(session.config, _WRAPPER_ATTR, None)
    if not isinstance(wrapper, Path):
        return
    # Before the tree goes, and also on the retained-for-diagnosis path: the session is over
    # either way, so any worktree still registered under this root is debris. Deleting the tree
    # first would ORPHAN those registrations -- the state `git worktree prune` cannot see.
    _deregister_own_worktrees(session.config, wrapper)
    if session.exitstatus == 0:
        _remove_wrapper(session.config, wrapper)
        return
    owner = wrapper / _OWNER_NAME
    try:
        record = json.loads(owner.read_text(encoding="utf-8"))
        record["state"] = "finished_fail"
        _write_owner(owner, record)
    except (OSError, ValueError, TypeError):
        # A collector can remove an abandoned root at any point; finishing pytest
        # must not turn that safe race into an internal error.
        return
