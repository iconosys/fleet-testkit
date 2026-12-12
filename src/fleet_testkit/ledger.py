"""Durable, append-only incident ledger.

The ledger exists for exactly one case: the pytest process that should have
reported a failure is itself dead and cannot. The supervisor writes the incident
here, and the next invocation refuses to report green until it is acknowledged.
Without that, a killed run's forced cleanup becomes a silent green — the
invisible-garbage-collector failure the research is emphatic about.

It lives outside every repository (a `git clean` must not erase evidence of a
leak) and stores an argv *digest*, never argv, so a command line carrying a
credential cannot end up in a durable file.

New runs write ``spawn_intent`` and ``spawn`` to ``<run_id>.spawns.ndjson`` beside
the main ``<run_id>.jsonl`` file. A filtered run instead has
``<run_id>.spawns.kept.ndjson``. :meth:`Ledger.read` merges the main file with the
full spawn log, or the kept log when the full log is absent; incident and ack scans
read only main files. Existing inline spawn records remain readable.

Retirement (:func:`retire_run_ledger`)
removes a run's main file and either spawn log together, under their writers' locks.
The cap counts both files and retires old runs first. If still over the cap, it
compacts eligible spawn logs, oldest main-file mtime first, with no age floor.
The readers define what stays:

* :func:`open_incidents` -- the host-wide latch. An ``incident`` with no ``incident_ack`` anywhere
  in the directory keeps its file at ANY age, so retirement can never clear a latch.
* the next run's scratch-residue sweep (incidents ``detected_by="scratch_residue_sweep"`` in
  :mod:`fleet_testkit.temproot`), which joins spawn records by identity or ``cmd_digest``.
  Compaction requires a ``run_root`` record proving no scratch root remains, and
  refuses an open incident in the main file or a residue ledger of that root.
  Without ``run_close``, both recorded owners must be provably DEAD; ALIVE or UNKNOWN
  keeps the run. A residue ledger requires its recorded root gone instead.
* The one-week read of incident/ack records, which a dated protected window keeps
  whatever the age until the window's end passes.

Compaction never writes the main file. A closed run without a guard intervention
loses its whole spawn log; a run where the guard stepped in, or an unclosed run
whose owners are dead, keeps the named tests' and processes' spawn history, paired
intents and every unpaired intent in the kept log. ``run_close`` retains the
writer's ``spawn_intents`` and ``spawns`` counts. Legacy inline files have no
compaction path and drain by age retirement.

The deletion lives here, beside the parser the readers use, so a file's time bounds come from the
same quarantine rule they apply. The only caller is the storage tick, run by an operator or a scheduler. A test or gate run
never retires anything: it may be started against a state directory that is not its own.

The incident and ack readers (:func:`open_incidents`, :func:`ack_index`, :func:`acknowledge`) go
through :func:`_scan`, which keeps a per-directory summary in :data:`SCAN_CACHE_NAME` so a read
costs one ``stat`` per file plus the bytes appended since the last read, never the whole
directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import time
import tempfile
from collections.abc import Callable, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

# Advisory-lock backend, selected by what the interpreter actually provides rather than by a
# platform string. CPython ships ``fcntl`` on POSIX and ``msvcrt`` on Windows; neither imports on
# the other, so an unguarded ``import fcntl`` is an ImportError at module load. That matters far
# beyond this module: ``fleet_testkit`` registers pytest plugins, whose import chain reaches here,
# so the bare import made EVERY pytest invocation in the repo die during ``_prepareconfig`` on
# Windows -- collection never started, and ``--noconftest`` / ``-p no:fleet_testkit`` did not help
# because the package is imported before a name-based block can apply.
try:  # POSIX: Linux, macOS
    import fcntl as _fcntl

    _msvcrt = None
except ImportError:  # Windows
    _fcntl = None
    import msvcrt as _msvcrt

from . import identity

SCHEMA = 1


def _lock_exclusive(fd: int) -> None:
    """Block until this process holds an exclusive lock on ``fd``.

    Both backends give the one guarantee the ledger needs -- at most one writer at a time, and a
    waiter blocks rather than failing -- so two concurrent appends can never interleave a line.

    * POSIX (``fcntl.flock``): whole-file lock, blocking, released on close.
    * Windows (``msvcrt.locking`` with ``LK_LOCK``): byte-range lock over one byte at offset 0.
      ``LK_LOCK`` gives up after ~10 one-second attempts and raises ``OSError``, so it is retried
      here to restore the blocking contract the POSIX path provides. Windows byte-range locks are
      mandatory rather than advisory, which is strictly stronger.
    """
    if _fcntl is not None:
        _fcntl.flock(fd, _fcntl.LOCK_EX)
        return
    os.lseek(fd, 0, os.SEEK_SET)
    while True:
        try:
            _msvcrt.locking(fd, _msvcrt.LK_LOCK, 1)
            return
        except OSError:
            continue


def try_lock_exclusive(fd: int) -> bool:
    """Take the :func:`_lock_exclusive` lock without waiting; ``False`` when another holds it."""
    if _fcntl is not None:
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        _msvcrt.locking(fd, _msvcrt.LK_NBLCK, 1)
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    """Release the lock taken by :func:`_lock_exclusive`."""
    if _fcntl is not None:
        _fcntl.flock(fd, _fcntl.LOCK_UN)
        return
    # The append moved the file pointer to EOF; the lock is over byte 0, so seek back before
    # unlocking or Windows releases a range nobody holds and raises.
    os.lseek(fd, 0, os.SEEK_SET)
    _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)


def state_dir() -> Path:
    """Per-user state root. Overridable so tests never touch the real ledger."""
    override = os.environ.get("FLEET_TESTKIT_STATE_DIR")
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "state"
    return base / "fleet-testkit"


def ledger_dir() -> Path:
    return state_dir() / "ledger"


def cmd_digest(argv) -> str:
    """A stable digest of a command line. Never the command line itself."""
    joined = "\x00".join(str(part) for part in argv)
    return hashlib.sha256(joined.encode("utf-8", "replace")).hexdigest()[:16]


class Ledger:
    """An append-only main file and spawn log per run.

    ``spawn_intent`` and ``spawn`` live in ``<run_id>.spawns.ndjson``;
    every other kind lives in ``<run_id>.jsonl``. Incident scans read only
    the main file. :meth:`read` returns main records followed by spawn records;
    cross-file order carries no meaning (each record has its own ``ts``).

    Each record is a single line written with ``O_APPEND`` under an exclusive
    ``flock`` and ``fsync``ed before the writer proceeds, so a kill mid-write
    can tear at most the final line. Readers quarantine a torn final line and
    still parse every preceding record rather than letting one bad line poison
    the file.
    """

    def __init__(self, run_id: str, directory: Path | None = None) -> None:
        self.run_id = run_id
        self.directory = directory or ledger_dir()
        self.path = self.directory / f"{run_id}.jsonl"
        self.spawn_path = self.directory / f"{run_id}.spawns.ndjson"

    def _ensure_dir(self) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise LedgerUnwritable(str(self.directory)) from exc

    def append(self, kind: str, **fields) -> dict:
        """Append one record and return it. Raises if the ledger is unwritable.

        Spawn fails closed on this: no record, no payload. A spawn we cannot
        record is a spawn nobody can clean up after an abrupt death.
        """
        return self._append(self.path, kind, **fields)

    def append_spawn(self, kind: str, **fields) -> dict:
        """Append a supervisor's spawn row with the main file's durable protocol."""
        return self._append(self.spawn_path, kind, **fields)

    def _append(self, target: Path, kind: str, **fields) -> dict:
        self._ensure_dir()
        record = {
            "schema": SCHEMA,
            "kind": kind,
            "run_id": self.run_id,
            "ts": time.time(),
        }
        record.update(fields)
        line = json.dumps(record, sort_keys=True, default=str) + "\n"
        try:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        except OSError as exc:
            raise LedgerUnwritable(str(target)) from exc
        try:
            _lock_exclusive(fd)
            try:
                os.write(fd, line.encode("utf-8"))
                os.fsync(fd)
            finally:
                _unlock(fd)
        finally:
            os.close(fd)
        return record

    def read(self) -> tuple[list[dict], list[str]]:
        """Return (records, quarantined_lines)."""
        records, quarantined = read_file(self.path)
        # Open the full log and fall back on the open, not on an earlier exists() check:
        # compaction writes the kept log and then unlinks the full one, so a reader that
        # saw the full log must still find the kept log when the unlink wins the race.
        try:
            raw = self.spawn_path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            spawns, spawn_quarantined = read_file(
                self.directory / f"{self.run_id}.spawns.kept.ndjson"
            )
        except OSError:
            spawns, spawn_quarantined = [], []
        else:
            spawns, spawn_quarantined = _parse(raw)
        return records + spawns, quarantined + spawn_quarantined


class LedgerUnwritable(RuntimeError):
    """The ledger could not be written, so no payload may be launched."""


class LedgerDirectoryMissing(FileNotFoundError):
    """The ledger directory does not exist, so nothing about incidents can be read.

    Raised rather than returning ``[]``. Until 2026-10-05 ``open_incidents``
    returned the same empty list for a directory that was never created and for one
    holding only acknowledged runs, and a session read the first as the second -- "no
    open incidents" -- on a path it had not proved existed. An instrument whose output
    is identical for two states cannot tell you which one you have; the caller that
    knows a missing directory is benign (the first run on a machine) says so explicitly.
    """

    def __init__(self, directory: Path) -> None:
        super().__init__(f"ledger directory does not exist: {directory}")
        self.directory = directory


def read_file(path: Path) -> tuple[list[dict], list[str]]:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], []
    return _parse(raw)


def _parse(raw: str) -> tuple[list[dict], list[str]]:
    """The one line parser every reader shares: a line that is not JSON is quarantined."""
    records: list[dict] = []
    quarantined: list[str] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            quarantined.append(line)
    return records, quarantined


def open_incidents(directory: Path | None = None) -> list[dict]:
    """Every incident not yet acknowledged, across every recorded run.

    This is what makes a killed run's forced cleanup impossible to miss: the
    next invocation reads this and refuses to start clean.

    Raises :class:`LedgerDirectoryMissing` when ``directory`` does not exist: an
    empty list is a measurement of a directory that was read, never a stand-in for
    one that was not.
    """
    directory = directory or ledger_dir()
    if not directory.is_dir():
        raise LedgerDirectoryMissing(directory)
    incidents, acks = _scan(directory)
    return [incident for key, incident in sorted(incidents.items()) if key not in acks]


#: Per-directory summary of what :func:`open_incidents` needs from each run file.
#: A dot-name, so ``*.jsonl`` globs (every reader, and retirement) never see it.
SCAN_CACHE_NAME = ".incident-scan.json"
_SCAN_CACHE_SCHEMA = 1
_FINGERPRINT_BYTES = 256
#: Every line of the three kinds the scan keeps contains one of these, so a line holding
#: neither is skipped unparsed. A superset filter: a spawn row whose nodeid happens to say
#: "incident" is parsed and then discarded by kind, never the reverse.
_SCAN_MARKERS = (b"incident", b"run_origin")


def _key(record: dict) -> str:
    return f"{record.get('run_id')}:{record.get('incident_id')}"


def _fold(raw: bytes, entry: dict) -> None:
    """Add the incident, ack and origin records in ``raw`` (whole lines) to ``entry``.

    Lines are located from marker hits (``bytes.find``) rather than by splitting the whole
    buffer, so the bytes of the ~99% of rows that are spawn traffic are never touched in
    Python; the lines found are parsed in file order.
    """
    starts: set[int] = set()
    for marker in _SCAN_MARKERS:
        hit = raw.find(marker)
        while hit != -1:
            start = raw.rfind(b"\n", 0, hit) + 1
            starts.add(start)
            end = raw.find(b"\n", hit)
            if end == -1:
                break
            hit = raw.find(marker, end)
    for start in sorted(starts):
        end = raw.find(b"\n", start)
        line = raw[start:] if end == -1 else raw[start:end]
        records, _ = _parse(line.decode("utf-8", "replace"))
        for record in records:
            if not isinstance(record, dict):
                continue
            kind = record.get("kind")
            if kind == "incident":
                entry["incidents"].append(record)
            elif kind == "incident_ack":
                entry["acks"].append(record)
            elif kind == "run_origin" and isinstance(record.get("origin"), dict):
                entry["origin"] = record["origin"]


def _fingerprint(handle, offset: int) -> str:
    start = max(0, offset - _FINGERPRINT_BYTES)
    handle.seek(start)
    return hashlib.sha256(handle.read(offset - start)).hexdigest()


def _cached_entry_is_usable(cached: object) -> bool:
    if not isinstance(cached, dict):
        return False
    ints = ("dev", "ino", "size", "mtime_ns", "offset")
    if not all(
        isinstance(cached.get(k), int) and not isinstance(cached.get(k), bool)
        for k in ints
    ):
        return False
    return (
        isinstance(cached.get("fp"), str)
        and isinstance(cached.get("incidents"), list)
        and isinstance(cached.get("acks"), list)
        and (cached.get("origin") is None or isinstance(cached.get("origin"), dict))
    )


def _scan_file(path: Path, st: os.stat_result, cached: object) -> dict | None:
    """``path``'s summary, reading only the bytes appended since ``cached`` was taken.

    Ledger files are append-only, so a cached summary of the bytes before ``offset`` stays
    true for as long as the file is the same file and those bytes are unchanged: same
    device and inode, at least ``offset`` bytes long, and the ``_FINGERPRINT_BYTES`` before
    ``offset`` hash the same. Any other state -- a replaced, truncated or rewritten file, or
    an unreadable cache entry -- reads the whole file again, which is the pre-cache
    behaviour. ``offset`` stops at the last newline: a torn final line is re-read every
    time, so a line the writer is still finishing is never summarised half-written.
    Returns ``None`` when the file cannot be read, as :func:`read_file` reads it as empty.
    """
    usable = _cached_entry_is_usable(cached)
    if (
        usable
        and cached["dev"] == st.st_dev
        and cached["ino"] == st.st_ino
        and cached["size"] == st.st_size
        and cached["mtime_ns"] == st.st_mtime_ns
        and cached["offset"] == st.st_size
    ):
        return cached
    try:
        with path.open("rb") as handle:
            start = 0
            entry = {"incidents": [], "acks": [], "origin": None}
            if (
                usable
                and cached["dev"] == st.st_dev
                and cached["ino"] == st.st_ino
                and 0 < cached["offset"] <= st.st_size
                and _fingerprint(handle, cached["offset"]) == cached["fp"]
            ):
                start = cached["offset"]
                entry = {
                    "incidents": list(cached["incidents"]),
                    "acks": list(cached["acks"]),
                    "origin": cached["origin"],
                }
            handle.seek(start)
            raw = handle.read()
            whole = raw.rfind(b"\n") + 1
            _fold(raw[:whole], entry)
            offset = start + whole
            fp = _fingerprint(handle, offset)
            persisted = dict(
                entry,
                dev=st.st_dev,
                ino=st.st_ino,
                size=start + len(raw),
                mtime_ns=st.st_mtime_ns,
                offset=offset,
                fp=fp,
            )
            if whole < len(raw):
                tail = {
                    "incidents": list(entry["incidents"]),
                    "acks": list(entry["acks"]),
                    "origin": entry["origin"],
                }
                _fold(raw[whole:], tail)
                # The torn tail counts for this read and is never persisted.
                return dict(persisted, _tail=tail)
            return persisted
    except OSError:
        return None


def _load_scan_cache(directory: Path) -> dict:
    try:
        document = json.loads((directory / SCAN_CACHE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(document, dict) or document.get("schema") != _SCAN_CACHE_SCHEMA:
        return {}
    files = document.get("files")
    return files if isinstance(files, dict) else {}


def _store_scan_cache(directory: Path, files: dict) -> None:
    """Replace the cache atomically; any failure leaves the next read a full scan."""
    target = directory / SCAN_CACHE_NAME
    temporary = directory / f"{SCAN_CACHE_NAME}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    try:
        temporary.write_text(
            json.dumps({"schema": _SCAN_CACHE_SCHEMA, "files": files}, default=str),
            encoding="utf-8",
        )
        os.replace(temporary, target)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass


def _scan(
    directory: Path, *, store: bool = True
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Every incident (keyed ``run_id:incident_id``, last writer wins) and first ack per key.

    The answer is the one a full read of every ``*.jsonl`` gives; the cache only decides
    which bytes have to be read to reach it (a 593 MB ledger made every pytest
    start read and parse all of it, >100 s under contention). Cost is one ``stat`` per file
    plus the bytes appended since the last scan, whoever ran it.

    A supervisor's incident carries no origin of its own: the supervisor is a separate
    process that knows nothing about the checkout. The plugin writes one ``run_origin``
    record into the same run's ledger at start, and it is joined here so every consumer
    sees ``incident["origin"]`` whichever arm wrote the incident.

    ``store=False`` reads the cache and never writes it: the storage tick's promise is
    that it allocates no file, so a ledger it only reports on is left byte-identical.
    """
    cached_files = _load_scan_cache(directory)
    files: dict[str, dict] = {}
    incidents: dict[str, dict] = {}
    acks: dict[str, dict] = {}
    for path in sorted(directory.glob("*.jsonl")):
        try:
            st = path.stat()
        except OSError:
            continue
        entry = _scan_file(path, st, cached_files.get(path.name))
        if entry is None:
            continue
        view = entry.pop("_tail", entry)
        files[path.name] = entry
        origin = view["origin"]
        for record in view["incidents"]:
            record = dict(record)
            if origin is not None and not isinstance(record.get("origin"), dict):
                record["origin"] = origin
            incidents[_key(record)] = record
        for record in view["acks"]:
            acks.setdefault(_key(record), record)
    if store and files != cached_files:
        _store_scan_cache(directory, files)
    return incidents, acks


def incident_owners(incident: dict) -> list[str]:
    """The test node ids an incident attributes its reaped groups to, or ``unknown``.

    One renderer for the gate's refusal and the acknowledge CLI, because the two drifted:
    both built ``str(group.get("nodeid"))``, which for a ``scratch_residue_sweep`` group --
    a group that carries a ``cmd_digest`` and no ``nodeid`` at all -- renders
    the literal word ``None``. A reader then sees ``owners=None`` and has to guess whether
    that is a test called None, a parse failure, or an absence. It is an absence, and the
    word for that here is the same one both callers already use for a malformed group.

    ``groups`` that is not a list (a torn or wrong-shaped record) yields ``[]``, so the
    caller's ``or 'unknown'`` fallback still applies; this is the read-defensively rule
    from the gate, kept rather than re-derived per caller.
    """
    groups = incident.get("groups")
    if not isinstance(groups, list):
        return []
    owners: set[str] = set()
    for group in groups:
        nodeid = group.get("nodeid") if isinstance(group, dict) else None
        owners.add(nodeid if isinstance(nodeid, str) and nodeid else "unknown")
    return sorted(owners)


def default_actor(session_id_env: str | None = None) -> dict:
    """Who is acknowledging, as far as a process can say about itself.

    Recorded on every ``incident_ack``. The ledger is host-wide, so one
    session's acknowledgement clears a latch that was blocking every other session on
    the machine; without an actor the record says only THAT it was cleared. Fields are
    read individually by name -- never an environment dump -- and none is a secret:
    ``session`` is the value of ``session_id_env``, when that variable is named and set.
    """
    try:
        cwd: str | None = os.getcwd()
    except OSError:
        cwd = None
    try:
        import getpass

        user: str | None = getpass.getuser()
    except Exception:  # noqa: BLE001 -- no passwd entry / no HOME; absence is fine here
        user = None
    return {
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "cwd": cwd,
        "user": user,
        "session": os.environ.get(session_id_env) if session_id_env else None,
    }


class AckResult:
    """What one acknowledge call did, separated from what it found already done.

    ``acknowledged`` are the incidents THIS call wrote an ack for. ``already_acknowledged``
    pairs each listed incident that had an ack on disk before this call wrote anything
    with that existing ack record, so the caller can name who got there first.
    """

    def __init__(self) -> None:
        self.acknowledged: list[dict] = []
        self.already_acknowledged: list[tuple[dict, dict]] = []


def _existing_acks(directory: Path) -> dict[str, dict]:
    return _scan(directory)[1]


def acknowledge(
    incidents: list[dict], directory: Path | None = None, actor: dict | None = None
) -> AckResult:
    """Acknowledge exactly ``incidents``, stamping each ack with ``actor``.

    Takes the list the caller already showed its reader, not a fresh read: the CLI used to
    print the open set and then call :func:`acknowledge_all`, which re-read the directory,
    so a peer session acknowledging in between produced ``acknowledged 0 incident(s)``
    directly under a listing of one -- two readings of two different moments presented as
    one result (measured 2026-10-08 on a shared Linux build host). The directory is still re-read for
    ACKS right before writing, so an incident a peer cleared first is reported as theirs
    rather than silently double-acknowledged or silently counted as ours.

    The remaining window between that read and the append is accepted: a duplicate ack is
    harmless to :func:`open_incidents` (set membership) and both records carry actors.
    """
    directory = directory or ledger_dir()
    actor = default_actor() if actor is None else actor
    result = AckResult()
    existing = _existing_acks(directory) if directory.is_dir() else {}
    for incident in incidents:
        key = f"{incident.get('run_id')}:{incident.get('incident_id')}"
        prior = existing.get(key)
        if prior is not None:
            result.already_acknowledged.append((incident, prior))
            continue
        Ledger(str(incident["run_id"]), directory).append(
            "incident_ack", incident_id=incident.get("incident_id"), actor=actor
        )
        result.acknowledged.append(incident)
    return result


def acknowledge_all(directory: Path | None = None, actor: dict | None = None) -> int:
    """Acknowledge every open incident. Returns how many THIS call acknowledged."""
    directory = directory or ledger_dir()
    return len(acknowledge(open_incidents(directory), directory, actor).acknowledged)


RETIRED = "retired"
REFUSED_OPEN_INCIDENT = "refused-open-incident"
REFUSED_PROTECTED_WINDOW = "refused-protected-window"
REFUSED_YOUNG = "refused-young"
REFUSED_SHAPE = "refused-shape"
REFUSED_UNREADABLE = "refused-unreadable"
REFUSED_OPEN_RUN = "refused-open-run"
COMPACTED = "compacted"
FILTERED = "filtered"
REFUSED_NO_ROOT_RECORD = "refused-no-root-record"
REFUSED_ROOT_PRESENT = "refused-root-present"
REFUSED_ROOT_UNJUDGEABLE = "refused-root-unjudgeable"
REFUSED_LOCKED = "refused-locked"

DEFAULT_MAX_TOTAL_BYTES = 512 * 1024 * 1024
#: The size cap may only retire a file at least this old, so it can never reach into the
#: recent history the readers rely on. 168 h is the longest lookback measured (see the bug
#: record): the one-week read of incident and ack records. The hard minimum is
#: below any measured reader and exists so a config typo cannot select a younger floor.
DEFAULT_MIN_AGE_HOURS_UNDER_CAP = 168.0
MIN_AGE_HOURS_UNDER_CAP_FLOOR = 24.0
DEFAULT_OPEN_RUN_MAX_AGE_HOURS = 168.0


@dataclass(frozen=True)
class ProtectedWindow:
    """A dated interval ``[start, end)`` in epoch seconds whose ledger files are never retired.

    ``end`` is a hard instant compared on every call, so a window nobody removes expires by
    itself instead of becoming a permanent floor on the volume.
    """

    start: float
    end: float
    reason: str

    def __post_init__(self) -> None:
        if not self.end > self.start:
            raise ValueError(
                f"protected window {self.reason!r}: end {self.end} is not after start {self.start}"
            )

    def active(self, now: float) -> bool:
        """Whether the window still protects anything at ``now``: ``end`` is after ``now``."""
        return now < self.end

    def intersects(self, earliest: float, latest: float) -> bool:
        """Whether the closed interval ``[earliest, latest]`` meets ``[start, end)``."""
        return earliest < self.end and latest >= self.start


@dataclass(frozen=True)
class RetireOutcome:
    """One file's verdict: ``status`` is one of the module's ``RETIRED``/``REFUSED_*`` words."""

    status: str
    reason: str
    bytes_freed: int = 0
    run_state: str = ""


def ack_index(directory: Path) -> set[str]:
    """The ``run_id:incident_id`` key of every ``incident_ack`` in ``directory``.

    Read-only: the storage tick calls this, and writes nothing into a root it reports on.
    """
    return set(_scan(directory, store=False)[1])


#: A set read already, a zero-argument callable returning one (memoised by the caller), or
#: ``None`` for "read ``directory``'s index here". Resolved only on first need.
AckSource = set[str] | frozenset[str] | Callable[[], set[str] | frozenset[str]] | None


def _spawn_paths(path: Path) -> tuple[Path, Path]:
    return (
        path.with_suffix(".spawns.ndjson"),
        path.with_suffix(".spawns.kept.ndjson"),
    )


def _regular_file(path: Path, directory: Path) -> RetireOutcome | None:
    try:
        st = path.lstat()
    except OSError as error:
        return RetireOutcome(REFUSED_SHAPE, str(error))
    if path.parent != directory or not stat.S_ISREG(st.st_mode):
        return RetireOutcome(REFUSED_SHAPE, f"not a direct regular file: {path}")
    return None


def _same_inode(path: Path, fd: int) -> bool:
    try:
        current, locked = path.lstat(), os.fstat(fd)
        return (current.st_dev, current.st_ino) == (locked.st_dev, locked.st_ino)
    except OSError:
        return False


def _fsync_directory(directory: Path) -> None:
    if _fcntl is not None:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _root_record(records: list[dict]) -> dict | None:
    return next(
        (r for r in records if isinstance(r, dict) and r.get("kind") == "run_root"),
        None,
    )


def _root_refusal(record: dict | None) -> RetireOutcome | None:
    if record is None:
        return RetireOutcome(REFUSED_NO_ROOT_RECORD, "no run_root record")
    value = record.get("path")
    if value is None and "path" in record:
        return None
    if not isinstance(value, str) or not Path(value).is_absolute():
        return RetireOutcome(REFUSED_ROOT_UNJUDGEABLE, "invalid root path")
    root = Path(value)
    try:
        root.lstat()
    except FileNotFoundError:
        try:
            root.parent.lstat()
        except OSError:
            return RetireOutcome(REFUSED_ROOT_UNJUDGEABLE, "root parent not visible")
        return None
    except OSError:
        return RetireOutcome(REFUSED_ROOT_UNJUDGEABLE, "root not readable")
    return RetireOutcome(REFUSED_ROOT_PRESENT, "recorded root still exists")


RUN_CLOSED = "closed"
RUN_REBOOTED = "rebooted"
RUN_OWNERS_DEAD = "owners-dead"
RUN_RESIDUE_ROOT_GONE = "residue-root-gone"
RUN_OVER = frozenset({RUN_CLOSED, RUN_REBOOTED, RUN_OWNERS_DEAD, RUN_RESIDUE_ROOT_GONE})
OPEN_OWNER_ALIVE = "owner-alive"
OPEN_LEGACY_IDENTITY = "legacy-identity"
OPEN_NO_RUN_ROOT = "no-run-root"
OPEN_INCOMPLETE_IDENTITY = "incomplete-identity"
OPEN_OTHER_PID_NAMESPACE = "other-pid-namespace"
OPEN_OWNER_UNKNOWN = "owner-unknown"
OPEN_RESIDUE_ROOT = "residue-root-not-gone"


def _run_state(records: list[dict], path: Path) -> str:
    """Whether the run is over, as one of :data:`RUN_OVER`, or else why it is kept.

    Only the label varies; the verdict is the per-run ledger rule's: ``run_close``, a reboot, or both recorded
    owners DEAD. A kept run is ``owner-alive`` when a recorded owner is ALIVE; every other
    kept label names a record from which death cannot be proven.
    """
    records = [r for r in records if isinstance(r, dict)]
    if any(r.get("kind") == "run_close" for r in records):
        return RUN_CLOSED
    root = _root_record(records)
    if path.name.startswith("residue-"):
        gone = (
            root is not None
            and isinstance(root.get("path"), str)
            and _root_refusal(root) is None
        )
        return RUN_RESIDUE_ROOT_GONE if gone else OPEN_RESIDUE_ROOT
    opened = next((r for r in records if r.get("kind") == "run_open"), {})
    boot = opened.get("boot_id")
    current = identity.boot_id()
    if boot and boot != "unknown" and current != "unknown" and boot != current:
        return RUN_REBOOTED  # A reboot proves both owners dead, including legacy identities.
    legacy = "pid_ns" not in opened
    owner = (root or {}).get("owner")
    if not isinstance(owner, dict):
        return OPEN_LEGACY_IDENTITY if legacy else OPEN_NO_RUN_ROOT
    supervisor_pid, controller_pid = opened.get("supervisor_pid"), owner.get("pid")
    if type(supervisor_pid) is not int or type(controller_pid) is not int:
        return OPEN_LEGACY_IDENTITY if legacy else OPEN_INCOMPLETE_IDENTITY
    namespaces = (opened.get("pid_ns"), owner.get("pid_ns"))
    supervisor = identity.liveness(
        supervisor_pid, opened.get("supervisor_start_token"), boot, namespaces[0]
    )
    controller = identity.liveness(
        controller_pid, owner.get("start_token"), owner.get("boot_token"), namespaces[1]
    )
    if supervisor == controller == identity.Liveness.DEAD:
        return RUN_OWNERS_DEAD
    if identity.Liveness.ALIVE in (supervisor, controller):
        return OPEN_OWNER_ALIVE
    reader_ns = identity.pid_namespace()
    if reader_ns != "unknown" and any(ns != reader_ns for ns in namespaces):
        return OPEN_OTHER_PID_NAMESPACE
    return OPEN_OWNER_UNKNOWN


def classify_run_ledger(
    path: Path,
    *,
    directory: Path,
    now: float,
    max_age_seconds: float,
    protected_windows: Sequence[ProtectedWindow],
    acks: AckSource,
    open_run_max_age_seconds: float | None = None,
) -> RetireOutcome:
    """Whether ``path`` may be retired, without touching it. Pure apart from the reads.

    Checked in this order, each refusal returning at once: shape (a regular ``*.jsonl``
    directly inside ``directory``, read by ``lstat`` so a symlink is never followed);
    ``st_mtime`` older than ``max_age_seconds`` (the newest instant is at least
    ``st_mtime``, so a young mtime is a young file, refused without reading it); readable;
    no open incident (an ``incident`` whose key is not in ``acks``); ``[earliest ts, st_mtime]``
    meets no protected window that is still active at ``now``; newest instant (the later of ``st_mtime`` and the latest record
    ``ts``) older than ``max_age_seconds``. Time bounds come from the records :func:`_parse`
    accepts, so a torn final line is quarantined exactly as every reader quarantines it; a file
    with no parsable ``ts`` falls back to ``st_mtime`` for both bounds. Without
    ``run_close``, both recorded owners must be provably DEAD. A residue ledger instead
    requires its recorded root gone; open incidents still refuse at any age.

    ``open_run_max_age_seconds``, when given, bounds that keep: an open run whose
    newest instant is older than it is retired unless a recorded owner is ALIVE, whatever else
    keeps it (a legacy identity, an unknown owner). ``None`` keeps an open run at any age. The
    bound may not be below :data:`MIN_AGE_HOURS_UNDER_CAP_FLOOR`.

    ``acks`` is resolved at most once per call and only when an ``incident``
    record is met in a file already old by ``st_mtime``: a callable is called, ``None`` reads
    :func:`ack_index` of ``directory``, a set is used as is. The index is read before any
    verdict on an incident-bearing file, so deferring it never allows what reading it refuses.
    """
    _check_open_run_bound(open_run_max_age_seconds)
    try:
        st = path.lstat()
    except OSError as error:
        return RetireOutcome(REFUSED_SHAPE, f"cannot lstat {path}: {error}")
    if path.parent != directory:
        return RetireOutcome(
            REFUSED_SHAPE, f"{path} is not directly inside {directory}"
        )
    if path.suffix != ".jsonl":
        return RetireOutcome(REFUSED_SHAPE, f"{path} is not a *.jsonl file")
    if not stat.S_ISREG(st.st_mode):
        return RetireOutcome(REFUSED_SHAPE, f"{path} is not a regular file")
    if st.st_mtime > now - max_age_seconds:
        return RetireOutcome(
            REFUSED_YOUNG,
            f"st_mtime is {now - st.st_mtime:.0f}s old, under {max_age_seconds:.0f}s; not read",
        )

    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        return RetireOutcome(REFUSED_UNREADABLE, f"cannot read {path}: {error}")
    records, _ = _parse(raw)

    resolved: set[str] | frozenset[str] | None = None
    stamps: list[float] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        if record.get("kind") == "incident":
            if resolved is None:
                if callable(acks):
                    resolved = acks()
                elif acks is None:
                    resolved = ack_index(directory)
                else:
                    resolved = acks
            key = f"{record.get('run_id')}:{record.get('incident_id')}"
            if key not in resolved:
                return RetireOutcome(
                    REFUSED_OPEN_INCIDENT,
                    f"open incident {record.get('incident_id')} has no incident_ack",
                )
        ts = record.get("ts")
        if isinstance(ts, (int, float)) and not isinstance(ts, bool):
            stamps.append(float(ts))
    earliest = min(stamps) if stamps else st.st_mtime
    latest = max(stamps) if stamps else st.st_mtime

    for window in protected_windows:
        if window.active(now) and window.intersects(earliest, st.st_mtime):
            return RetireOutcome(REFUSED_PROTECTED_WINDOW, window.reason)

    state = _run_state(records, path)
    newest = max(st.st_mtime, latest)
    silent = (
        state not in RUN_OVER
        and state != OPEN_OWNER_ALIVE
        and open_run_max_age_seconds is not None
        and newest <= now - open_run_max_age_seconds
    )
    if state not in RUN_OVER and not silent:
        return RetireOutcome(
            REFUSED_OPEN_RUN,
            f"no run_close; attribution records still needed ({state})",
            run_state=state,
        )

    if newest > now - max_age_seconds:
        return RetireOutcome(
            REFUSED_YOUNG,
            f"newest instant is {now - newest:.0f}s old, under {max_age_seconds:.0f}s",
        )
    size = st.st_size
    for sidecar in _spawn_paths(path):
        if os.path.lexists(sidecar):
            refusal = _regular_file(sidecar, directory)
            if refusal is not None:
                return refusal
            size += sidecar.lstat().st_size
    if silent:
        reason = (
            f"open run ({state}) silent for {now - newest:.0f}s, over the open-run bound "
            f"{open_run_max_age_seconds:.0f}s"
        )
    else:
        reason = f"older than {max_age_seconds:.0f}s"
    return RetireOutcome(RETIRED, reason, size, run_state=state)


def _check_open_run_bound(seconds: float | None) -> None:
    """Refuse an open-run bound that is not a number of at least the hard floor."""
    if seconds is None:
        return
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or seconds < MIN_AGE_HOURS_UNDER_CAP_FLOOR * 3600
    ):
        raise ValueError(
            f"open_run_max_age_seconds must be at least {MIN_AGE_HOURS_UNDER_CAP_FLOOR} hours"
        )


def retire_run_ledger(
    path: Path,
    *,
    directory: Path,
    now: float,
    max_age_seconds: float,
    protected_windows: Sequence[ProtectedWindow],
    acks: AckSource = None,
    unlink: Callable[[Path], None] = os.unlink,
    open_run_max_age_seconds: float | None = None,
) -> RetireOutcome:
    """Unlink one run's ledger file if, and only if, :func:`classify_run_ledger` says retired.

    The verdict is re-derived inside this call, immediately before the unlink, and every refusal
    returns before the unlink line is reached. ``acks`` may be a set the caller read once for a
    whole directory pass, or a memoised callable returning one; ``None`` reads the directory's
    index here. Any of them is resolved only when the file is old and carries an ``incident``.
    Acks only ever grow, so a stale set can only miss an ack written since,
    which makes an acknowledged incident look open and REFUSES -- the safe direction. Acks are
    written into the incident's own run file (:func:`acknowledge`), so retiring a file never
    removes the ack another kept file's incident depends on.
    """
    original_acks = acks
    resolved_acks = None

    def lazy_acks():
        nonlocal resolved_acks
        if resolved_acks is None:
            resolved_acks = (
                original_acks()
                if callable(original_acks)
                else ack_index(directory)
                if original_acks is None
                else original_acks
            )
        return resolved_acks

    outcome = classify_run_ledger(
        path,
        directory=directory,
        now=now,
        max_age_seconds=max_age_seconds,
        protected_windows=protected_windows,
        acks=lazy_acks,
        open_run_max_age_seconds=open_run_max_age_seconds,
    )
    if outcome.status != RETIRED:
        return outcome
    # Lock every existing sidecar before deleting any file. Main-file lock refusal
    # retains its historical verdict; a busy sidecar is a new REFUSED_LOCKED.
    with ExitStack() as stack:
        files = [path, *_spawn_paths(path)]
        locked = []
        for target in files:
            if target != path and not os.path.lexists(target):
                continue
            shape = _regular_file(target, directory)
            if shape is not None:
                return shape
            try:
                fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            except OSError as error:
                return RetireOutcome(REFUSED_UNREADABLE, str(error))
            stack.callback(os.close, fd)
            if not try_lock_exclusive(fd):
                return RetireOutcome(
                    REFUSED_OPEN_RUN if target == path else REFUSED_LOCKED,
                    "ledger writer holds the lock",
                )
            locked.append((target, fd))
        outcome = classify_run_ledger(
            path,
            directory=directory,
            now=now,
            max_age_seconds=max_age_seconds,
            protected_windows=protected_windows,
            acks=lazy_acks,
            open_run_max_age_seconds=open_run_max_age_seconds,
        )
        if outcome.status != RETIRED:
            return outcome
        if not all(_same_inode(target, fd) for target, fd in locked):
            return RetireOutcome(REFUSED_SHAPE, "ledger replaced during retirement")
        total = sum(os.fstat(fd).st_size for _, fd in locked)
        if _fcntl is None:
            stack.close()  # Windows cannot unlink open CRT files.
        for target, _ in [*locked[1:], locked[0]]:
            unlink(target)
        _fsync_directory(directory)
        return RetireOutcome(RETIRED, outcome.reason, total, outcome.run_state)


@contextmanager
def _directory_lock(directory: Path):
    fd = (
        os.open(directory, os.O_RDONLY)
        if _fcntl is not None
        else os.open(directory / ".retention.lock", os.O_RDWR | os.O_CREAT, 0o600)
    )
    try:
        _lock_exclusive(fd)
        yield
    finally:
        _unlock(fd)
        os.close(fd)


def _spawn_context(path: Path, records: list[dict]) -> list[dict]:
    """Read the residue ledgers of exactly this root; never follow a sidecar symlink."""
    root = _root_record(records)
    value = (root or {}).get("path")
    context = list(records)
    if isinstance(value, str):
        prefix = f"residue-{Path(value).name}"
        for candidate in path.parent.glob("residue-*.jsonl"):
            if candidate == path or not candidate.name.startswith(prefix):
                continue
            refusal = _regular_file(candidate, path.parent)
            if refusal is not None:
                raise OSError(refusal.reason)
            rows, _ = _parse(candidate.read_text(encoding="utf-8", errors="replace"))
            context.extend(r for r in rows if isinstance(r, dict))
    return context


def _filtered_spawn_bytes(spawn: Path, context: list[dict]) -> bytes:
    """Keep original line bytes and ordering, pairing intents only by intent_id."""
    from .supervisor import is_violation

    named = []
    for row in context:
        if row.get("kind") == "incident":
            named.extend(g for g in row.get("groups", []) if isinstance(g, dict))
        elif row.get("kind") == "reaped" and is_violation(row.get("reason")):
            named.append(row)
    nodeids = {r["nodeid"] for r in named if r.get("nodeid") is not None}
    handles = {r["handle_id"] for r in named if r.get("handle_id") is not None}
    identities = {
        (r["pid"], r["start_token"])
        for r in named
        if r.get("pid") is not None and r.get("start_token") is not None
    }
    lines = spawn.read_bytes().splitlines(keepends=True)
    rows = []
    for line in lines:
        parsed, _ = _parse(line.decode("utf-8", "replace"))
        row = parsed[0] if parsed and isinstance(parsed[0], dict) else {}
        rows.append(row)
    paired = {r.get("intent_id") for r in rows if r.get("kind") == "spawn"}
    selected = [
        r.get("kind") == "spawn"
        and (
            r.get("nodeid") in nodeids
            or r.get("handle_id") in handles
            or (r.get("pid"), r.get("start_token")) in identities
        )
        for r in rows
    ]
    intents = {r.get("intent_id") for r, keep in zip(rows, selected) if keep}
    return b"".join(
        line
        for line, row, keep in zip(lines, rows, selected)
        if keep
        or (
            row.get("kind") == "spawn_intent"
            and (row.get("intent_id") in intents or row.get("intent_id") not in paired)
        )
    )


def _spawn_plan(
    path: Path,
    *,
    directory: Path,
    now: float,
    protected_windows: Sequence[ProtectedWindow],
    acks: AckSource = None,
) -> tuple[RetireOutcome, bytes | None]:
    from .supervisor import is_violation

    spawn, kept = _spawn_paths(path)
    if path.suffix != ".jsonl":
        return RetireOutcome(REFUSED_SHAPE, "main file must be *.jsonl"), None
    for target in (path, spawn):
        refusal = _regular_file(target, directory)
        if refusal is not None:
            return refusal, None
    try:
        st = path.lstat()
        rows, _ = _parse(path.read_text(encoding="utf-8", errors="replace"))
        rows = [r for r in rows if isinstance(r, dict)]
        state = _run_state(rows, path)
        if state not in RUN_OVER:
            return RetireOutcome(
                REFUSED_OPEN_RUN,
                f"run owners not proven gone ({state})",
                run_state=state,
            ), None
        refusal = _root_refusal(_root_record(rows))
        if refusal is not None:
            return refusal, None
        context = _spawn_context(path, rows)
        incidents = [r for r in context if r.get("kind") == "incident"]
        if incidents:
            resolved = (
                acks()
                if callable(acks)
                else ack_index(directory)
                if acks is None
                else acks
            )
            if any(_key(r) not in resolved for r in incidents):
                return RetireOutcome(REFUSED_OPEN_INCIDENT, "incident has no ack"), None
        stamps = [r["ts"] for r in rows if type(r.get("ts")) in (int, float)]
        earliest = min(stamps) if stamps else st.st_mtime
        for window in protected_windows:
            if window.active(now) and window.intersects(earliest, st.st_mtime):
                return RetireOutcome(REFUSED_PROTECTED_WINDOW, window.reason), None
        size = spawn.lstat().st_size
        if os.path.lexists(kept):
            refusal = _regular_file(kept, directory)
            if refusal is not None:
                return refusal, None
            return RetireOutcome(
                FILTERED, "already filtered; remove full log", size
            ), None
        # Prove readability even when the whole file will be unlinked; classification
        # does not pull spawn bytes through the parser for ordinary compacted runs.
        with spawn.open("rb"):
            pass
        stepped = not any(r.get("kind") == "run_close" for r in rows) or any(
            r.get("kind") in {"incident", "incident_ack", "negative_control"}
            or (r.get("kind") == "reaped" and is_violation(r.get("reason")))
            for r in context
        )
        if stepped:
            content = _filtered_spawn_bytes(spawn, context)
            return RetireOutcome(
                FILTERED, "keep named spawn history", size - len(content)
            ), content
        return RetireOutcome(COMPACTED, "spawn history no longer needed", size), None
    except OSError as error:
        return RetireOutcome(REFUSED_UNREADABLE, str(error)), None


def classify_spawn_log(
    path: Path,
    *,
    directory: Path,
    now: float,
    protected_windows: Sequence[ProtectedWindow] = (),
    acks: AckSource = None,
) -> RetireOutcome:
    """Classify a main file's full spawn log without creating, locking or changing files.

    Eligibility is ordered: shape, run over, root gone, no open incident, no active
    protected window. FILTERED reports the exact difference in serialized bytes.
    """
    return _spawn_plan(
        path,
        directory=directory,
        now=now,
        protected_windows=protected_windows,
        acks=acks,
    )[0]


def compact_spawn_log(
    path: Path,
    *,
    directory: Path,
    now: float,
    protected_windows: Sequence[ProtectedWindow] = (),
    acks: AckSource = None,
    unlink: Callable[[Path], None] | None = None,
    _directory_locked: bool = False,
) -> RetireOutcome:
    """Compact a spawn log under the directory lock and both writers' try-locks.

    The main file is only ever opened read-only. A filter is fsynced to a dot
    temporary, renamed before the full log is unlinked, then the directory is fsynced.
    A crash after rename is recovered by dropping only the redundant full log.
    """
    kwargs = dict(
        directory=directory, now=now, protected_windows=protected_windows, acks=acks
    )
    outcome = classify_spawn_log(path, **kwargs)
    if outcome.status not in {COMPACTED, FILTERED}:
        return outcome
    with ExitStack() as stack:
        if not _directory_locked:
            stack.enter_context(_directory_lock(directory))
        spawn, kept = _spawn_paths(path)
        file_stack = stack.enter_context(ExitStack())
        locked = []
        for target in (path, spawn):
            try:
                fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            except OSError as error:
                return RetireOutcome(REFUSED_UNREADABLE, str(error))
            file_stack.callback(os.close, fd)
            if not try_lock_exclusive(fd):
                return RetireOutcome(REFUSED_LOCKED, "writer holds the lock")
            locked.append((target, fd))
        outcome, content = _spawn_plan(path, **kwargs)
        if outcome.status not in {COMPACTED, FILTERED}:
            return outcome
        if not all(_same_inode(target, fd) for target, fd in locked):
            return RetireOutcome(REFUSED_SHAPE, "file replaced during compaction")
        if content is not None:
            fd, temporary = tempfile.mkstemp(
                prefix=".spawn-compaction-", suffix=".tmp", dir=directory
            )
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, kept)
        if _fcntl is None:
            file_stack.close()
        (os.unlink if unlink is None else unlink)(spawn)
        _fsync_directory(directory)
        return outcome


def _cleanup_spawn_logs(directory: Path) -> dict[Path, RetireOutcome]:
    """Caller holds the directory lock. Recheck each orphan under its writer lock."""
    outcomes = {}
    for target in [
        *directory.glob("*.spawns.ndjson"),
        *directory.glob("*.spawns.kept.ndjson"),
    ]:
        suffix = (
            ".spawns.kept.ndjson"
            if target.name.endswith(".spawns.kept.ndjson")
            else ".spawns.ndjson"
        )
        main = directory / (target.name.removesuffix(suffix) + ".jsonl")
        if os.path.lexists(main) or _regular_file(target, directory) is not None:
            continue
        try:
            fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except OSError:
            continue
        try:
            if (
                not try_lock_exclusive(fd)
                or os.path.lexists(main)
                or not _same_inode(target, fd)
            ):
                continue
            size = os.fstat(fd).st_size
            if _fcntl is None:
                os.close(fd)
                fd = None
            os.unlink(target)
            outcomes[target] = RetireOutcome(RETIRED, "orphan spawn log", size)
        finally:
            if fd is not None:
                os.close(fd)
    for target in directory.glob(".spawn-compaction-*.tmp"):
        if _regular_file(target, directory) is None:
            size = target.lstat().st_size
            os.unlink(target)
            outcomes[target] = RetireOutcome(
                RETIRED, "abandoned filter temporary", size
            )
    if outcomes:
        _fsync_directory(directory)
    return outcomes


@dataclass(frozen=True)
class CapOutcome:
    """Latest verdicts plus each phase's verdicts, so compaction cannot hide age refusals."""

    before_bytes: int
    remaining_bytes: int
    outcomes: dict[Path, RetireOutcome]
    limit_bytes: int
    retirement_outcomes: dict[Path, RetireOutcome] = field(default_factory=dict)
    compaction_outcomes: dict[Path, RetireOutcome] = field(default_factory=dict)


def cap_run_ledgers(
    directory: Path,
    *,
    max_total_bytes: int,
    min_age_seconds: float,
    protected_windows: Sequence[ProtectedWindow] = (),
    dry_run: bool = True,
    open_run_max_age_seconds: float | None = None,
) -> CapOutcome:
    """Retire old runs first, then compact eligible spawn logs, oldest main mtime first.

    Whole-run retirement requires age >= ``min_age_seconds``; compaction has no time
    floor and requires the recorded root gone. Inventory includes full and kept logs.

    ``min_age_seconds`` has no default on purpose: a size cap that may reach minutes-old
    closed runs breaks the lookback the readers were built on, so every caller states its
    floor, and it may not be below :data:`MIN_AGE_HOURS_UNDER_CAP_FLOOR`.

    Refusals outrank the cap: a protected floor may exceed it. Under-cap roots are only
    statted. Report mode never creates a lock or writes the incident cache. Apply callers
    serialize on the directory inode (a zero-byte lock file on Windows), so a second cap
    pass remeasures after the first.

    ``open_run_max_age_seconds`` is :func:`classify_run_ledger`'s open-run bound, applied to the
    whole-run retirement pass.
    """
    if type(max_total_bytes) is not int or max_total_bytes <= 0:
        raise ValueError("max_total_bytes must be a positive integer")
    if (
        isinstance(min_age_seconds, bool)
        or not isinstance(min_age_seconds, (int, float))
        or min_age_seconds < MIN_AGE_HOURS_UNDER_CAP_FLOOR * 3600
    ):
        raise ValueError(
            f"min_age_seconds must be at least {MIN_AGE_HOURS_UNDER_CAP_FLOOR} hours"
        )
    _check_open_run_bound(open_run_max_age_seconds)

    def inventory():
        mains = []
        total = 0
        for path in directory.iterdir():
            if not (
                path.suffix == ".jsonl"
                or path.name.endswith((".spawns.ndjson", ".spawns.kept.ndjson"))
                or (
                    path.name.startswith(".spawn-compaction-") and path.suffix == ".tmp"
                )
            ):
                continue
            try:
                st = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
                if path.suffix == ".jsonl":
                    mains.append((st.st_mtime, path))
        return sorted(mains), total

    if not directory.is_dir():
        return CapOutcome(0, 0, {}, max_total_bytes)
    files, remaining = inventory()
    before = remaining
    if remaining <= max_total_bytes:
        return CapOutcome(before, remaining, {}, max_total_bytes)
    with ExitStack() as stack:
        if not dry_run:
            stack.enter_context(_directory_lock(directory))
            files, remaining = inventory()
            before = remaining
        outcomes = {}
        retirement_outcomes = {}
        compaction_outcomes = {}
        if not dry_run:
            outcomes.update(_cleanup_spawn_logs(directory))
            retirement_outcomes.update(outcomes)
            remaining -= sum(o.bytes_freed for o in outcomes.values())
        acks = None

        def lazy_acks():
            nonlocal acks
            if acks is None:
                acks = ack_index(directory)
            return acks

        retired = set()
        for _, path in files:
            if remaining <= max_total_bytes:
                break
            kwargs = dict(
                directory=directory,
                now=time.time(),
                max_age_seconds=min_age_seconds,
                protected_windows=protected_windows,
                acks=lazy_acks,
                open_run_max_age_seconds=open_run_max_age_seconds,
            )
            outcome = (
                classify_run_ledger(path, **kwargs)
                if dry_run
                else retire_run_ledger(path, **kwargs)
            )
            outcomes[path] = outcome
            retirement_outcomes[path] = outcome
            if outcome.status == RETIRED:
                remaining -= outcome.bytes_freed
                retired.add(path)
        for _, path in files:
            if remaining <= max_total_bytes:
                break
            if path in retired or not os.path.lexists(_spawn_paths(path)[0]):
                continue  # Legacy files have no compaction path.
            kwargs = dict(
                directory=directory,
                now=time.time(),
                protected_windows=protected_windows,
                acks=lazy_acks,
            )
            outcome = (
                classify_spawn_log(path, **kwargs)
                if dry_run
                else compact_spawn_log(path, **kwargs, _directory_locked=True)
            )
            outcomes[path] = outcome
            compaction_outcomes[path] = outcome
            if outcome.status in {COMPACTED, FILTERED}:
                remaining -= outcome.bytes_freed
        return CapOutcome(
            before,
            remaining,
            outcomes,
            max_total_bytes,
            retirement_outcomes,
            compaction_outcomes,
        )
