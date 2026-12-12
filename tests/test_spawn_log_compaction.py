"""Phase 2: all deletion targets are planted beneath tmp_path, never host state."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
from fleet_testkit import identity, ledger, residue, temproot

DAY = 86400
NOW = 2_000_000_000
AT = NOW - DAY


@pytest.fixture
def root(tmp_path, monkeypatch):
    directory = tmp_path / "ledger"
    directory.mkdir()
    monkeypatch.setattr(ledger.time, "time", lambda: NOW)
    monkeypatch.setattr(identity, "boot_id", lambda: "boot")
    return directory


class _OsWith:
    """``os`` as ledger sees it, with some functions replaced for this test only."""

    def __init__(self, **replaced):
        self.__dict__.update(replaced)

    def __getattr__(self, name):
        return getattr(os, name)


def run(root, name="run", *, closed=True, root_record=True, path=None):
    book = ledger.Ledger(name, root)
    book.append(
        "run_open",
        ts=AT,
        supervisor_pid=4321,
        supervisor_start_token="s",
        boot_id="boot",
        pid_ns="ns",
    )
    if root_record:
        book.append(
            "run_root",
            ts=AT,
            path=str(path) if path else None,
            owner=dict(pid=4322, start_token="c", boot_token="boot", pid_ns="ns"),
        )
    for intent, nodeid in (("keep", "named"), ("drop", "other")):
        book.append_spawn("spawn_intent", ts=AT, intent_id=intent, nodeid=nodeid)
        book.append_spawn(
            "spawn",
            ts=AT,
            intent_id=intent,
            nodeid=nodeid,
            pid=12,
            start_token=intent,
            handle_id=intent,
        )
    book.append_spawn("spawn_intent", ts=AT, intent_id="unpaired", nodeid="other")
    if closed:
        book.append("run_close", ts=AT, spawns=2, spawn_intents=3)
    os.utime(book.path, (AT, AT))
    return book


def cap(root, *, dry_run=False, limit=1, windows=()):
    return ledger.cap_run_ledgers(
        root,
        max_total_bytes=limit,
        min_age_seconds=7 * DAY,
        protected_windows=windows,
        dry_run=dry_run,
    )


def kept(book):
    return book.directory / f"{book.run_id}.spawns.kept.ndjson"


@pytest.mark.parametrize(
    "rule,status",
    [
        ("R1", "compacted"),
        ("R2", "compacted"),
        ("R3", "refused-open-run"),
        ("R4", "refused-no-root-record"),
        ("R5", "refused-root-present"),
        ("R6", "refused-root-unjudgeable"),
        ("R7", "refused-open-incident"),
        ("R8", "refused-protected-window"),
        ("R9", "refused-locked"),
        ("R10", "filtered"),
    ],
)
def test_decision_table(root, tmp_path, monkeypatch, rule, status):
    path = tmp_path / "run-root" if rule in {"R1", "R5", "R6"} else None
    if rule == "R5":
        path.mkdir()
    if rule == "R6":
        path = tmp_path / "missing-parent" / "run-root"
    book = run(root, closed=rule != "R3", root_record=rule != "R4", path=path)
    if rule == "R7":
        book.append("incident", incident_id="open")
    if rule == "R10":
        book.append("negative_control")
    monkeypatch.setattr(identity, "liveness", lambda *args: identity.Liveness.ALIVE)
    windows = (
        [ledger.ProtectedWindow(AT - 1, NOW + DAY, "held")] if rule == "R8" else []
    )
    calls = []
    real_unlink = os.unlink

    def unlink(path):
        calls.append(Path(path))
        real_unlink(path)

    monkeypatch.setattr(ledger, "os", _OsWith(unlink=unlink))
    fd = os.open(book.spawn_path, os.O_RDONLY) if rule == "R9" else None
    try:
        if fd is not None:
            ledger._lock_exclusive(fd)
        outcome = cap(root, windows=windows)
    finally:
        if fd is not None:
            os.close(fd)
    assert outcome.outcomes[book.path].status == status
    assert book.path.is_file()
    assert book.spawn_path.exists() == status.startswith("refused-")
    assert kept(book).exists() == (status == "filtered")
    if status.startswith("refused-"):
        assert calls == []
    else:
        assert calls == [book.spawn_path]


@pytest.mark.parametrize(
    "signal,filtered",
    [
        ("incident", True),
        ("incident_ack", True),
        ("teardown", True),
        ("run_lost", True),
        ("timeout", True),
        ("worker_lost", True),
        ("supervisor_shutdown", True),
        ("negative_control", True),
        ("residue", True),
        ("dead", True),
        ("explicit", False),
        ("context_exit", False),
        ("run_complete", False),
        ("fixture_teardown", False),
        ("violation", False),
    ],
)
def test_guard_signals(root, tmp_path, monkeypatch, signal, filtered):
    book = run(root, closed=signal != "dead", path=tmp_path / "run-gone")
    monkeypatch.setattr(identity, "liveness", lambda *args: identity.Liveness.DEAD)
    if signal in {"incident", "residue"}:
        target = (
            ledger.Ledger("residue-run-gone-test", root)
            if signal == "residue"
            else book
        )
        target.append("incident", incident_id="ack", groups=[{"nodeid": "named"}])
        target.append("incident_ack", incident_id="ack")
    elif signal != "dead":
        if signal in {"negative_control", "violation", "incident_ack"}:
            book.append(signal)
        else:
            book.append("reaped", reason=signal, nodeid="named")
    before = {p: p.read_bytes() for p in root.glob("*.jsonl")}
    outcome = cap(root)
    assert outcome.outcomes[book.path].status == (
        "filtered" if filtered else "compacted"
    )
    assert not book.spawn_path.exists()
    assert kept(book).exists() == filtered
    assert {p: p.read_bytes() for p in before} == before


@pytest.mark.parametrize("match", ["nodeid", "identity", "handle_id", "residue"])
def test_filter_exact_rows_and_merged_attribution(root, tmp_path, monkeypatch, match):
    book = run(root, path=tmp_path / "run-gone")
    group = (
        {"nodeid": "named"}
        if match in {"nodeid", "residue"}
        else (
            {"pid": 12, "start_token": "keep"}
            if match == "identity"
            else {"handle_id": "keep"}
        )
    )
    target = (
        ledger.Ledger("residue-run-gone-deep", root) if match == "residue" else book
    )
    target.append("incident", incident_id="a", groups=[group])
    target.append("incident_ack", incident_id="a")
    before = book.spawn_path.stat().st_size
    outcome = cap(root).outcomes[book.path]
    rows, bad = ledger.read_file(kept(book))
    assert not bad
    assert [(r["kind"], r["intent_id"]) for r in rows] == [
        ("spawn_intent", "keep"),
        ("spawn", "keep"),
        ("spawn_intent", "unpaired"),
    ]
    assert outcome.bytes_freed == before - kept(book).stat().st_size
    assert rows == [r for r in book.read()[0] if r["kind"] in {"spawn", "spawn_intent"}]
    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(root.parent))
    (attributed,) = temproot._attribute_groups(
        [{"pid": 12, "start_token": "keep", "cmd_digest_of": residue.DIGEST_OF_ARGV}],
        {"ledger_run_id": book.run_id},
    )
    assert attributed["nodeid"] == "named"
    assert attributed["attribution"] == "managed"


def test_main_bytes_metadata_and_cache_unchanged(root, monkeypatch):
    book = run(root)
    ledger.Ledger("latched", root).append("incident", incident_id="open")
    before_incidents = ledger.open_incidents(root)
    before = book.path.stat()
    digest = hashlib.sha256(book.path.read_bytes()).digest()
    cap(root)
    assert not book.spawn_path.exists()
    assert hashlib.sha256(book.path.read_bytes()).digest() == digest
    after = book.path.stat()
    assert (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)
    monkeypatch.setattr(ledger, "_fold", lambda *a: pytest.fail("cache reread"))
    assert ledger.open_incidents(root) == before_incidents


@pytest.mark.parametrize("file", ["main", "spawn"])
def test_writer_lock_refuses(root, file):
    book = run(root)
    path = book.path if file == "main" else book.spawn_path
    fd = os.open(path, os.O_RDONLY)
    try:
        ledger._lock_exclusive(fd)
        outcome = cap(root)
    finally:
        os.close(fd)
    assert outcome.outcomes[book.path].status == "refused-locked"
    assert book.path.exists() and book.spawn_path.exists()


@pytest.mark.parametrize("race", ["incident", "main_inode", "spawn_inode"])
def test_locked_recheck(root, monkeypatch, race):
    book = run(root)
    original = ledger.try_lock_exclusive
    calls = 0

    def lock(fd):
        nonlocal calls
        result = original(fd)
        calls += 1
        if calls == 2:
            if race == "incident":
                # This models a writer that finished just before the locks were taken.
                with book.path.open("ab") as handle:
                    handle.write(
                        b'{"kind":"incident","run_id":"run","incident_id":"late"}\n'
                    )
            else:
                path = book.path if race == "main_inode" else book.spawn_path
                replacement = root / "replacement"
                replacement.write_bytes(path.read_bytes())
                os.replace(replacement, path)
        return result

    monkeypatch.setattr(ledger, "try_lock_exclusive", lock)
    outcome = cap(root)
    assert outcome.outcomes[book.path].status == (
        "refused-open-incident" if race == "incident" else "refused-shape"
    )
    assert book.path.exists() and book.spawn_path.exists()


@pytest.mark.parametrize("file", ["main", "spawn"])
@pytest.mark.parametrize("fault", ["symlink", "unreadable"])
def test_shape_and_read_failure(root, tmp_path, monkeypatch, file, fault):
    book = run(root)
    path = book.path if file == "main" else book.spawn_path
    if fault == "symlink":
        target = tmp_path / "target"
        os.replace(path, target)
        path.symlink_to(target)
    else:
        original = Path.open

        def read(self, *args, **kwargs):
            if self == path:
                raise PermissionError("planted unreadable file")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", read)
    calls = []
    outcome = ledger.compact_spawn_log(
        book.path, directory=root, now=NOW, protected_windows=(), unlink=calls.append
    )
    assert outcome.status == (
        "refused-shape" if fault == "symlink" else "refused-unreadable"
    )
    assert calls == []
    assert path.exists()


@pytest.mark.parametrize("where", ["main", "residue"])
def test_open_incident_precedes_window(root, tmp_path, where):
    book = run(root, path=tmp_path / "run-gone")
    target = book if where == "main" else ledger.Ledger("residue-run-gone-extra", root)
    target.append("incident", incident_id="open")
    result = cap(root, windows=[ledger.ProtectedWindow(AT, NOW + DAY, "protected")])
    assert result.outcomes[book.path].status == "refused-open-incident"
    assert book.spawn_path.exists()


def test_report_does_not_create_lock_or_unlink(root, monkeypatch):
    book = run(root)
    before = {
        p: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes())
        for p in root.iterdir()
    }
    monkeypatch.setattr(ledger, "_lock_exclusive", lambda *a: pytest.fail("lock"))
    monkeypatch.setattr(ledger, "try_lock_exclusive", lambda *a: pytest.fail("lock"))
    monkeypatch.setattr(ledger, "os", _OsWith(unlink=lambda *a: pytest.fail("unlink")))
    outcome = cap(root, dry_run=True)
    assert outcome.outcomes[book.path].status == "compacted"
    assert outcome.remaining_bytes == book.path.stat().st_size
    assert {
        p: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes())
        for p in root.iterdir()
    } == before


def test_under_cap_only_stats(root, monkeypatch):
    book = run(root)
    size = book.path.stat().st_size + book.spawn_path.stat().st_size
    # Trip the ledger module's own read, lock and classify entry points. Patching
    # os.open / Path.open would trip on any unrelated file open in the same process
    # (the plugin, pytest itself), which made this test fail under the parallel gate.
    for name in (
        "read_file",
        "_parse",
        "try_lock_exclusive",
        "_lock_exclusive",
        "_directory_lock",
        "ack_index",
        "classify_run_ledger",
        "classify_spawn_log",
        "retire_run_ledger",
        "compact_spawn_log",
        "_cleanup_spawn_logs",
    ):
        monkeypatch.setattr(
            ledger, name, lambda *a, _n=name, **kw: pytest.fail(f"{_n} called")
        )
    outcome = cap(root, limit=size)
    assert outcome.before_bytes == outcome.remaining_bytes == size
    assert outcome.outcomes == {}


def test_retirement_then_compaction_oldest_first_stops_at_cap(root):
    old = run(root, "old")
    middle = run(root, "middle")
    new = run(root, "new")
    # Records as well as mtime must be old enough for age retirement.
    old.path.write_text(old.path.read_text().replace(str(AT), str(NOW - 10 * DAY)))
    os.utime(old.path, (NOW - 10 * DAY, NOW - 10 * DAY))
    os.utime(middle.path, (AT - 1, AT - 1))
    limit = (
        middle.path.stat().st_size
        + new.path.stat().st_size
        + new.spawn_path.stat().st_size
    )
    outcome = cap(root, limit=limit)
    assert list(outcome.outcomes) == [old.path, middle.path, new.path]
    assert outcome.outcomes[old.path].status == "retired"
    assert outcome.outcomes[middle.path].status == "compacted"
    assert not old.path.exists() and not old.spawn_path.exists()
    assert not middle.spawn_path.exists() and new.spawn_path.exists()
    assert outcome.remaining_bytes == limit


def test_existing_kept_and_crash_temporary(root, monkeypatch):
    book = run(root)
    saved = kept(book)
    saved.write_bytes(b"kept verbatim\n")
    before = saved.stat()
    temporary = root / ".spawn-compaction-abandoned.tmp"
    temporary.write_bytes(b"partial")
    original = Path.read_text

    def read(self, *args, **kwargs):
        if self in {saved, book.spawn_path}:
            pytest.fail("already filtered log read")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    cap(root)
    assert not temporary.exists() and not book.spawn_path.exists()
    assert saved.read_bytes() == b"kept verbatim\n"
    assert saved.stat() == before


def test_crash_before_rename_leaves_full_log(root, monkeypatch):
    book = run(root)
    book.append("negative_control")
    original = ledger.os.replace

    def crash(*args):
        assert list(root.glob(".spawn-compaction-*.tmp"))
        raise OSError("crash before rename")

    monkeypatch.setattr(ledger.os, "replace", crash)
    try:
        cap(root)
    except OSError:
        pass
    assert book.spawn_path.exists() and not kept(book).exists()
    assert list(root.glob(".spawn-compaction-*.tmp"))
    monkeypatch.setattr(ledger.os, "replace", original)
    # Refuse this run on the recovery pass, so only the dead pass's temp is swept.
    book.append("incident", incident_id="open")
    cap(root)
    assert book.spawn_path.exists()
    assert not list(root.glob(".spawn-compaction-*.tmp"))


def test_filter_report_matches_apply_without_allocating(root, monkeypatch):
    book = run(root)
    book.append("reaped", reason="timeout", handle_id="keep")
    before = {p: p.read_bytes() for p in root.iterdir()}
    report = cap(root, dry_run=True)
    assert {p: p.read_bytes() for p in root.iterdir()} == before
    assert report.outcomes[book.path].status == "filtered"
    assert not list(root.glob(".spawn-compaction-*.tmp"))
    applied = cap(root)
    assert applied.remaining_bytes == report.remaining_bytes
    assert (
        applied.outcomes[book.path].bytes_freed
        == report.outcomes[book.path].bytes_freed
    )
    assert applied.remaining_bytes == sum(p.stat().st_size for p in root.iterdir())


@pytest.mark.parametrize("target", ["root", "parent", "residue"])
def test_unjudgeable_root_or_residue_refuses_without_unlink(
    root, tmp_path, monkeypatch, target
):
    scratch = tmp_path / "run-gone"
    book = run(root, path=scratch)
    residue_path = root / "residue-run-gone-deep.jsonl"
    if target == "residue":
        ledger.Ledger("residue-run-gone-deep", root).append(
            "incident", incident_id="hidden"
        )
    original_stat, original_open = Path.lstat, Path.open

    def lstat(self, *args, **kwargs):
        if (
            self == (scratch if target == "root" else scratch.parent)
            and target != "residue"
        ):
            raise PermissionError("planted hidden root or parent")
        return original_stat(self, *args, **kwargs)

    def opening(self, *args, **kwargs):
        if target == "residue" and self == residue_path:
            raise PermissionError("planted hidden residue")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(Path, "open", opening)
    calls = []
    result = ledger.compact_spawn_log(
        book.path, directory=root, now=NOW, unlink=calls.append
    )
    assert result.status == (
        "refused-unreadable" if target == "residue" else "refused-root-unjudgeable"
    )
    assert calls == []
    assert book.path.exists() and book.spawn_path.exists()


def test_atomic_filter_publication_and_directory_lock(root, monkeypatch):
    book = run(root)
    book.append("negative_control")
    events = []
    original_sync, original_replace, original_unlink = os.fsync, os.replace, os.unlink

    def fsync(fd):
        events.append("sync")
        return original_sync(fd)

    def replace(source, destination):
        assert Path(source).parent == root
        assert Path(source).name.startswith(".")
        assert not str(source).endswith((".jsonl", ".ndjson"))
        assert destination == kept(book)
        assert events == ["sync"]
        fd = os.open(root, os.O_RDONLY)
        try:
            assert not ledger.try_lock_exclusive(fd), (
                "directory lock held through rename"
            )
        finally:
            os.close(fd)
        events.append("rename")
        return original_replace(source, destination)

    def unlink(path):
        assert path == book.spawn_path and kept(book).exists()
        assert events == ["sync", "rename"]
        events.append("unlink")
        return original_unlink(path)

    monkeypatch.setattr(ledger.os, "fsync", fsync)
    monkeypatch.setattr(ledger.os, "replace", replace)
    # The direct entry point must hold its own directory lock as well as cap's path.
    result = ledger.compact_spawn_log(book.path, directory=root, now=NOW, unlink=unlink)
    assert result.status == "filtered"
    assert events == ["sync", "rename", "unlink", "sync"]


def test_main_never_opened_for_writing(root, monkeypatch):
    book = run(root)
    book.append("negative_control")
    original = os.open
    observed = []

    def opening(path, flags, *args, **kwargs):
        if Path(path) == book.path:
            assert not flags & (
                os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            )
            observed.append(flags)
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(ledger.os, "open", opening)
    cap(root)
    assert observed and kept(book).exists()


def test_reader_keeps_full_records_opened_before_unlink(root, monkeypatch):
    book = run(root)
    expected = ledger.read_file(book.spawn_path)[0]
    original = ledger.read_file

    def read_then_unlink(path):
        records = original(path)
        if path == book.spawn_path:
            assert book.spawn_path.is_file()
            book.spawn_path.unlink()
        return records

    monkeypatch.setattr(ledger, "read_file", read_then_unlink)
    assert [
        r for r in book.read()[0] if r["kind"] in {"spawn", "spawn_intent"}
    ] == expected


@pytest.mark.parametrize("file", ["main", "spawn"])
def test_other_process_writer_lock(root, file):
    import subprocess
    import sys
    from fleet_testkit import policy

    book = run(root)
    target = book.path if file == "main" else book.spawn_path
    source = (
        "import os,sys\nfrom fleet_testkit import ledger\n"
        "fd = os.open(sys.argv[1], os.O_RDONLY)\n"
        "ledger._lock_exclusive(fd)\n"
        "print('locked', flush=True)\n"
        "sys.stdin.read()\n"
        "os.close(fd)\n"
    )
    with policy.sanctioned():
        process = subprocess.Popen(
            [sys.executable, "-c", source, str(target)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
    try:
        assert process.stdout.readline().strip() == "locked"
        outcome = cap(root)
        assert outcome.outcomes[book.path].status == "refused-locked"
        assert book.path.exists() and book.spawn_path.exists()
    finally:
        process.communicate(input="", timeout=10)
    assert process.returncode == 0
