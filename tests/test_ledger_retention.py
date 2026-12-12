"""The run-ledger retirement choke point .

Every ledger here is written by the real :class:`fleet_testkit.ledger.Ledger` under
``tmp_path``. Every arm but one drives :func:`retire_run_ledger` with a recording ``unlink``, so
"refused" is measured as "the unlink was never reached", not inferred from the status word.
The one arm that uses the real ``os.unlink`` does so on a file under ``tmp_path``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from fleet_testkit import ledger, residue, temproot
from fleet_testkit import plugin as plugin_module

DAY = 86_400.0
NOW = 2_000_000_000.0
MAX_AGE = 7 * DAY
OLD = NOW - 30 * DAY


class RecordingUnlink:
    def __init__(self) -> None:
        self.calls: list[Path] = []

    def __call__(self, path: Path) -> None:
        self.calls.append(path)


def _write_run(
    directory: Path,
    run_id: str,
    *,
    at: float,
    incident: str | None = None,
    acked: bool = False,
) -> Path:
    run = ledger.Ledger(run_id, directory)
    run.append("run_open", ts=at)
    run.append("spawn", ts=at + 1, cmd_digest="0" * 16)
    if incident is not None:
        run.append("incident", ts=at + 2, incident_id=incident)
        if acked:
            run.append("incident_ack", ts=at + 3, incident_id=incident, actor={})
    run.append("run_close", ts=at + 4)
    os.utime(run.path, (at + 4, at + 4))
    return run.path


def _retire(path: Path, directory: Path, *, windows=(), unlink=None, now: float = NOW):
    return ledger.retire_run_ledger(
        path,
        directory=directory,
        now=now,
        max_age_seconds=MAX_AGE,
        protected_windows=list(windows),
        acks=ledger.ack_index(directory),
        unlink=unlink if unlink is not None else RecordingUnlink(),
    )


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    path = tmp_path / "ledger"
    path.mkdir()
    return path


def test_given_an_old_clean_run_when_retired_then_it_is_unlinked_and_its_size_reported(
    directory: Path,
) -> None:
    path = _write_run(directory, "old-clean", at=OLD)
    size = path.stat().st_size

    outcome = _retire(path, directory, unlink=os.unlink)

    assert outcome.status == ledger.RETIRED
    assert outcome.bytes_freed == size > 0
    assert not path.exists()


def test_given_an_old_run_with_an_acked_incident_when_retired_then_the_unlink_is_called(
    directory: Path,
) -> None:
    path = _write_run(directory, "acked", at=OLD, incident="i-1", acked=True)
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, unlink=unlink)

    assert outcome.status == ledger.RETIRED
    assert unlink.calls == [path]


@pytest.mark.parametrize("age_days", [30.0, 3650.0])
def test_given_an_open_incident_when_retired_at_any_age_then_it_is_refused_with_zero_unlinks(
    directory: Path, age_days: float
) -> None:
    path = _write_run(directory, "latched", at=NOW - age_days * DAY, incident="i-open")
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, unlink=unlink)

    assert outcome.status == ledger.REFUSED_OPEN_INCIDENT
    assert "i-open" in outcome.reason
    assert unlink.calls == []


def test_given_an_ack_for_another_runs_incident_when_retired_then_the_open_incident_still_refuses(
    directory: Path,
) -> None:
    """The ack key is ``run_id:incident_id``: an ack with the same id under another run is not it."""
    path = _write_run(directory, "latched", at=OLD, incident="i-shared")
    _write_run(directory, "other", at=OLD, incident="i-shared", acked=True)
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, unlink=unlink)

    assert outcome.status == ledger.REFUSED_OPEN_INCIDENT
    assert unlink.calls == []


@pytest.mark.parametrize("age_days", [30.0, 3650.0])
def test_given_a_run_inside_a_live_protected_window_when_retired_then_it_is_refused_naming_the_reason(
    directory: Path, age_days: float
) -> None:
    at = NOW - age_days * DAY
    path = _write_run(directory, "protected", at=at)
    window = ledger.ProtectedWindow(
        start=at + 2, end=NOW + DAY, reason="one-week incident read"
    )
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, windows=[window], unlink=unlink)

    assert outcome.status == ledger.REFUSED_PROTECTED_WINDOW
    assert outcome.reason == "one-week incident read"
    assert unlink.calls == []


@pytest.mark.parametrize("ended_ago", [0.0, 1.0, DAY])
def test_given_an_old_run_inside_a_window_that_has_expired_when_retired_then_it_is_unlinked(
    directory: Path, ended_ago: float
) -> None:
    """A window whose end is at or before ``now`` protects nothing, as documented.

    The window covers every record of the run, so only the end-versus-now comparison can
    release it; at base an expired window held its files forever.
    """
    path = _write_run(directory, "expired", at=OLD)
    window = ledger.ProtectedWindow(
        start=OLD - DAY, end=NOW - ended_ago, reason="one-week incident read"
    )
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, windows=[window], unlink=unlink)

    assert outcome.status == ledger.RETIRED
    assert unlink.calls == [path]


def test_given_a_window_ending_just_after_now_when_retired_then_it_still_protects(
    directory: Path,
) -> None:
    path = _write_run(directory, "edge", at=OLD)
    window = ledger.ProtectedWindow(start=OLD - DAY, end=NOW + 1, reason="last second")
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, windows=[window], unlink=unlink)

    assert outcome.status == ledger.REFUSED_PROTECTED_WINDOW
    assert unlink.calls == []


def test_given_an_expired_and_a_live_window_when_checked_then_only_the_live_one_is_active() -> (
    None
):
    expired = ledger.ProtectedWindow(start=OLD, end=NOW, reason="past")
    live = ledger.ProtectedWindow(start=OLD, end=NOW + 1, reason="current")

    assert not expired.active(NOW)
    assert live.active(NOW)


def test_given_a_window_whose_end_is_not_after_its_start_when_built_then_it_raises() -> (
    None
):
    with pytest.raises(ValueError, match="not after start"):
        ledger.ProtectedWindow(start=NOW, end=NOW, reason="empty")


def test_given_a_young_run_when_retired_then_it_is_refused_young(
    directory: Path,
) -> None:
    path = _write_run(directory, "young", at=NOW - DAY)
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, unlink=unlink)

    assert outcome.status == ledger.REFUSED_YOUNG
    assert unlink.calls == []


def test_given_old_records_in_a_recently_touched_file_when_retired_then_it_is_refused_young(
    directory: Path,
) -> None:
    """The newest instant is the LATER of st_mtime and the latest ts, so mtime alone can keep it."""
    path = _write_run(directory, "touched", at=OLD)
    os.utime(path, (NOW - 60, NOW - 60))
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, unlink=unlink)

    assert outcome.status == ledger.REFUSED_YOUNG
    assert unlink.calls == []


def test_given_a_recent_record_in_an_old_mtime_file_when_retired_then_it_is_refused_young(
    directory: Path,
) -> None:
    """An old-mtime file is still read, and its latest record ts can keep it."""
    path = _write_run(directory, "late-record", at=OLD)
    ledger.Ledger("late-record", directory).append("violation", ts=NOW - 60)
    os.utime(path, (OLD, OLD))
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, unlink=unlink)

    assert outcome.status == ledger.REFUSED_YOUNG
    assert "newest instant" in outcome.reason, "the verdict came from the records"
    assert "not read" not in outcome.reason
    assert unlink.calls == []


def _classify(path: Path, directory: Path, *, acks: set[str] | None = None):
    return ledger.classify_run_ledger(
        path,
        directory=directory,
        now=NOW,
        max_age_seconds=MAX_AGE,
        protected_windows=[],
        acks=set() if acks is None else acks,
    )


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads a mode-0 file"
)
def test_given_a_young_mtime_when_classified_then_it_is_refused_young_without_reading(
    directory: Path,
) -> None:
    """A young st_mtime answers refused-young before the read, so a mode-0 file is young."""
    path = _write_run(directory, "young-locked", at=NOW - DAY)
    unlink = RecordingUnlink()
    path.chmod(0o000)
    try:
        classified = _classify(path, directory)
        retired = ledger.retire_run_ledger(
            path,
            directory=directory,
            now=NOW,
            max_age_seconds=MAX_AGE,
            protected_windows=[],
            acks=set(),
            unlink=unlink,
        )
    finally:
        path.chmod(0o600)

    assert classified.status == ledger.REFUSED_YOUNG, classified.reason
    assert "not read" in classified.reason
    assert retired.status == ledger.REFUSED_YOUNG
    assert unlink.calls == []


def test_given_a_young_mtime_and_unparsable_content_when_classified_then_the_reason_says_not_read(
    directory: Path,
) -> None:
    """The verdict does not depend on content the classifier never looked at."""
    path = directory / "garbage.jsonl"
    path.write_text("this is not jsonl\n", encoding="utf-8")
    os.utime(path, (NOW - 60, NOW - 60))

    outcome = _classify(path, directory)

    assert outcome.status == ledger.REFUSED_YOUNG
    assert "not read" in outcome.reason


def test_given_a_young_file_with_an_open_incident_when_classified_then_it_is_kept_as_refused_young(
    directory: Path,
) -> None:
    """The young-file rule's cost, pinned: the young file is kept, under the young verdict rather than the latch.

    The old arm of the same latch is
    ``test_given_an_open_incident_when_retired_at_any_age_then_it_is_refused_with_zero_unlinks``,
    whose fixture sets st_mtime explicitly 30 and 3650 days back.
    """
    path = _write_run(directory, "young-latched", at=NOW - DAY, incident="i-young")
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, unlink=unlink)

    assert outcome.status == ledger.REFUSED_YOUNG, outcome.reason
    assert "not read" in outcome.reason
    assert unlink.calls == []
    assert path.is_file()


def _symlink(directory: Path, tmp_path: Path) -> Path:
    target = _write_run(tmp_path, "target", at=OLD)
    link = directory / "link.jsonl"
    link.symlink_to(target)
    return link


def _subdirectory(directory: Path, tmp_path: Path) -> Path:
    path = directory / "nested.jsonl"
    path.mkdir()
    return path


def _elsewhere(directory: Path, tmp_path: Path) -> Path:
    other = tmp_path / "elsewhere"
    other.mkdir()
    return _write_run(other, "stray", at=OLD)


def _nested_file(directory: Path, tmp_path: Path) -> Path:
    sub = directory / "sub"
    sub.mkdir()
    return _write_run(sub, "deep", at=OLD)


def _wrong_suffix(directory: Path, tmp_path: Path) -> Path:
    path = directory / "notes.txt"
    path.write_text('{"kind": "run_open", "ts": 1}\n', encoding="utf-8")
    os.utime(path, (OLD, OLD))
    return path


@pytest.mark.parametrize(
    "build", [_symlink, _subdirectory, _elsewhere, _nested_file, _wrong_suffix]
)
def test_given_a_path_that_is_not_a_regular_jsonl_in_directory_when_retired_then_refused_shape(
    directory: Path, tmp_path: Path, build
) -> None:
    path = build(directory, tmp_path)
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, unlink=unlink)

    assert outcome.status == ledger.REFUSED_SHAPE
    assert unlink.calls == []
    assert os.path.lexists(path)


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads a mode-0 file"
)
def test_given_an_unreadable_file_when_retired_then_it_is_refused_unreadable(
    directory: Path,
) -> None:
    path = _write_run(directory, "locked", at=OLD)
    unlink = RecordingUnlink()
    path.chmod(0o000)
    try:
        outcome = _retire(path, directory, unlink=unlink)
    finally:
        path.chmod(0o600)

    assert outcome.status == ledger.REFUSED_UNREADABLE
    assert unlink.calls == []


def test_given_a_torn_final_line_when_classified_then_the_parsed_records_still_decide(
    directory: Path,
) -> None:
    path = _write_run(directory, "torn", at=OLD)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"kind": "spawn", "ts": ')
    os.utime(path, (OLD + 4, OLD + 4))
    records, quarantined = ledger.read_file(path)
    assert quarantined, "the fixture must carry a line the readers quarantine"
    inside = ledger.ProtectedWindow(start=OLD, end=NOW + DAY, reason="first record")
    unlink = RecordingUnlink()

    held = _retire(path, directory, windows=[inside], unlink=unlink)
    outcome = _retire(path, directory, unlink=unlink)

    assert held.status == ledger.REFUSED_PROTECTED_WINDOW
    assert outcome.status == ledger.RETIRED
    assert unlink.calls == [path]


def test_given_every_eligible_file_retired_when_incidents_are_read_then_the_open_set_is_unchanged(
    directory: Path,
) -> None:
    _write_run(directory, "clean-old", at=OLD)
    _write_run(directory, "acked-old", at=OLD, incident="i-a", acked=True)
    _write_run(directory, "open-old", at=OLD, incident="i-b")
    _write_run(directory, "open-young", at=NOW - 60, incident="i-c")
    _write_run(directory, "clean-young", at=NOW - 60)
    before = ledger.open_incidents(directory)
    acks = ledger.ack_index(directory)

    outcomes = {
        path.name: ledger.retire_run_ledger(
            path,
            directory=directory,
            now=NOW,
            max_age_seconds=MAX_AGE,
            protected_windows=[],
            acks=acks,
        )
        for path in sorted(directory.glob("*.jsonl"))
    }

    assert {name for name, o in outcomes.items() if o.status == ledger.RETIRED} == {
        "clean-old.jsonl",
        "acked-old.jsonl",
    }
    assert ledger.open_incidents(directory) == before
    assert [i["incident_id"] for i in before] == ["i-b", "i-c"]


def test_given_no_acks_passed_when_retired_then_the_directory_acks_are_read_in_the_call(
    directory: Path,
) -> None:
    path = _write_run(directory, "acked", at=OLD, incident="i-1", acked=True)
    unlink = RecordingUnlink()

    outcome = ledger.retire_run_ledger(
        path,
        directory=directory,
        now=NOW,
        max_age_seconds=MAX_AGE,
        protected_windows=[],
        unlink=unlink,
    )

    assert outcome.status == ledger.RETIRED
    assert unlink.calls == [path]


# The acknowledgement index is read lazily, only when an OLD file carries an
# incident record (child F measured 5.48 GB of a 6.1 GB tick in ack_index alone).


class CountingAcks:
    """A zero-argument acks source that counts how often it is resolved."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.calls = 0

    def __call__(self) -> set[str]:
        self.calls += 1
        return ledger.ack_index(self.directory)


@pytest.fixture
def counted_index(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Count every read of the directory-wide index, letting the real read run."""
    calls: list[Path] = []
    real = ledger.ack_index

    def counting(directory: Path) -> set[str]:
        calls.append(directory)
        return real(directory)

    monkeypatch.setattr(ledger, "ack_index", counting)
    return calls


def test_given_young_and_old_clean_files_when_retired_with_lazy_acks_then_the_index_is_never_read(
    directory: Path, counted_index: list[Path]
) -> None:
    clean_old = _write_run(directory, "clean-old", at=OLD)
    young_latched = _write_run(directory, "young-latched", at=NOW - DAY, incident="i-y")
    source = CountingAcks(directory)
    unlink = RecordingUnlink()

    outcomes = [
        ledger.retire_run_ledger(
            path,
            directory=directory,
            now=NOW,
            max_age_seconds=MAX_AGE,
            protected_windows=[],
            acks=acks,
            unlink=unlink,
        )
        for path in (clean_old, young_latched)
        for acks in (None, source)
    ]

    assert [o.status for o in outcomes] == [
        ledger.RETIRED,
        ledger.RETIRED,
        ledger.REFUSED_YOUNG,
        ledger.REFUSED_YOUNG,
    ]
    assert counted_index == [], (
        "acks=None must not read the index for a file without one"
    )
    assert source.calls == 0
    assert unlink.calls == [clean_old, clean_old]


def test_given_an_old_acked_incident_when_retired_with_a_callable_then_it_is_retired_after_one_resolve(
    directory: Path,
) -> None:
    path = _write_run(directory, "acked", at=OLD, incident="i-1", acked=True)
    source = CountingAcks(directory)
    unlink = RecordingUnlink()

    outcome = ledger.retire_run_ledger(
        path,
        directory=directory,
        now=NOW,
        max_age_seconds=MAX_AGE,
        protected_windows=[],
        acks=source,
        unlink=unlink,
    )

    assert outcome.status == ledger.RETIRED, outcome.reason
    assert source.calls == 1
    assert unlink.calls == [path]


def test_given_an_old_file_with_an_acked_and_an_open_incident_when_classified_lazily_then_one_resolve_refuses(
    directory: Path, counted_index: list[Path]
) -> None:
    """Two incident records in one call resolve the index once; the second is the open one."""
    run = ledger.Ledger("latched", directory)
    run.append("incident", ts=OLD, incident_id="i-1")
    run.append("incident_ack", ts=OLD + 1, incident_id="i-1", actor={})
    run.append("incident", ts=OLD + 2, incident_id="i-2")
    os.utime(run.path, (OLD + 2, OLD + 2))
    source = CountingAcks(directory)

    by_callable = _classify(run.path, directory, acks=source)
    by_default = ledger.classify_run_ledger(
        run.path,
        directory=directory,
        now=NOW,
        max_age_seconds=MAX_AGE,
        protected_windows=[],
        acks=None,
    )

    assert by_callable.status == by_default.status == ledger.REFUSED_OPEN_INCIDENT
    assert "i-2" in by_callable.reason
    assert source.calls == 1
    assert counted_index == [directory, directory], (
        "one read for the callable's own resolve, one for acks=None"
    )


def test_unfinished_run_retains_attribution_at_any_age(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ledger.Ledger("unfinished", directory)
    run.append("run_open", ts=OLD)
    run.append("spawn", ts=OLD, cmd_digest="0" * 16, nodeid="test_owner")
    os.utime(run.path, (OLD, OLD))
    before = run.path.read_bytes()

    outcome = _retire(run.path, directory, unlink=os.unlink)

    assert outcome.status == ledger.REFUSED_OPEN_RUN
    assert run.path.read_bytes() == before
    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(directory.parent))
    (attributed,) = temproot._attribute_groups(
        [{"cmd_digest": "0" * 16, "cmd_digest_of": residue.DIGEST_OF_ARGV}],
        {"ledger_run_id": "unfinished"},
    )
    assert attributed["nodeid"] == "test_owner"
    assert attributed["attribution"] == temproot.ATTRIBUTED_MANAGED


def test_incident_appended_between_classification_and_unlink_is_retained(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_run(directory, "changed", at=OLD)
    original = ledger.try_lock_exclusive

    def append_then_lock(fd):
        ledger.Ledger("changed", directory).append(
            "incident", ts=OLD, incident_id="late"
        )
        os.utime(path, (OLD, OLD))
        return original(fd)

    monkeypatch.setattr(ledger, "try_lock_exclusive", append_then_lock)

    outcome = _retire(path, directory, unlink=os.unlink)

    assert outcome.status == ledger.REFUSED_OPEN_INCIDENT
    assert path.is_file()


def test_ledger_with_active_writer_is_not_retired(directory: Path) -> None:
    path = _write_run(directory, "writer", at=OLD)
    fd = os.open(path, os.O_RDWR)
    try:
        ledger._lock_exclusive(fd)
        outcome = _retire(path, directory, unlink=os.unlink)
    finally:
        os.close(fd)

    assert outcome.status == ledger.REFUSED_OPEN_RUN
    assert path.is_file()


def test_cap_reports_unreclaimable_floor_without_clearing_latch(
    directory: Path,
) -> None:
    at = time.time() - 3 * DAY
    _write_run(directory, "acked", at=at, incident="acked", acked=True)
    protected = _write_run(directory, "latched", at=at, incident="open")
    before = ledger.open_incidents(directory)

    outcome = ledger.cap_run_ledgers(
        directory, max_total_bytes=1, min_age_seconds=DAY, dry_run=False
    )

    assert outcome.remaining_bytes == protected.stat().st_size > outcome.limit_bytes
    assert ledger.open_incidents(directory) == before
    assert not (directory / "acked.jsonl").exists()


def test_pytest_run_never_retires_a_planted_ledger_whatever_the_cap(nested) -> None:
    """A test or push-gate run starts against a state directory that may not be its own.

    Retiring ledger files is the storage tick's job, started by an operator or a scheduler.
    A pytest session must leave a planted old, closed, over-cap ledger alone, and must not
    reach either deletion entry point at all.
    """
    root = nested.state_dir / "ledger"
    old = _write_run(root, "old-closed", at=time.time() - 30 * DAY)
    marker = nested.state_dir / "deletion-attempts"
    nested.write(
        "conftest.py",
        "from pathlib import Path\nfrom fleet_testkit import ledger\n"
        f"marker = Path({str(marker)!r})\n"
        "def trip(*args, **kwargs):\n"
        "    marker.write_text('called')\n"
        "    raise AssertionError('a pytest run reached a ledger deletion entry point')\n"
        "ledger.cap_run_ledgers = trip\n"
        "ledger.retire_run_ledger = trip\n"
        "ledger.compact_spawn_log = trip\n"
        "ledger._cleanup_spawn_logs = trip\n",
    )
    nested.write("test_probe.py", "def test_probe():\n    assert True\n")

    result = nested.run("test_probe.py", "-q")

    assert result.returncode == 0, result.output
    assert old.exists()
    assert not marker.exists()


def test_plugin_source_has_no_ledger_deletion_call() -> None:
    """Structural twin of the run above: the plugin module cannot name a deleter."""
    source = Path(plugin_module.__file__).read_text(encoding="utf-8")
    for name in (
        "cap_run_ledgers",
        "retire_run_ledger",
        "compact_spawn_log",
        "_cleanup_spawn_logs",
        "configured_ledger_cap",
    ):
        assert name not in source


def test_cap_requires_a_floor_of_at_least_one_day(directory: Path) -> None:
    path = _write_run(directory, "closed", at=time.time() - 30 * DAY)
    for bad in (0, 3600.0, DAY - 1, True, None):
        with pytest.raises(ValueError, match="at least"):
            ledger.cap_run_ledgers(
                directory, max_total_bytes=1, min_age_seconds=bad, dry_run=False
            )
    assert path.exists()


def test_cap_keeps_a_closed_run_younger_than_its_floor(directory: Path) -> None:
    young = _write_run(directory, "young", at=time.time() - 2 * DAY)
    old = _write_run(directory, "old", at=time.time() - 9 * DAY)

    outcome = ledger.cap_run_ledgers(
        directory, max_total_bytes=1, min_age_seconds=7 * DAY, dry_run=False
    )

    assert young.exists() and not old.exists()
    assert outcome.remaining_bytes == young.stat().st_size > outcome.limit_bytes
    assert outcome.outcomes[young].status == ledger.REFUSED_YOUNG


@pytest.mark.parametrize("variant", ["full", "kept", "both", "locked", "refused"])
def test_retirement_takes_spawn_files_first(directory, variant):
    path = _write_run(
        directory, "split", at=OLD, incident="open" if variant == "refused" else None
    )
    book = ledger.Ledger("split", directory)
    full = book.spawn_path
    saved = directory / "split.spawns.kept.ndjson"
    if variant != "kept":
        book.append_spawn("spawn", ts=OLD)
    if variant in {"kept", "both"}:
        saved.write_text('{"kind":"spawn"}\n')
    sides = [p for p in (full, saved) if p.exists()]
    size = sum(p.stat().st_size for p in [path, *sides])
    calls = []

    def unlink(target):
        calls.append(target)
        os.unlink(target)

    fd = os.open(full, os.O_RDONLY) if variant == "locked" else None
    try:
        if fd is not None:
            ledger._lock_exclusive(fd)
        outcome = _retire(path, directory, unlink=unlink)
    finally:
        if fd is not None:
            os.close(fd)
    if variant in {"locked", "refused"}:
        assert calls == []
        assert all(p.exists() for p in [path, *sides])
    else:
        assert outcome.status == ledger.RETIRED
        assert outcome.bytes_freed == size
        assert calls == [*sides, path]


@pytest.mark.parametrize(
    "supervisor,controller",
    [
        ("DEAD", "DEAD"),
        ("ALIVE", "DEAD"),
        ("DEAD", "ALIVE"),
        ("UNKNOWN", "DEAD"),
        ("DEAD", "UNKNOWN"),
    ],
)
def test_unclosed_owners_for_retirement_and_compaction(
    directory, monkeypatch, supervisor, controller
):
    from fleet_testkit import identity

    book = ledger.Ledger("dead-run", directory)
    book.append(
        "run_open",
        ts=OLD,
        supervisor_pid=101,
        supervisor_start_token="s",
        boot_id="boot",
        pid_ns="ns",
    )
    book.append(
        "run_root",
        ts=OLD,
        path=None,
        owner=dict(pid=102, start_token="c", boot_token="boot", pid_ns="ns"),
    )
    book.append_spawn("spawn_intent", ts=OLD, intent_id="unpaired")
    os.utime(book.path, (OLD, OLD))
    seen = []

    def liveness(pid, token, boot, ns):
        seen.append((pid, token, boot, ns))
        return identity.Liveness(supervisor if pid == 101 else controller)

    monkeypatch.setattr(identity, "boot_id", lambda: "boot")
    monkeypatch.setattr(identity, "liveness", liveness)
    calls = RecordingUnlink()
    compacted = ledger.compact_spawn_log(
        book.path, directory=directory, now=NOW, protected_windows=(), unlink=calls
    )
    retired = _retire(book.path, directory, unlink=calls)
    over = supervisor == controller == "DEAD"
    assert compacted.status == ("filtered" if over else ledger.REFUSED_OPEN_RUN)
    assert retired.status == (ledger.RETIRED if over else ledger.REFUSED_OPEN_RUN)
    assert (101, "s", "boot", "ns") in seen
    if over:
        assert (102, "c", "boot", "ns") in seen
    else:
        assert calls.calls == []


@pytest.mark.parametrize(
    "case", ["reboot", "recycled", "same", "namespace", "missing_token", "missing_root"]
)
def test_unclosed_real_identity_ladder(directory, monkeypatch, case):
    from fleet_testkit import identity

    book = ledger.Ledger("identity", directory)
    book.append(
        "run_open",
        ts=OLD,
        supervisor_pid=111,
        supervisor_start_token=None if case == "missing_token" else "old",
        boot_id="previous" if case == "reboot" else "boot",
        pid_ns="other" if case == "namespace" else "ns",
    )
    if case != "missing_root":
        book.append(
            "run_root",
            ts=OLD,
            path=None,
            owner=dict(pid=112, start_token="old", boot_token="boot", pid_ns="ns"),
        )
    book.append_spawn("spawn_intent", ts=OLD, intent_id="unpaired")
    os.utime(book.path, (OLD, OLD))
    monkeypatch.setattr(identity, "boot_id", lambda: "boot")
    monkeypatch.setattr(identity, "pid_namespace", lambda: "ns")
    signals = []

    def probe(pid, sig):
        if case == "reboot":
            pytest.fail("reboot consulted process table")
        signals.append((pid, sig))

    monkeypatch.setattr(identity.os, "kill", probe)
    monkeypatch.setattr(
        identity, "start_token", lambda pid: "new" if case == "recycled" else "old"
    )
    outcome = _retire(book.path, directory)
    assert outcome.status == (
        ledger.RETIRED if case in {"reboot", "recycled"} else ledger.REFUSED_OPEN_RUN
    )
    assert all(sig == 0 for _, sig in signals)


@pytest.mark.parametrize("acked", [False, True])
def test_residue_retires_only_after_root_gone_and_incidents_acked(
    directory, tmp_path, acked
):
    root = tmp_path / "run-residue"
    root.mkdir()
    book = ledger.Ledger("residue-run-residue", directory)
    book.append("run_root", ts=OLD, path=str(root))
    book.append("incident", ts=OLD, incident_id="leak")
    if acked:
        book.append("incident_ack", ts=OLD, incident_id="leak")
    os.utime(book.path, (OLD, OLD))
    calls = RecordingUnlink()
    present = _retire(book.path, directory, unlink=calls)
    assert present.status != ledger.RETIRED
    assert calls.calls == []
    assert root.is_dir() and not list(root.iterdir())
    root.rmdir()
    absent = _retire(book.path, directory, unlink=calls)
    assert absent.status == (ledger.RETIRED if acked else ledger.REFUSED_OPEN_INCIDENT)
    assert calls.calls == ([book.path] if acked else [])


@pytest.mark.parametrize("locked", [False, True])
def test_cap_cleans_orphan_spawn_logs_under_locks(directory, locked):
    orphan = directory / "gone.spawns.ndjson"
    orphan.write_text('{"kind":"spawn"}\n')
    saved = directory / "gone.spawns.kept.ndjson"
    saved.write_text('{"kind":"spawn_intent"}\n')
    size = orphan.stat().st_size + saved.stat().st_size
    fd = os.open(orphan, os.O_RDONLY) if locked else None
    try:
        if fd is not None:
            ledger._lock_exclusive(fd)
        report = ledger.cap_run_ledgers(
            directory, max_total_bytes=1, min_age_seconds=DAY
        )
        assert report.before_bytes == size
        assert orphan.exists() and saved.exists()
        outcome = ledger.cap_run_ledgers(
            directory, max_total_bytes=1, min_age_seconds=DAY, dry_run=False
        )
    finally:
        if fd is not None:
            os.close(fd)
    assert orphan.exists() == locked
    assert not saved.exists()
    assert outcome.remaining_bytes == (orphan.stat().st_size if locked else 0)


def _open_legacy_run(directory: Path, run_id: str, *, at: float) -> Path:
    """A pre-2026-11-07 run: ``run_open`` with no pid namespace and no ``run_root``."""
    run = ledger.Ledger(run_id, directory)
    run.append("run_open", ts=at)
    run.append("spawn", ts=at + 1, cmd_digest="0" * 16)
    os.utime(run.path, (at + 1, at + 1))
    return run.path


def _retire_bounded(path: Path, directory: Path, *, bound: float, unlink=None):
    return ledger.retire_run_ledger(
        path,
        directory=directory,
        now=NOW,
        max_age_seconds=MAX_AGE,
        protected_windows=[],
        acks=ledger.ack_index(directory),
        unlink=unlink if unlink is not None else RecordingUnlink(),
        open_run_max_age_seconds=bound,
    )


def test_given_an_open_run_silent_past_the_open_run_bound_when_retired_then_it_is_unlinked_naming_its_state(
    directory: Path,
) -> None:
    """Measured 2026-11-19 on a Linux workstation: 211 files older than 168 h held 78% of a ledger root three
    times over its cap, every one kept as an open run whose owner nothing can prove dead."""
    path = _open_legacy_run(directory, "silent", at=OLD)
    unlink = RecordingUnlink()

    outcome = _retire_bounded(path, directory, bound=7 * DAY, unlink=unlink)

    assert outcome.status == ledger.RETIRED, outcome
    assert outcome.run_state == ledger.OPEN_LEGACY_IDENTITY
    assert (
        "open run" in outcome.reason and ledger.OPEN_LEGACY_IDENTITY in outcome.reason
    )
    assert unlink.calls == [path]


def test_given_an_open_run_younger_than_the_open_run_bound_when_retired_then_it_is_kept(
    directory: Path,
) -> None:
    path = _open_legacy_run(directory, "recent", at=NOW - 10 * DAY)
    unlink = RecordingUnlink()

    outcome = _retire_bounded(path, directory, bound=14 * DAY, unlink=unlink)

    assert outcome.status == ledger.REFUSED_OPEN_RUN
    assert outcome.run_state == ledger.OPEN_LEGACY_IDENTITY
    assert unlink.calls == []


def test_given_an_open_run_with_no_bound_when_retired_then_it_is_kept_at_any_age(
    directory: Path,
) -> None:
    path = _open_legacy_run(directory, "unbounded", at=NOW - 3650 * DAY)
    unlink = RecordingUnlink()

    outcome = _retire(path, directory, unlink=unlink)

    assert outcome.status == ledger.REFUSED_OPEN_RUN
    assert unlink.calls == []


def test_given_an_old_open_run_whose_owner_is_alive_when_retired_with_a_bound_then_it_is_kept(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fleet_testkit import identity

    book = ledger.Ledger("alive", directory)
    book.append(
        "run_open",
        ts=OLD,
        supervisor_pid=101,
        supervisor_start_token="s",
        boot_id="boot",
        pid_ns="ns",
    )
    book.append(
        "run_root",
        ts=OLD,
        path=None,
        owner=dict(pid=102, start_token="c", boot_token="boot", pid_ns="ns"),
    )
    os.utime(book.path, (OLD, OLD))
    monkeypatch.setattr(identity, "boot_id", lambda: "boot")
    monkeypatch.setattr(
        identity,
        "liveness",
        lambda pid, *_: (
            identity.Liveness.ALIVE if pid == 101 else identity.Liveness.DEAD
        ),
    )
    unlink = RecordingUnlink()

    outcome = _retire_bounded(book.path, directory, bound=7 * DAY, unlink=unlink)

    assert outcome.status == ledger.REFUSED_OPEN_RUN
    assert outcome.run_state == ledger.OPEN_OWNER_ALIVE
    assert unlink.calls == []


def test_given_an_old_open_run_with_an_open_incident_when_retired_with_a_bound_then_the_incident_refuses(
    directory: Path,
) -> None:
    run = ledger.Ledger("incident", directory)
    run.append("run_open", ts=OLD)
    run.append("incident", ts=OLD + 1, incident_id="i1")
    os.utime(run.path, (OLD + 1, OLD + 1))
    unlink = RecordingUnlink()

    outcome = _retire_bounded(run.path, directory, bound=7 * DAY, unlink=unlink)

    assert outcome.status == ledger.REFUSED_OPEN_INCIDENT
    assert unlink.calls == []


@pytest.mark.parametrize("bound", [0.0, 23.9 * 3600])
def test_given_an_open_run_bound_below_one_day_when_classified_then_it_raises(
    directory: Path, bound: float
) -> None:
    path = _open_legacy_run(directory, "floor", at=OLD)
    with pytest.raises(ValueError, match="open_run_max_age_seconds"):
        ledger.classify_run_ledger(
            path,
            directory=directory,
            now=NOW,
            max_age_seconds=MAX_AGE,
            protected_windows=[],
            acks=set(),
            open_run_max_age_seconds=bound,
        )


def test_given_an_over_cap_root_of_old_open_runs_when_capped_with_a_bound_then_they_are_retired(
    directory: Path,
) -> None:
    month_ago = time.time() - 30 * DAY
    paths = [_open_legacy_run(directory, f"open-{n}", at=month_ago) for n in range(3)]

    capped = ledger.cap_run_ledgers(
        directory,
        max_total_bytes=1,
        min_age_seconds=7 * DAY,
        open_run_max_age_seconds=7 * DAY,
        dry_run=False,
    )

    assert [capped.retirement_outcomes[p].status for p in paths] == [ledger.RETIRED] * 3
    assert not any(p.exists() for p in paths)
