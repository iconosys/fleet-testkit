"""The open-incident read does not scale with ledger size.

Every top-level pytest reads the host ledger before collection. It re-read and re-parsed
every byte of every run file each time: 593 MB in 3453 files on a shared Linux build host (2026-10-11), a
>100 s stall before collection under contention. The read is now incremental, and these
tests pin both halves: the bytes read on a repeat scan are the bytes appended since, and the
answer is still the one a full read gives whenever a file changes in any way the cache could
get wrong.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fleet_testkit import ledger


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    path = tmp_path / "ledger"
    path.mkdir()
    return path


@pytest.fixture
def bytes_folded(monkeypatch) -> list[int]:
    seen: list[int] = []
    real = ledger._fold

    def counting(raw: bytes, entry: dict) -> None:
        seen.append(len(raw))
        real(raw, entry)

    monkeypatch.setattr(ledger, "_fold", counting)
    return seen


def _busy_run(directory: Path, run_id: str, rows: int = 2000) -> ledger.Ledger:
    run = ledger.Ledger(run_id, directory)
    with run.path.open("a", encoding="utf-8") as handle:
        for index in range(rows):
            handle.write(
                json.dumps(
                    {"kind": "spawn", "run_id": run_id, "ts": 1.0, "n": index},
                    sort_keys=True,
                )
                + "\n"
            )
    return run


def _ids(found: list[dict]) -> list[str]:
    return [incident["incident_id"] for incident in found]


def test_given_a_scanned_ledger_when_one_incident_is_appended_then_the_rescan_reads_only_the_new_bytes(
    directory: Path, bytes_folded: list[int]
) -> None:
    runs = [_busy_run(directory, f"run-{index}") for index in range(20)]
    total = sum(run.path.stat().st_size for run in runs)
    assert ledger.open_incidents(directory) == []
    assert sum(bytes_folded) == total

    bytes_folded.clear()
    record = runs[7].append("incident", incident_id="late", cause="leak")
    found = ledger.open_incidents(directory)

    appended = len(json.dumps(record, sort_keys=True, default=str)) + 1
    assert _ids(found) == ["late"]
    assert sum(bytes_folded) == appended, (bytes_folded, appended, total)


def test_given_an_open_incident_already_scanned_when_it_is_acknowledged_then_it_is_no_longer_open(
    directory: Path,
) -> None:
    run = _busy_run(directory, "run-a")
    run.append("incident", incident_id="i-1", cause="leak")
    (incident,) = ledger.open_incidents(directory)

    ledger.acknowledge([incident], directory, actor={"test": True})

    assert ledger.open_incidents(directory) == []


def test_given_a_scanned_file_rewritten_in_place_when_rescanned_then_the_old_summary_is_discarded(
    directory: Path,
) -> None:
    """Same name, same inode, longer than before: only the fingerprint can tell."""
    run = ledger.Ledger("run-rewritten", directory)
    run.append("incident", incident_id="gone", cause="leak")
    assert _ids(ledger.open_incidents(directory)) == ["gone"]

    size = run.path.stat().st_size
    with run.path.open("r+b") as handle:
        handle.write(b"x" * (size - 1) + b"\n")
    run.append("spawn", cmd_digest="0" * 16)

    assert ledger.open_incidents(directory) == []


def test_given_a_torn_final_line_when_the_writer_finishes_it_then_the_incident_is_found(
    directory: Path,
) -> None:
    run = _busy_run(directory, "run-torn", rows=50)
    line = json.dumps(
        {"kind": "incident", "run_id": "run-torn", "incident_id": "torn"},
        sort_keys=True,
    )
    with run.path.open("a", encoding="utf-8") as handle:
        handle.write(line[:20])
    assert ledger.open_incidents(directory) == []

    with run.path.open("a", encoding="utf-8") as handle:
        handle.write(line[20:] + "\n")

    assert _ids(ledger.open_incidents(directory)) == ["torn"]


def test_given_a_corrupt_scan_cache_when_read_then_the_answer_is_a_full_reads(
    directory: Path,
) -> None:
    run = _busy_run(directory, "run-c", rows=10)
    run.append("run_origin", origin={"worktree": "/w/c"})
    run.append("incident", incident_id="c-1", cause="leak")
    expected = ledger.open_incidents(directory)
    assert expected and expected[0]["origin"] == {"worktree": "/w/c"}

    (directory / ledger.SCAN_CACHE_NAME).write_text("{not json", encoding="utf-8")

    assert ledger.open_incidents(directory) == expected


def test_given_the_scan_cache_when_ledger_readers_glob_then_it_is_never_a_run_file(
    directory: Path,
) -> None:
    _busy_run(directory, "run-g", rows=1)
    ledger.open_incidents(directory)

    cache = directory / ledger.SCAN_CACHE_NAME
    assert cache.is_file()
    assert sorted(path.name for path in directory.glob("*.jsonl")) == ["run-g.jsonl"]
    verdict = ledger.classify_run_ledger(
        cache,
        directory=directory,
        now=2e9,
        max_age_seconds=1.0,
        protected_windows=[],
        acks=set(),
    )
    assert verdict.status == ledger.REFUSED_SHAPE


def test_spawn_logs_are_never_opened_by_incident_or_ack_scans(
    directory, monkeypatch, bytes_folded
):
    """Exercise the real writer, then trip on any spawn-log open."""
    import builtins
    import io
    import os

    run = ledger.Ledger("split", directory)
    run.append("run_open")
    run.append("incident", incident_id="open", cause="leak")
    run.append("incident", incident_id="acked", cause="leak")
    run.append("incident_ack", incident_id="acked", actor={"test": True})
    run.append_spawn("spawn_intent", intent_id="one", cmd_digest="0" * 16)
    run.append_spawn("spawn", intent_id="one", cmd_digest="0" * 16)
    # Also guard the future filtered-log name; neither belongs to the incident scan.
    kept = directory / "filtered.spawns.kept.ndjson"
    kept.write_text('{"kind":"incident","incident_id":"decoy"}\n')
    spawn_path = directory / "split.spawns.ndjson"
    assert spawn_path.is_file()

    def guarded_open(real):
        def checked(path, *args, **kwargs):
            if isinstance(path, (str, os.PathLike)):
                assert not str(path).endswith(".ndjson"), "scan opened a spawn log"
            return real(path, *args, **kwargs)

        return checked

    monkeypatch.setattr(builtins, "open", guarded_open(builtins.open))
    monkeypatch.setattr(io, "open", guarded_open(io.open))
    monkeypatch.setattr(os, "open", guarded_open(os.open))

    assert _ids(ledger.open_incidents(directory)) == ["open"]
    assert ledger.ack_index(directory) == {"split:acked"}
    assert sum(bytes_folded) == run.path.stat().st_size
    bytes_folded.clear()
    assert _ids(ledger.open_incidents(directory)) == ["open"]
    assert ledger.ack_index(directory) == {"split:acked"}
    assert not bytes_folded
