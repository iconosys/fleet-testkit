"""Phase 1: durable spawn rows live beside the append-only incident ledger."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import uuid

import pytest
from fleet_testkit import ledger


class _OsWith:
    """``os`` as ledger sees it, with some functions replaced for this test only."""

    def __init__(self, **replaced):
        self.__dict__.update(replaced)

    def __getattr__(self, name):
        return getattr(os, name)


def _closed_run(nested) -> tuple[ledger.Ledger, list[dict]]:
    deadline = time.monotonic() + 15
    while True:
        opened = nested.ledger_records("run_open")
        if opened:
            book = ledger.Ledger(opened[0]["run_id"], nested.state_dir / "ledger")
            records, errors = ledger.read_file(book.path)
            assert not errors
            if any(row["kind"] == "run_close" for row in records):
                return book, records
        assert time.monotonic() < deadline, "nested supervisor never closed its run"
        time.sleep(0.05)


def _spawn_rows(book) -> list[dict]:
    path = book.path.with_suffix(".spawns.ndjson")
    assert path.is_file(), "supervised spawns must create the separate spawn log"
    records, errors = ledger.read_file(path)
    assert not errors, errors
    return records


@pytest.mark.parametrize("workers", [0, 2])
def test_supervised_spawns_are_separate_paired_and_counted(nested, workers):
    nested.write(
        "test_payload.py",
        "import sys\n"
        "import pytest\n"
        "from fleet_testkit import spawn\n"
        "@pytest.mark.parametrize('case', range(4))\n"
        "def test_payload(case):\n"
        "    for _ in range(2):\n"
        "        spawn.run([sys.executable, '-c', 'pass'], check=True)\n",
    )
    result = nested.run(*(["-n", str(workers)] if workers else []))
    assert result.returncode == 0, result.output
    book, main = _closed_run(nested)
    rows = _spawn_rows(book)
    assert {row["kind"] for row in rows} == {"spawn_intent", "spawn"}
    assert not any(row["kind"] in {"spawn_intent", "spawn"} for row in main)
    intents = [row for row in rows if row["kind"] == "spawn_intent"]
    spawns = [row for row in rows if row["kind"] == "spawn"]
    assert len(intents) == len(spawns) == 8
    intent_ids = [row["intent_id"] for row in intents]
    assert len(set(intent_ids)) == len(intents)
    assert all(uuid.UUID(value).version == 4 for value in intent_ids)
    assert [row["intent_id"] for row in spawns] == intent_ids
    for intent, spawned in zip(intents, spawns, strict=True):
        for key in ("lease_id", "worker_id", "nodeid", "cmd_digest"):
            assert spawned[key] == intent[key]
    if workers:
        assert {row["worker_id"] for row in rows} == {"gw0", "gw1"}
    [closed] = [row for row in main if row["kind"] == "run_close"]
    assert closed["spawn_intents"] == len(intents)
    assert closed["spawns"] == len(spawns)
    merged, errors = book.read()
    assert not errors
    assert merged == main + rows


def test_an_unwritable_spawn_log_refuses_before_the_payload_executes(nested):
    nested.write(
        "test_refusal.py",
        "import os, sys\n"
        "import pytest\n"
        "from fleet_testkit import ledger, spawn\n"
        "from fleet_testkit.protocol import SupervisorError\n"
        "def test_refusal(tmp_path):\n"
        "    run_id = os.environ['FLEET_TESTKIT_RUN_ID']\n"
        "    (ledger.ledger_dir() / f'{run_id}.spawns.ndjson').mkdir()\n"
        "    marker = tmp_path / 'executed'\n"
        "    with pytest.raises(SupervisorError):\n"
        "        spawn.run([sys.executable, '-c', "
        "f'from pathlib import Path; Path({str(marker)!r}).touch()'])\n"
        "    assert not marker.exists()\n",
    )
    result = nested.run()
    assert result.returncode == 0, result.output
    _, records = _closed_run(nested)
    [closed] = [row for row in records if row["kind"] == "run_close"]
    assert closed["spawn_intents"] == closed["spawns"] == 0


def test_failed_exec_counts_its_unpaired_intent(nested):
    nested.write(
        "test_failed_exec.py",
        "import pytest\n"
        "from fleet_testkit import spawn\n"
        "from fleet_testkit.protocol import SupervisorError\n"
        "def test_failed_exec(tmp_path):\n"
        "    with pytest.raises(SupervisorError):\n"
        "        spawn.run([str(tmp_path / 'missing-executable')])\n",
    )
    result = nested.run()
    assert result.returncode == 0, result.output
    book, main = _closed_run(nested)
    rows = _spawn_rows(book)
    assert [row["kind"] for row in rows] == ["spawn_intent"]
    assert uuid.UUID(rows[0]["intent_id"]).version == 4
    [closed] = [row for row in main if row["kind"] == "run_close"]
    assert (closed["spawn_intents"], closed["spawns"]) == (1, 0)


def test_read_merges_files_and_quarantines_each_torn_tail(tmp_path):
    book = ledger.Ledger("both", tmp_path)
    main = book.append("run_open")
    spawn_path = book.path.with_suffix(".spawns.ndjson")
    spawned = {"kind": "spawn", "run_id": "both", "ts": 1}
    spawn_path.write_text(json.dumps(spawned) + '\n{"torn_spawn"', encoding="utf-8")
    with book.path.open("a", encoding="utf-8") as handle:
        handle.write('{"torn_main"')

    records, errors = book.read()

    assert records == [main, spawned]
    assert errors == ['{"torn_main"', '{"torn_spawn"']


def test_read_uses_the_kept_log_when_compaction_unlinks_the_full_log_mid_read(
    tmp_path, monkeypatch
):
    # Compaction writes the kept log, then unlinks the full one. A reader that saw the
    # full log exist and opens it just after that unlink must not lose the spawn rows.
    book = ledger.Ledger("race", tmp_path)
    main = book.append("run_open")
    full = book.spawn_path
    kept = tmp_path / "race.spawns.kept.ndjson"
    unfiltered = {"kind": "spawn", "run_id": "race", "ts": 1}
    survivor = {"kind": "spawn", "run_id": "race", "ts": 2}
    full.write_text(json.dumps(unfiltered) + "\n" + json.dumps(survivor) + "\n")
    kept.write_text(json.dumps(survivor) + "\n")
    read_text = Path.read_text

    def read_after_compaction_unlinks(self, *args, **kwargs):
        if self == full:
            full.unlink()
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_after_compaction_unlinks)

    records, errors = book.read()

    assert records == [main, survivor]
    assert errors == []


def test_spawn_append_uses_the_main_files_lock_append_and_fsync_protocol(
    tmp_path, monkeypatch
):
    import os

    book = ledger.Ledger("durable", tmp_path)
    events = []
    real_open = os.open
    real_write = os.write
    real_fsync = os.fsync
    real_lock = ledger._lock_exclusive
    real_unlock = ledger._unlock

    def opened(path, flags, mode):
        assert path == book.spawn_path
        assert flags & os.O_APPEND
        events.append("open")
        return real_open(path, flags, mode)

    def locked(fd):
        events.append("lock")
        real_lock(fd)

    def written(fd, data):
        assert data.count(b"\n") == 1
        events.append("write")
        return real_write(fd, data)

    def synced(fd):
        events.append("fsync")
        real_fsync(fd)

    def unlocked(fd):
        events.append("unlock")
        real_unlock(fd)

    monkeypatch.setattr(ledger, "os", _OsWith(open=opened, write=written, fsync=synced))
    monkeypatch.setattr(ledger, "_lock_exclusive", locked)
    monkeypatch.setattr(ledger, "_unlock", unlocked)

    record = book.append_spawn("spawn_intent", intent_id=uuid.uuid4().hex)

    assert events == ["open", "lock", "write", "fsync", "unlock"]
    assert ledger.read_file(book.spawn_path) == ([record], [])


@pytest.mark.parametrize(
    "explicit_basetemp,workers", [(False, 0), (True, 0), (False, 2)]
)
def test_controller_records_its_root_and_both_owner_identities(
    nested, explicit_basetemp, workers
):
    nested.write(
        "conftest.py",
        "import json, os\n"
        "from pathlib import Path\n"
        "import pytest\n"
        "from fleet_testkit import client, identity, temproot\n"
        "@pytest.hookimpl(trylast=True)\n"
        "def pytest_sessionstart(session):\n"
        "    worker = getattr(session.config, 'workerinput', None)\n"
        "    if worker is not None:\n"
        "        Path('worker-' + worker['workerid']).write_text(str(os.getpid()))\n"
        "        return\n"
        "    wrapper = getattr(session.config, temproot._WRAPPER_ATTR, None)\n"
        "    pid = client.current().supervisor_pid\n"
        "    owner = temproot._owner_record('probe')\n"
        "    probe = {'path': str(wrapper) if wrapper else None,\n"
        "             'owner': {key: owner[key] for key in "
        "('pid', 'start_token', 'boot_token', 'pid_ns')},\n"
        "             'supervisor_start_token': identity.start_token(pid),\n"
        "             'pid_ns': identity.pid_namespace()}\n"
        "    if wrapper:\n"
        "        probe['published_owner'] = json.loads((wrapper / 'owner.json').read_text())\n"
        "    Path('root-probe.json').write_text(json.dumps(probe))\n",
    )
    nested.write("test_noop.py", "def test_noop():\n    pass\n")
    args = ["-n", str(workers)] if workers else []
    if explicit_basetemp:
        args.extend(["--basetemp", str(nested.root / "explicit")])
    result = nested.run(*args)
    assert result.returncode == 0, result.output
    book, main = _closed_run(nested)
    probe = json.loads((nested.root / "root-probe.json").read_text())
    [opened] = [row for row in main if row["kind"] == "run_open"]
    assert opened["supervisor_start_token"] == probe["supervisor_start_token"]
    assert opened["pid_ns"] == probe["pid_ns"]
    [root] = [row for row in main if row["kind"] == "run_root"]
    assert root["path"] == probe["path"]
    assert root["owner"] == probe["owner"]
    if explicit_basetemp:
        assert root["path"] is None
    else:
        from pathlib import Path

        assert Path(root["path"]).is_absolute()
        assert root["path"].startswith(str(nested.scratch_root))
        for key, value in root["owner"].items():
            assert probe["published_owner"][key] == value
        assert probe["published_owner"]["ledger_run_id"] == book.run_id
    if workers:
        worker_pids = [int(path.read_text()) for path in nested.root.glob("worker-gw*")]
        assert len(worker_pids) == 2
        assert root["owner"]["pid"] not in worker_pids
    [closed] = [row for row in main if row["kind"] == "run_close"]
    assert (closed["spawn_intents"], closed["spawns"]) == (0, 0)
    assert not book.spawn_path.exists()
