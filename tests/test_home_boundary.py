"""Every test the plugin runs gets a scratch HOME, and ``isolated_home`` moves the XDG homes too.

The scheduled runner's job HOME is ``/nonexistent`` while a developer's is a live
``~/.claude``, so a test that reads its home passed or failed by host. Each nested run
below is started with HOME set to a planted "real" home holding a ``~/.claude`` marker;
the nested test must never see it, in process or in a child it starts.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

MARKER = "the operator's live settings"


def _planted_real_home(tmp_path: Path) -> Path:
    home = tmp_path / "operator-home"
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / "settings.json").write_text(MARKER, encoding="utf-8")
    return home


def _run(nested, tmp_path: Path, source: str):
    real_home = _planted_real_home(tmp_path)
    nested.write(
        "test_reads_home.py",
        textwrap.dedent(source).replace("REAL_HOME", repr(str(real_home))),
    )
    result = nested.run("-p", "no:randomly", env=nested.env(HOME=real_home))
    return real_home, result


def test_given_a_test_reading_claude_settings_when_the_plugin_runs_it_then_it_reads_a_scratch_home(
    nested, tmp_path
):
    real_home, result = _run(
        nested,
        tmp_path,
        """
        import sys
        from pathlib import Path

        from fleet_testkit import spawn

        def test_reads_claude_settings():
            settings = Path.home() / ".claude" / "settings.json"
            assert not settings.exists(), settings.read_text()
            assert Path.home() != Path(REAL_HOME)
            assert Path.home().is_dir()

        def test_child_process_reads_claude_settings():
            child = spawn.run(
                [sys.executable, "-c", "import os; print(os.path.expanduser('~'))"],
                check=True,
            )
            assert Path(child.stdout.strip()) == Path.home()
            assert child.stdout.strip() != REAL_HOME
        """,
    )
    assert result.returncode == 0, result.output
    assert MARKER not in result.output
    assert "2 passed" in result.output, result.output
    assert (real_home / ".claude" / "settings.json").read_text(
        encoding="utf-8"
    ) == MARKER


def test_given_two_tests_when_each_writes_its_home_then_neither_sees_the_other(
    nested, tmp_path
):
    _, result = _run(
        nested,
        tmp_path,
        """
        from pathlib import Path

        def test_first_writes():
            assert not (Path.home() / "left-behind").exists()
            (Path.home() / "left-behind").write_text("first")

        def test_second_writes():
            assert not (Path.home() / "left-behind").exists()
            (Path.home() / "left-behind").write_text("second")
        """,
    )
    assert result.returncode == 0, result.output
    assert "2 passed" in result.output, result.output


def test_given_isolated_home_when_a_test_uses_it_then_home_and_every_xdg_home_resolve_under_it(
    nested, tmp_path
):
    real_home, result = _run(
        nested,
        tmp_path,
        """
        import os
        from pathlib import Path

        XDG = ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR")

        def test_uses_isolated_home(isolated_home):
            assert Path.home() == isolated_home
            for key in XDG:
                path = Path(os.environ[key])
                assert path.is_relative_to(isolated_home), (key, path)
                assert path.is_dir(), key
        """,
    )
    assert result.returncode == 0, result.output
    assert "1 passed" in result.output, result.output


def test_given_a_marker_named_in_the_ini_when_a_test_carries_it_then_it_keeps_the_inherited_home(
    nested, tmp_path
):
    nested.ini(
        testkit_real_home_markers="real_home",
        markers="real_home: reads the installed host",
    )
    _, result = _run(
        nested,
        tmp_path,
        """
        from pathlib import Path

        import pytest

        @pytest.mark.real_home
        def test_reads_the_real_home():
            assert Path.home() == Path(REAL_HOME)
            assert (Path.home() / ".claude" / "settings.json").is_file()

        @pytest.mark.real_home
        def test_isolated_home_still_isolates(isolated_home):
            assert isolated_home != Path(REAL_HOME)
            assert Path.home() == isolated_home

        def test_unmarked_neighbour_is_still_pinned():
            assert Path.home() != Path(REAL_HOME)
        """,
    )
    assert result.returncode == 0, result.output
    assert "3 passed" in result.output, result.output


_RETENTION_SOURCE = """
from pathlib import Path

RECORD = Path(REAL_HOME).parent / "homes"

def _record(name):
    RECORD.mkdir(exist_ok=True)
    (Path.home() / "payload").write_text(name)
    (RECORD / name).write_text(str(Path.home()))

def test_passes():
    _record("passed")

def test_fails():
    _record("failed")
    assert False, "red on purpose"
"""


def _recorded_homes(nested, tmp_path: Path, policy: str) -> dict[str, Path]:
    nested.ini(tmp_path_retention_policy=policy)
    real_home, result = _run(nested, tmp_path, _RETENTION_SOURCE)
    assert result.returncode == 1, result.output
    assert "1 failed, 1 passed" in result.output, result.output
    record = real_home.parent / "homes"
    return {
        name: Path((record / name).read_text(encoding="utf-8"))
        for name in ("passed", "failed")
    }


def test_given_the_failed_retention_policy_when_a_red_run_ends_then_only_the_failing_test_keeps_its_home(
    nested, tmp_path
):
    homes = _recorded_homes(nested, tmp_path, "failed")
    kept = sorted(homes["failed"].parent.glob("home[0-9]*"))
    assert kept == [homes["failed"]], kept
    assert (homes["failed"] / "payload").read_text(encoding="utf-8") == "failed"


def test_given_the_all_retention_policy_when_a_red_run_ends_then_every_home_is_kept(
    nested, tmp_path
):
    homes = _recorded_homes(nested, tmp_path, "all")
    assert homes["passed"] != homes["failed"]
    assert (homes["passed"] / "payload").read_text(encoding="utf-8") == "passed"
    assert (homes["failed"] / "payload").read_text(encoding="utf-8") == "failed"


_PATCHED_RMTREE_SOURCE = """
import shutil
from pathlib import Path

RECORD = Path(REAL_HOME).parent / "patched-home"

def test_patches_rmtree(monkeypatch):
    RECORD.write_text(str(Path.home()))
    removed = []
    monkeypatch.setattr(shutil, "rmtree", removed.append)
"""


def test_given_a_test_that_patches_shutil_rmtree_when_it_passes_then_its_home_is_still_removed(
    nested, tmp_path
):
    nested.ini(tmp_path_retention_policy="failed")
    real_home, result = _run(nested, tmp_path, _PATCHED_RMTREE_SOURCE)
    assert result.returncode == 0, result.output
    assert "1 passed" in result.output, result.output
    assert "error" not in result.output.lower(), result.output
    home = Path((real_home.parent / "patched-home").read_text(encoding="utf-8"))
    assert not home.exists(), home
