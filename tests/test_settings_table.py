"""The ``[tool.fleet-testkit]`` table: generic defaults, configured values, refusals.

Every case is a nested pytest run in a temporary project, so the table is read the way a
consumer's own run reads it: from the project's ``pyproject.toml`` at configure time.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fleet_testkit import lint

RECORDS_BASETEMP = """
import os
import pathlib


def test_records_its_basetemp(tmp_path):
    pathlib.Path(os.environ["TESTKIT_BASETEMP_RECORD"]).write_text(str(tmp_path))
"""

UNCONFIGURED_NAMES = (
    "CLAUDE_CODE_TASK_LIST_ID",
    "SAMPLE_BATCH_CGROUP",
    "/not/a/real/leaf",
    "leaked-session-name",
)


def _project(nested, pyproject: str) -> Path:
    nested.ini(testkit_lint="off")
    (nested.root / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    nested.write("test_sample.py", RECORDS_BASETEMP)
    return nested.root / "basetemp.txt"


def _run(nested, record: Path, **env):
    return nested.run(env=nested.env(TESTKIT_BASETEMP_RECORD=str(record), **env))


def _written_text(nested, tmp_path: Path) -> str:
    chunks = []
    for base in (nested.state_dir, nested.scratch_root):
        for path in sorted(base.rglob("*")) if base.is_dir() else []:
            chunks.append(str(path))
            if path.is_file():
                chunks.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks).replace(str(tmp_path), "<TMP>")


def _origin_records(nested) -> list[dict]:
    return [record["origin"] for record in nested.ledger_records("run_origin")]


def test_given_no_table_when_a_run_completes_then_it_uses_the_generic_defaults_and_writes_no_private_name(
    nested, tmp_path
):
    record = _project(nested, '[project]\nname = "sample"\nversion = "0"\n')

    result = _run(
        nested,
        record,
        CLAUDE_CODE_TASK_LIST_ID="leaked-session-name",
        SAMPLE_BATCH_CGROUP="/not/a/real/leaf",
    )

    assert result.returncode == 0, result.output
    basetemp = Path(record.read_text(encoding="utf-8"))
    family = basetemp.relative_to(nested.scratch_root).parts[0]
    assert family == "fleet-testkit-runs", basetemp
    assert [origin["session"] for origin in _origin_records(nested)] == [None]
    written = _written_text(nested, tmp_path)
    assert written, "the run wrote nothing, so the scan below proves nothing"
    leaked = [name for name in UNCONFIGURED_NAMES if name in written]
    assert leaked == [], written


def test_given_configured_values_when_a_run_completes_then_the_family_and_session_follow_the_table(
    nested,
):
    record = _project(
        nested,
        '[tool.fleet-testkit]\nmanaged_family = "sample-runs"\n'
        'session_id_env = "SAMPLE_SESSION"\n',
    )

    result = _run(nested, record, SAMPLE_SESSION="session-7")

    assert result.returncode == 0, result.output
    basetemp = Path(record.read_text(encoding="utf-8"))
    assert basetemp.relative_to(nested.scratch_root).parts[0] == "sample-runs"
    assert [origin["session"] for origin in _origin_records(nested)] == ["session-7"]


def _violating_test_and_its_row(root: Path) -> tuple[str, str]:
    source = (
        "import subprocess\n\n\n"
        "def test_shells_out():\n"
        "    subprocess.run(['true'], check=True)\n"
    )
    (root / "test_sample.py").write_text(source, encoding="utf-8")
    violations = lint.lint_paths(
        root, [root / "test_sample.py"], lint.load_settings(root)
    )
    assert violations, "the planted test violates no rule, so the baseline is untested"
    return source, "".join(f"{v.baseline_line}\n" for v in violations)


@pytest.mark.parametrize("baselined", [True, False], ids=["baselined", "not-baselined"])
def test_given_a_configured_baseline_file_when_collecting_under_enforce_then_that_file_is_the_baseline(
    nested, baselined
):
    (nested.root / "pyproject.toml").write_text(
        '[tool.fleet-testkit]\nbaseline_file = "lint/baseline.txt"\n', encoding="utf-8"
    )
    nested.ini(testkit_lint="enforce")
    _source, rows = _violating_test_and_its_row(nested.root)
    (nested.root / "lint").mkdir()
    (nested.root / "lint" / "baseline.txt").write_text(
        rows if baselined else "", encoding="utf-8"
    )
    (nested.root / ".fleet-testkit-baseline.txt").write_text(
        "" if baselined else rows, encoding="utf-8"
    )

    result = nested.run("--collect-only")

    if baselined:
        assert result.returncode == 0, result.output
    else:
        assert result.returncode != 0, result.output
        assert "test_sample.py" in result.output


@pytest.mark.parametrize(
    ("pyproject", "named"),
    [
        ('[tool.fleet-testkit]\nunknown_key = "x"\n', "unknown_key"),
        ("[tool.fleet-testkit]\nmanaged_family = 3\n", "managed_family"),
        ("[tool.fleet-testkit]\nsession_id_env = true\n", "session_id_env"),
        ('[tool.fleet-testkit.lint]\ncase_cap = "fifty"\n', "case_cap"),
        ("[tool.fleet-testkit.lint]\nnot_a_lint_key = 1\n", "not_a_lint_key"),
        (
            '[tool.fleet-testkit.hooks]\nsupervisor_protect = "no-colon"\n',
            "supervisor_protect",
        ),
        (
            '[tool.fleet-testkit.hooks]\nsupervisor_protect = "mod:fn"\n',
            "supervisor_protect_when_env",
        ),
        ('[tool.fleet_testkit]\nmanaged_family = "x"\n', "[tool.fleet-testkit]"),
    ],
    ids=[
        "unknown-key",
        "wrong-type-string",
        "wrong-type-bool",
        "wrong-type-lint",
        "unknown-lint-key",
        "malformed-hook",
        "hook-without-variable",
        "underscore-table",
    ],
)
def test_given_a_bad_table_when_the_session_configures_then_it_stops_naming_the_key_and_runs_no_test(
    nested, pyproject, named
):
    record = _project(nested, pyproject)

    result = _run(nested, record)

    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.output
    assert named in result.output, result.output
    assert not record.exists(), "a test ran although the table was refused"
    assert "passed" not in result.output
