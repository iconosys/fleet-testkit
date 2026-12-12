"""Every kit lint rule fires on its positive fixture and stays silent on its negative one.

Driven through the linter's CLI (``fleet_testkit.lint.main``), the entry point every
enforcement point calls. A positive fixture marks the line the rule must report with
``# <-``; the report must name the file, that line, the rule id and the rule's fix.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from fleet_testkit import lint

SAMPLE = "tests/test_sample.py"

CASES = [
    (
        "TK000",
        """
        from app import compute

        def test_compute():
            assert compute(1) == 2  # fleet-testkit: allow  # <-
        """,
        """
        from app import compute

        def test_compute():
            assert compute(1) == 2  # fleet-testkit: allow compute is the subject
        """,
    ),
    (
        "TK001",
        """
        import time
        from app import compute

        def test_compute():
            time.sleep(0.2)  # <-
            assert compute(1) == 2
        """,
        """
        import time

        import pytest
        from app import compute

        @pytest.mark.slow(reason="real lease expiry is the subject")
        def test_compute():
            time.sleep(0.2)
            assert compute(1) == 2
        """,
    ),
    (
        "TK002",
        """
        import subprocess
        import sys

        def test_tool():
            result = subprocess.run([sys.executable, "scripts/tool.py", "--check"])  # <-
            assert result.returncode == 0
        """,
        """
        import subprocess

        def test_tool():
            result = subprocess.run(["git", "status"])
            assert result.returncode == 0
        """,
    ),
    (
        "TK003",
        """
        import subprocess
        import sys

        def test_nested():
            result = subprocess.run([sys.executable, "-m", "pytest", "-q"])  # <-
            assert result.returncode == 0
        """,
        """
        def test_nested(pytester):
            result = pytester.runpytest("-q")
            result.assert_outcomes(passed=1)
        """,
    ),
    (
        "TK004",
        """
        import subprocess

        def _make_repo(path):
            subprocess.run(["git", "init", str(path)])  # <-
            return path

        def test_repo(tmp_path):
            assert _make_repo(tmp_path).exists()
        """,
        """
        import subprocess

        def _status(path):
            return subprocess.run(["git", "status"], cwd=path)

        def test_repo(git_repo):
            assert _status(git_repo()).returncode == 0
        """,
    ),
    (
        "TK005",
        """
        import os

        def _clean_env():
            return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}  # <-

        def test_env():
            assert "PATH" in _clean_env()
        """,
        """
        import os

        def _clean_env():
            return {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}

        def test_env():
            assert "PATH" in _clean_env()
        """,
    ),
    (
        "TK006",
        """
        from app import compute

        def test_compute():  # <-
            compute(1)
        """,
        """
        import pytest
        from app import compute

        def test_compute():
            with pytest.raises(ValueError):
                compute(-1)
        """,
    ),
    (
        "TK007",
        """
        from pathlib import Path

        REPO_ROOT = Path(__file__).resolve().parents[1]

        def test_guide():
            text = (REPO_ROOT / "docs" / "guide.md").read_text()  # <-
            assert "Usage" in text
        """,
        """
        from app import render

        def test_guide(tmp_path):
            doc = tmp_path / "guide.md"
            doc.write_text("# Usage")
            assert render(doc.read_text()) == "<h1>Usage</h1>"
        """,
    ),
    (
        "TK008",
        """
        import json
        from pathlib import Path

        from app import compute

        CASES = json.loads(Path("cases.json").read_text())  # <-

        def test_compute():
            assert compute(CASES) == 2
        """,
        """
        import json
        from pathlib import Path

        import pytest
        from app import compute

        @pytest.fixture(scope="module")
        def cases():
            return json.loads(Path("cases.json").read_text())

        def test_compute(cases):
            assert compute(cases) == 2
        """,
    ),
    (
        "TK009",
        """
        from pathlib import Path

        from app import config_dir

        def test_config(tmp_path):
            assert config_dir(Path.home()).exists()  # <-
        """,
        """
        from pathlib import Path

        from app import config_dir

        def test_config(tmp_path, monkeypatch):
            monkeypatch.setenv("HOME", str(tmp_path))
            assert config_dir(Path.home()).exists()
        """,
    ),
    (
        "TK010",
        """
        import subprocess

        def test_spawn():
            proc = subprocess.Popen(["sleep", "0"])  # <-
            assert proc.wait() == 0
        """,
        """
        from fleet_testkit import spawn

        def test_spawn():
            assert spawn.run(["true"]).returncode == 0
        """,
    ),
    (
        "TK011",
        """
        import subprocess

        def test_given_no_profile_when_read_then_default():
            result = subprocess.run(["tool"], capture_output=True)  # <-
            assert result.returncode == 0
        """,
        """
        import subprocess

        def test_given_no_profile_when_read_then_default():
            result = subprocess.run(["tool"], capture_output=True, env={})
            assert result.returncode == 0
        """,
    ),
    (
        "TK012",
        """
        from pathlib import Path

        from app import check

        REPO_ROOT = Path(__file__).resolve().parents[1]

        def test_every_script():
            for path in REPO_ROOT.rglob("*.py"):  # <-
                assert check(path)
        """,
        """
        from app import check

        def test_every_script(tmp_path):
            (tmp_path / "a.py").write_text("x = 1")
            for path in tmp_path.rglob("*.py"):
                assert check(path)
        """,
    ),
    (
        "TK013",
        """
        import pytest
        from app import combine

        @pytest.mark.parametrize("a", [1, 2, 3, 4, 5, 6, 7, 8])
        @pytest.mark.parametrize("b", [1, 2, 3, 4, 5, 6, 7])
        def test_combine(a, b):  # <-
            assert combine(a, b) >= 0
        """,
        """
        import pytest
        from app import combine

        @pytest.mark.exhaustive
        @pytest.mark.parametrize("a", [1, 2, 3, 4, 5, 6, 7, 8])
        @pytest.mark.parametrize("b", [1, 2, 3, 4, 5, 6, 7])
        def test_combine(a, b):
            assert combine(a, b) >= 0
        """,
    ),
    (
        "TK014",
        """
        from pathlib import Path

        REPO_ROOT = Path(__file__).resolve().parents[1]

        def test_retired_host_gone():
            for path in REPO_ROOT.rglob("*.py"):  # <-
                assert "retired-host" not in path.read_text()
        """,
        """
        from app import render

        def test_names_absent():
            for name in ["a", "b"]:
                assert name not in render()
        """,
    ),
    (
        "TK015",
        """
        from pathlib import Path

        import registry

        REPO_ROOT = Path(__file__).resolve().parents[1]

        def test_registry_complete():
            found = {p.stem for p in REPO_ROOT.glob("scripts/*.py")}
            assert set(registry.AUTHORISING_MODULES) == found  # <-
        """,
        """
        import registry

        def test_registry_names():
            assert set(registry.AUTHORISING_MODULES) == {"a", "b"}
        """,
    ),
    (
        "TK016",
        """
        from pathlib import Path

        from app import load

        REPO_ROOT = Path(__file__).resolve().parents[1]  # <-

        def test_load():
            assert load(REPO_ROOT)
        """,
        """
        from app import load

        def test_load(repo_root):
            assert load(repo_root)
        """,
    ),
    (
        "TK017",
        """
        def test_list_length():  # <-
            assert len([1, 2]) == 2
        """,
        """
        from app import parse

        def test_parse():
            assert parse("1,2") == [1, 2]
        """,
    ),
    (
        "TK018",
        """
        import time

        from app import run

        def test_fast():
            start = time.monotonic()
            run()
            assert time.monotonic() - start < 2  # <-
        """,
        """
        from app import start

        def test_waits(wait_deadline_s):
            proc = start()
            proc.wait(timeout=wait_deadline_s)
            assert proc.ok
        """,
    ),
]


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.fleet-testkit.lint]\n")
    (tmp_path / "tests").mkdir()
    return tmp_path


def _lint(repo: Path, source: str) -> int:
    (repo / SAMPLE).write_text(textwrap.dedent(source))
    return lint.main(["--root", str(repo), "--no-baseline", SAMPLE])


def _marked_line(source: str) -> int:
    lines = textwrap.dedent(source).splitlines()
    return next(n for n, line in enumerate(lines, start=1) if "# <-" in line)


@pytest.mark.parametrize(
    ("rule", "positive", "negative"), CASES, ids=[c[0] for c in CASES]
)
def test_given_rule_positive_fixture_when_linted_then_reports_file_line_rule_and_fix(
    repo, capsys, rule, positive, negative
):
    assert _lint(repo, positive) == 1
    err = capsys.readouterr().err
    expected = f"{SAMPLE}:{_marked_line(positive)}:"
    reported = [line for line in err.splitlines() if f" {rule} " in line]
    assert any(line.startswith(expected) for line in reported), err
    assert all(lint.RULES[rule].fix in line for line in reported)


@pytest.mark.parametrize(
    ("rule", "positive", "negative"), CASES, ids=[c[0] for c in CASES]
)
def test_given_rule_negative_fixture_when_linted_then_rule_is_silent(
    repo, capsys, rule, positive, negative
):
    _lint(repo, negative)
    assert f" {rule} " not in capsys.readouterr().err


def test_given_every_rule_when_listed_then_each_has_a_case():
    assert sorted(lint.RULES) == sorted(case[0] for case in CASES)


def test_given_reasoned_allow_on_the_violation_line_when_linted_then_not_reported(
    repo, capsys
):
    source = """
    import time
    from app import compute

    def test_compute():
        time.sleep(0.2)  # fleet-testkit: allow the poll interval is the subject
        assert compute(1) == 2
    """
    assert _lint(repo, source) == 0
    assert capsys.readouterr().err == ""


def test_given_reasonless_allow_when_linted_then_reports_the_comment_and_the_violation(
    repo, capsys
):
    source = """
    import time
    from app import compute

    def test_compute():
        time.sleep(0.2)  # fleet-testkit: allow
        assert compute(1) == 2
    """
    assert _lint(repo, source) == 1
    err = capsys.readouterr().err
    assert f"{SAMPLE}:6:" in err
    assert " TK000 " in err
    assert " TK001 " in err


def test_given_unparseable_test_file_when_linted_then_evaluation_error_names_it(
    repo, capsys
):
    assert _lint(repo, "def test_broken(:\n") == 2
    assert SAMPLE in capsys.readouterr().err


def test_given_literal_timeout_below_the_configured_floor_when_linted_then_tk018_names_it(
    repo, capsys
):
    source = """
    from app import start

    def test_waits():
        proc = start()
        proc.wait(timeout=1)
        assert proc.ok
    """
    assert _lint(repo, source) == 1
    err = capsys.readouterr().err
    assert f"{SAMPLE}:6:" in err
    assert "min_literal_timeout_s = 5" in err
    assert "deadline-bounded helper" in err


def test_given_raised_floor_in_pyproject_when_timeout_meets_it_then_tk018_is_silent(
    repo, capsys
):
    (repo / "pyproject.toml").write_text(
        "[tool.fleet-testkit.lint]\nmin_literal_timeout_s = 1\n"
    )
    source = """
    from app import start

    def test_waits():
        proc = start()
        proc.wait(timeout=1)
        assert proc.ok
    """
    _lint(repo, source)
    assert " TK018 " not in capsys.readouterr().err


def test_given_case_cap_raised_in_pyproject_when_product_is_under_it_then_tk013_is_silent(
    repo, capsys
):
    (repo / "pyproject.toml").write_text("[tool.fleet-testkit.lint]\ncase_cap = 60\n")
    positive = next(case[1] for case in CASES if case[0] == "TK013")
    _lint(repo, positive)
    assert " TK013 " not in capsys.readouterr().err


def test_given_table_of_six_literal_paths_when_absence_asserted_then_tk014_fires(
    repo, capsys
):
    source = """
    from pathlib import Path

    import pytest

    @pytest.mark.parametrize("path", [
        Path("a.py"), Path("b.py"), Path("c.py"), Path("d.py"), Path("e.py"), Path("f.py"),
    ])
    def test_gone(path):
        assert "retired" not in path.read_text()
    """
    _lint(repo, source)
    assert " TK014 " in capsys.readouterr().err


def test_given_test_with_one_non_builtin_call_when_linted_then_tk017_is_silent(
    repo, capsys
):
    source = """
    import json

    def test_round_trip():
        assert json.loads("[1]") == [1]
    """
    _lint(repo, source)
    assert " TK017 " not in capsys.readouterr().err


@pytest.mark.parametrize(
    "call",
    [
        'sys.path.insert(0, "scripts")',
        'importlib.util.spec_from_file_location("tool", "scripts/tool.py")',
    ],
    ids=["sys-path-insert", "spec-from-file-location"],
)
def test_given_path_boilerplate_call_when_linted_then_tk016_fires_on_its_line(
    repo, capsys, call
):
    source = f"""
    import importlib.util
    import sys

    from app import load

    {call}

    def test_load():
        assert load()
    """
    assert _lint(repo, source) == 1
    err = capsys.readouterr().err
    assert any(
        line.startswith(f"{SAMPLE}:7:") and " TK016 " in line
        for line in err.splitlines()
    ), err


def test_given_plain_call_ban_at_zero_when_reported_then_prints_tid251_entry_and_rule_to_retire(
    repo, capsys
):
    (repo / SAMPLE).write_text(
        "from app import compute\n\n\ndef test_compute():\n    assert compute(1) == 2\n"
    )
    assert lint.main(["--root", str(repo), "--report", SAMPLE]) == 0
    out = capsys.readouterr().out
    assert "TK001 has reached zero" in out
    assert f'"time.sleep".msg = "{lint.RULES["TK001"].fix}"' in out
    assert "retire the rule" in out


def test_given_plain_call_ban_still_baselined_when_reported_then_no_tid251_entry(
    repo, capsys
):
    (repo / SAMPLE).write_text(
        "import time\nfrom app import compute\n\n\ndef test_compute():\n"
        "    time.sleep(0.2)\n    assert compute(1) == 2\n"
    )
    assert lint.main(["baseline", "seed", "--root", str(repo), SAMPLE]) == 0
    assert lint.main(["--root", str(repo), "--report", SAMPLE]) == 0
    out = capsys.readouterr().out
    assert "TK001 has reached zero" not in out
    assert "TK010 has reached zero" in out
