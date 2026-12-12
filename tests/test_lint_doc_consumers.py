"""TK007 accepts a doc read only through a registered production consumer, and fails closed.

A test may open a repo Markdown file only by driving the entry point a
``[[doc_consumers]]`` row in ``config/test-gate.toml`` declares, and asserting what it
returns. The row is checked statically: its ``module:function`` must resolve by AST lookup
to a module-level function in the evaluated tree, so no head-authored code is imported.
"""

from __future__ import annotations

import textwrap

import pytest
from fleet_testkit import lint

PRODUCTION = '''
import hashlib
import logging


def render(text):
    """Turn the guide into its rendered form."""
    return "<h1>" + text.strip("# \\n") + "</h1>"


def identity(text):
    return text


def log_it(text):
    logging.info(text)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def ignores(text):
    return "<h1>fixed</h1>"


NOT_A_FUNCTION = "render"
'''

DRIVING_TEST = """
from pathlib import Path

from render_guide import {function}

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_guide_renders():
    text = (REPO_ROOT / "docs" / "guide.md").read_text()
    assert {function}(text) == "<h1>Usage</h1>"
"""


@pytest.fixture
def repo(tmp_path):
    for directory in ("tests", "docs", "scripts", "config"):
        (tmp_path / directory).mkdir()
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["scripts"]\n'
        '[tool.fleet-testkit.lint]\ndoc_consumers_file = "config/test-gate.toml"\n'
    )
    (tmp_path / "docs" / "guide.md").write_text("# Usage\n")
    (tmp_path / "scripts" / "render_guide.py").write_text(PRODUCTION)
    return tmp_path


def _register(
    repo, *, doc="docs/guide.md", entry_point="scripts/render_guide.py:render"
):
    (repo / "config" / "test-gate.toml").write_text(
        textwrap.dedent(
            f"""
            [[doc_consumers]]
            doc = "{doc}"
            entry_point = "{entry_point}"
            kind = "in-repo"
            """
        )
    )


def _lint(repo, test_source):
    (repo / "tests" / "test_guide.py").write_text(textwrap.dedent(test_source))
    return lint.main(["--root", str(repo), "--no-baseline", "tests/test_guide.py"])


def test_given_registered_consumer_driven_and_asserted_when_linted_then_tk007_silent(
    repo, capsys
):
    _register(repo)
    _lint(repo, DRIVING_TEST.format(function="render"))
    assert " TK007 " not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("function", "shape"),
    [
        ("identity", "returns its argument"),
        ("log_it", "only logs"),
        ("digest", "only hashes"),
        ("ignores", "ignores its document argument"),
    ],
)
def test_given_registered_consumer_that_does_no_work_when_linted_then_tk007_fires(
    repo, capsys, function, shape
):
    _register(repo, entry_point=f"scripts/render_guide.py:{function}")
    assert _lint(repo, DRIVING_TEST.format(function=function)) == 1
    err = capsys.readouterr().err
    assert " TK007 " in err
    assert shape in err


def test_given_consumer_result_not_asserted_when_linted_then_tk007_fires(repo, capsys):
    _register(repo)
    source = """
    from pathlib import Path

    from render_guide import render

    REPO_ROOT = Path(__file__).resolve().parents[1]


    def test_guide_mentions_usage():
        text = (REPO_ROOT / "docs" / "guide.md").read_text()
        render(text)
        assert "Usage" in text
    """
    assert _lint(repo, source) == 1
    assert " TK007 " in capsys.readouterr().err


def test_given_no_matching_row_when_doc_read_then_tk007_names_the_document(
    repo, capsys
):
    assert _lint(repo, DRIVING_TEST.format(function="render")) == 1
    err = capsys.readouterr().err
    assert " TK007 " in err
    assert "docs/guide.md" in err


@pytest.mark.parametrize(
    ("row", "named"),
    [
        ({"doc": "docs/retired.md"}, "docs/retired.md"),
        ({"entry_point": "scripts/render_guide.py:missing"}, "render_guide.py:missing"),
        ({"entry_point": "scripts/render_guide.py:NOT_A_FUNCTION"}, "NOT_A_FUNCTION"),
        ({"entry_point": "scripts/absent.py:render"}, "scripts/absent.py"),
        ({"entry_point": "render_guide.render"}, "module:function"),
    ],
    ids=[
        "stale-doc",
        "missing-function",
        "not-a-function",
        "missing-module",
        "malformed",
    ],
)
def test_given_bad_doc_consumers_row_when_linted_then_fails_closed_naming_it(
    repo, capsys, row, named
):
    _register(repo, **row)
    assert _lint(repo, DRIVING_TEST.format(function="render")) == 2
    err = capsys.readouterr().err
    assert "doc_consumers" in err
    assert named in err


def test_given_bad_row_when_config_check_runs_then_fails_closed_naming_it(repo, capsys):
    _register(repo, entry_point="scripts/render_guide.py:missing")
    assert lint.main(["check-config", "--root", str(repo)]) == 2
    assert "render_guide.py:missing" in capsys.readouterr().err


def test_given_valid_rows_when_config_check_runs_then_passes(repo, capsys):
    _register(repo)
    assert lint.main(["check-config", "--root", str(repo)]) == 0


def test_given_dotted_entry_point_on_pythonpath_when_checked_then_resolves(
    repo, capsys
):
    _register(repo, entry_point="render_guide:render")
    _lint(repo, DRIVING_TEST.format(function="render"))
    assert " TK007 " not in capsys.readouterr().err
