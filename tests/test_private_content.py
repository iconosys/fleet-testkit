"""The private-content scan passes on the package and names every planted private line."""

from __future__ import annotations

from pathlib import Path

import pytest
from _private_content import PACKAGE, PATTERNS, main, private_matches


def test_given_the_package_tree_when_scanned_then_no_private_detail_is_found(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([str(PACKAGE)]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("planted", "name"),
    [
        ("see " + "AI" + "H-x1y2z3 for why", "tracker-id"),
        ("tracked as " + "TS" + "K-42", "tracker-id"),
        ("the " + "ai" + "h-k7msa5 bug", "tracker-slug"),
        ("filed as " + "ts" + "k-9k2", "tracker-slug"),
        ("measured by " + "kg" + "-3 overnight", "session-name"),
        ("the " + "ai" + "h-ec2-2 worktree", "session-name"),
        ("copied from " + "ai" + "-harness", "consumer-repository"),
        ("from " + "ai_" + "harness.workload_scope import x", "consumer-repository"),
        ("see docs/" + "designs/fleet-test-infrastructure.md", "internal-doc-path"),
        ("landed in PR " + "16686", "change-reference"),
        ("merged as #" + "16686", "change-reference"),
        ("names it at " + "734ae5" + "cdc^", "change-reference"),
        ("measured at base commit " + "de72b0d0d", "change-reference"),
        ("cwd /" + "home/" + "someone/repo", "home-path"),
        ("open /" + "Users/" + "someone/repo", "home-path"),
        ("C:" + "\\Users\\" + "someone\\repo", "home-path"),
        ("cd ~" + "/projects/app", "home-path"),
        ("root at /" + "data/tmp/fleet-pytest", "host-path"),
    ],
)
def test_given_a_planted_private_line_when_scanned_then_its_file_and_line_are_named(
    tmp_path: Path, planted: str, name: str
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "module.py").write_text(
        f"first = 1\n# {planted}\n", encoding="utf-8"
    )

    found = private_matches(tmp_path, PATTERNS)

    assert f"src/module.py:2: {name}" in found, found
    assert all(row.startswith("src/module.py:2: ") for row in found), found


@pytest.mark.parametrize(
    "neutral",
    [
        "cwd /home/user/project",
        "/Users/dev/repo",
        "HOME=$S/home/.state",
        "sys.platform",
        "tests/test_attribution.py\tTK002\t92f35e3219002994\t1",
        "a run-1a2b3c root",
        "pytest-xdist>=3.0",
        "uses: actions/checkout@0123456789abcdef0123456789abcdef01234567",
    ],
)
def test_given_a_public_line_when_scanned_then_nothing_is_reported(
    tmp_path: Path, neutral: str
) -> None:
    (tmp_path / "notes.md").write_text(neutral + "\n", encoding="utf-8")

    assert private_matches(tmp_path, PATTERNS) == []
