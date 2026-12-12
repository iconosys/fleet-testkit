"""The package directory carries what a public open-source library repository needs.

``_repository_check`` is the check CI runs over the open-source files, the Dependabot
config and the workflow files; these tests drive it on the real package and on
planted copies, and read the two workflows' shape directly.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from _repository_check import REQUIRED_FILES, load_workflow, main, problems


PACKAGE = Path(__file__).resolve().parent.parent
WORKFLOWS = PACKAGE / ".github" / "workflows"
READ_ONLY = {"contents": "read"}


@pytest.fixture
def planted(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for name in (*REQUIRED_FILES, "pyproject.toml"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PACKAGE / name, root / name)
    return root


def test_given_the_package_when_the_repository_check_runs_then_it_reports_no_problem(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main([str(PACKAGE)])

    assert (code, capsys.readouterr().out) == (0, "")


def test_given_a_copy_of_the_package_files_when_checked_then_the_copy_is_clean(
    planted: Path,
) -> None:
    assert problems(planted) == []


@pytest.mark.parametrize(
    "name",
    ["README.md", "LICENSE", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md"],
)
def test_given_an_open_source_file_is_missing_when_checked_then_it_is_named(
    planted: Path, name: str
) -> None:
    (planted / name).replace(planted.parent / "moved-away")

    assert f"{name}: missing" in problems(planted)


def test_given_a_security_policy_with_no_reporting_channel_when_checked_then_the_channel_is_named_missing(
    planted: Path,
) -> None:
    (planted / "SECURITY.md").write_text(
        "# Security\n\n## Supported versions\n\nlatest\n", encoding="utf-8"
    )

    found = problems(planted)

    assert "SECURITY.md: missing '## Reporting a vulnerability'" in found
    assert "SECURITY.md: missing 'private vulnerability reporting'" in found


def test_given_a_license_that_is_not_apache_when_checked_then_it_is_named(
    planted: Path,
) -> None:
    (planted / "LICENSE").write_text("MIT License\n", encoding="utf-8")

    assert "LICENSE: not the Apache-2.0 text" in problems(planted)


def test_given_dependabot_without_uv_when_checked_then_the_missing_ecosystem_is_named(
    planted: Path,
) -> None:
    (planted / ".github" / "dependabot.yml").write_text(
        "version: 2\nupdates:\n  - package-ecosystem: github-actions\n"
        "    directory: /\n    schedule:\n      interval: weekly\n",
        encoding="utf-8",
    )

    assert problems(planted) == ["dependabot.yml: no update entry for uv"]


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (
            "permissions: write-all\njobs: {}\n",
            "planted.yml: default permissions are not read-only",
        ),
        (
            "on: pull_request\njobs:\n  test:\n    steps:\n      - run: 'true'\n",
            "planted.yml: default permissions are not read-only",
        ),
        (
            "permissions:\n  contents: read\njobs:\n  test:\n    steps:\n"
            "      - uses: actions/checkout@v4\n",
            "planted.yml: test: actions/checkout@v4 is not SHA-pinned",
        ),
        (
            "permissions:\n  contents: read\njobs:\n  test:\n    steps:\n"
            "      - uses: actions/checkout@3d3c42e5\n",
            "planted.yml: test: actions/checkout@3d3c42e5 is not SHA-pinned",
        ),
    ],
)
def test_given_a_planted_unsafe_workflow_when_checked_then_the_file_and_problem_are_named(
    planted: Path, text: str, problem: str
) -> None:
    (planted / ".github" / "workflows" / "planted.yml").write_text(
        text, encoding="utf-8"
    )

    assert problems(planted) == [problem]


def test_given_the_ci_workflow_when_parsed_then_it_runs_lint_the_suite_on_three_pythons_and_the_dist_check() -> (
    None
):
    workflow = load_workflow(WORKFLOWS / "ci.yml")
    jobs = workflow["jobs"]
    runs = "\n".join(
        step.get("run", "") for job in jobs.values() for step in job.get("steps", [])
    )

    assert "pull_request" in workflow["on"]
    assert workflow["permissions"] == READ_ONLY
    assert [job.get("permissions", READ_ONLY) for job in jobs.values()] == [
        READ_ONLY
    ] * len(jobs)
    assert workflow["concurrency"]["cancel-in-progress"] is True
    matrix = jobs["test"]["strategy"]["matrix"]
    assert set(matrix["os"]) == {"ubuntu-latest", "macos-latest"}
    assert matrix["python-version"] == ["3.11", "3.12", "3.13"]
    for command in (
        "ruff check",
        "ruff format --check",
        "python tests/_repository_check.py",
        "pytest tests/test_private_content.py",
        "scripts/verify_dist.sh",
    ):
        assert command in runs


def test_given_the_publish_workflow_when_parsed_then_it_verifies_once_and_uploads_the_same_digest_with_trusted_publishing() -> (
    None
):
    workflow = load_workflow(WORKFLOWS / "publish.yml")
    jobs = workflow["jobs"]
    text = (WORKFLOWS / "publish.yml").read_text(encoding="utf-8")

    assert workflow["on"] == {"push": {"tags": ["v*"]}}
    assert set(jobs) == {"build", "pypi"}
    assert "testpypi" not in text.lower()
    build, pypi = jobs["build"], jobs["pypi"]
    assert build.get("permissions", READ_ONLY) == READ_ONLY
    build_runs = "\n".join(step.get("run", "") for step in build["steps"])
    assert "uv build" in build_runs
    assert "scripts/verify_dist.sh" in build_runs
    assert "sha256sum" in build_runs
    assert pypi["needs"] == "build"
    assert pypi["environment"] == "pypi"
    assert pypi["permissions"] == {"id-token": "write"}
    pypi_steps = pypi["steps"]
    upload = [
        index
        for index, step in enumerate(pypi_steps)
        if str(step.get("uses", "")).startswith("pypa/gh-action-pypi-publish@")
    ]
    digest = [
        index
        for index, step in enumerate(pypi_steps)
        if "sha256sum --check" in step.get("run", "")
    ]
    assert len(upload) == 1 and len(digest) == 1
    assert digest[0] < upload[0]
    assert "attestations" not in pypi_steps[upload[0]].get("with", {})
