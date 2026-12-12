"""The repository-file check CI runs: ``python tests/_repository_check.py [ROOT]``.

It names every problem it finds as ``<file>: <problem>`` and exits 1 when there is
one. It reads the open-source files, the Dependabot config and every workflow file;
a workflow must default to read-only permissions and pin each action to a commit SHA.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CHANGELOG.md",
    ".github/dependabot.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/publish.yml",
    "examples/basic-project/pyproject.toml",
    "examples/basic-project/tests/test_basic.py",
    "scripts/verify_dist.sh",
)
README_HEADINGS = (
    "## Status",
    "## Supported environments",
    "## Install",
    "## First task",
    "## Configuration",
    "## Development",
)
README_ENVIRONMENTS = ("Linux", "macOS", "Python 3.11", "pytest")
SECURITY_PHRASES = (
    "## Supported versions",
    "## Reporting a vulnerability",
    "private vulnerability reporting",
    "Report a vulnerability",
)
DEPENDABOT_ECOSYSTEMS = {"github-actions", "uv"}
READ_ONLY = ({"contents": "read"}, {})
PINNED = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")


def load_workflow(path: Path) -> dict:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if True in loaded:
        loaded["on"] = loaded.pop(True)
    return loaded


def workflow_problems(path: Path) -> list[str]:
    workflow = load_workflow(path)
    found = []
    if workflow.get("permissions") not in READ_ONLY:
        found.append(f"{path.name}: default permissions are not read-only")
    for job_name, job in (workflow.get("jobs") or {}).items():
        for step in job.get("steps", []):
            action = step.get("uses")
            if action is None or action.startswith(("./", "docker://")):
                continue
            if not PINNED.match(action):
                found.append(f"{path.name}: {job_name}: {action} is not SHA-pinned")
    return found


def readme_problems(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [
        f"{path.name}: missing {item!r}"
        for item in (*README_HEADINGS, *README_ENVIRONMENTS)
        if item not in text
    ]


def security_problems(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [
        f"{path.name}: missing {item!r}"
        for item in SECURITY_PHRASES
        if item not in text
    ]


def license_problems(root: Path) -> list[str]:
    text = (root / "LICENSE").read_text(encoding="utf-8")
    project = (root / "pyproject.toml").read_text(encoding="utf-8")
    found = []
    if "Apache License" not in text or "Version 2.0, January 2004" not in text:
        found.append("LICENSE: not the Apache-2.0 text")
    for line in (
        'license = "Apache-2.0"',
        'license-files = ["LICENSE"]',
        'readme = "README.md"',
    ):
        if line not in project:
            found.append(f"pyproject.toml: missing {line}")
    return found


def dependabot_problems(path: Path) -> list[str]:
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    found = []
    if config.get("version") != 2:
        found.append(f"{path.name}: version is not 2")
    rows = config.get("updates") or []
    covered = {row.get("package-ecosystem") for row in rows}
    for ecosystem in sorted(DEPENDABOT_ECOSYSTEMS - covered):
        found.append(f"{path.name}: no update entry for {ecosystem}")
    for row in rows:
        if not (row.get("schedule") or {}).get("interval"):
            found.append(f"{path.name}: {row.get('package-ecosystem')} has no schedule")
    return found


def problems(root: Path) -> list[str]:
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    found = [f"{name}: missing" for name in missing]
    if "README.md" not in missing:
        found += readme_problems(root / "README.md")
    if "SECURITY.md" not in missing:
        found += security_problems(root / "SECURITY.md")
    if "LICENSE" not in missing:
        found += license_problems(root)
    if ".github/dependabot.yml" not in missing:
        found += dependabot_problems(root / ".github" / "dependabot.yml")
    workflows = root / ".github" / "workflows"
    for path in sorted([*workflows.glob("*.yml"), *workflows.glob("*.yaml")]):
        found += workflow_problems(path)
    return found


def main(argv: list[str]) -> int:
    root = Path(argv[0]) if argv else Path(__file__).resolve().parent.parent
    found = problems(root)
    for line in found:
        print(line)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
