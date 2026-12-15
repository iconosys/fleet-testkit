"""The private-content scan: ``python tests/_private_content.py [ROOT]``.

No file in the package may carry a private tracker id, session name, internal reference or
home path. It names each match as ``<file>:<line>: <class>`` and exits 1 when there is one.

The scan reads every file under the package root, the baseline and the tests included,
and names the file, line and class of each match. Host and operator names need data the
package does not ship, so the repository the package is developed in scans for those.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import sys

PACKAGE = Path(__file__).resolve().parent.parent
SKIPPED_DIRS = frozenset(
    {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "dist", "build"}
)
_PLACEHOLDER_USER = (
    r"(?!(?:user|example(?:-user|-person)?|dev|runner)(?![A-Za-z0-9._-]))"
)
PATTERNS: Mapping[str, re.Pattern[str]] = {
    "tracker-id": re.compile(r"\b(?:AIH|KG|SW|DG|TSK|CORE)-[0-9A-Za-z]"),
    "tracker-slug": re.compile(
        r"(?i)\b(?:aih|tsk|kg|dg)-(?:[a-z]+-)*(?=[a-z]*[0-9])[a-z0-9]{3,6}\b"
    ),
    "session-name": re.compile(
        r"(?i)\b(?:aih|kg|sw|kc|dg|ai-cli)-(?:[a-z0-9]+-)*[0-9]+\b"
    ),
    "consumer-repository": re.compile(r"(?i)\bai[-_]harness\b|\bai[-_]chassis\b"),
    "internal-doc-path": re.compile(
        r"\bdocs/(?:designs|plans|research|bugs|audits|evidence|procedures|analysis|held)/"
    ),
    "change-reference": re.compile(
        r"(?i)\bPR\s*#?[0-9]{3,}\b|(?<![\w&])#[0-9]{4,}\b"
        r"|\b(?:commit|sha|at|base)\s+[0-9a-f]{7,40}\b|\b[0-9a-f]{7,12}\^"
    ),
    "home-path": re.compile(
        rf"(?<![\w}})])/(?:home|Users)/{_PLACEHOLDER_USER}[A-Za-z0-9][A-Za-z0-9._-]*"
        rf"|\b[A-Za-z]:\\+Users\\+{_PLACEHOLDER_USER}[A-Za-z0-9][A-Za-z0-9._-]*"
        r"|(?:~|\$HOME|\$\{HOME\})/projects(?![A-Za-z0-9._-])"
    ),
    "host-path": re.compile(r"(?<![\w.])/data/[A-Za-z]"),
}


def package_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        parts = set(path.relative_to(root).parts)
        if path.is_file() and not parts & SKIPPED_DIRS:
            if not any(part.endswith(".egg-info") for part in parts):
                yield path


def private_matches(root: Path, patterns: Mapping[str, re.Pattern[str]]) -> list[str]:
    found = []
    for path in package_files(root):
        text = path.read_bytes().decode("utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            for name, pattern in patterns.items():
                if pattern.search(line):
                    found.append(f"{path.relative_to(root)}:{number}: {name}")
    return found


def main(argv: list[str]) -> int:
    root = Path(argv[0]) if argv else PACKAGE
    found = private_matches(root, PATTERNS)
    for line in found:
        print(line)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
