"""The lint ratchet: one sorted line per known violation, which may only shrink.

Format: ``<path>\\t<rule>\\t<fingerprint>\\t<occurrence>``, sorted, LF, one
file at the root, named by the ``baseline_file`` setting. Git merges deletions of distinct lines without conflict, and the only
regeneration is a prune, which can remove lines and never add one.

The comparison is a set comparison against the baseline of the tree being evaluated: HEAD at
pre-commit, the merge base at pre-push, the target tip in CI and merge admission. A line the
branch itself added is therefore never baselined.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Iterable
from pathlib import Path

_FIELDS = 4


class BaselineError(Exception):
    """The baseline could not be read or parsed; every caller fails closed on it."""


def parse(text: str, source: str) -> frozenset[str]:
    lines = set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line:
            continue
        fields = line.split("\t")
        if len(fields) != _FIELDS or not fields[3].isdigit() or not all(fields):
            raise BaselineError(
                f"{source}:{number}: malformed baseline line {line!r} "
                "(expected <path>\\t<rule>\\t<fingerprint>\\t<occurrence>)"
            )
        lines.add(line)
    return frozenset(lines)


def load(path: Path) -> frozenset[str]:
    """The baseline at ``path``; a repo with no baseline file has an empty one."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return frozenset()
    except (OSError, UnicodeDecodeError) as exc:
        raise BaselineError(f"cannot read baseline {path}: {exc}") from exc
    return parse(text, str(path))


def load_ref(root: Path, ref: str, name: str) -> frozenset[str]:
    """Baseline ``name`` committed at ``ref``; absent there means empty, any git failure is an error."""
    spec = f"{ref}:{name}"
    try:
        exists = subprocess.run(
            ["git", "-C", str(root), "cat-file", "-e", spec],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if exists.returncode != 0:
            commit = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--verify", f"{ref}^{{commit}}"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if commit.returncode != 0:
                raise BaselineError(f"cannot resolve {ref!r}: {commit.stderr.strip()}")
            return frozenset()
        shown = subprocess.run(
            ["git", "-C", str(root), "show", spec],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BaselineError(f"cannot read {spec}: {exc}") from exc
    if shown.returncode != 0:
        raise BaselineError(f"cannot read {spec}: {shown.stderr.strip()}")
    return parse(shown.stdout, spec)


def render(lines: Iterable[str]) -> str:
    ordered = sorted(set(lines))
    return "".join(f"{line}\n" for line in ordered)


def write(path: Path, lines: Iterable[str]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(render(lines), encoding="utf-8", newline="\n")
    tmp.replace(path)


def added(new: Iterable[str], old: frozenset[str]) -> list[str]:
    return sorted(set(new) - old)


def path_of(line: str) -> str:
    return line.split("\t", 1)[0]


def rule_of(line: str) -> str:
    return line.split("\t", 2)[1]


def by_path(lines: Iterable[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for line in lines:
        grouped.setdefault(path_of(line), []).append(line)
    for entries in grouped.values():
        entries.sort()
    return grouped


def digest(lines: Iterable[str]) -> str:
    return hashlib.sha256(render(lines).encode()).hexdigest()
