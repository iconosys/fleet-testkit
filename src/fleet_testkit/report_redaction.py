"""Strip secret-named variables' values from a failing test's report.

pytest's long traceback prints every frame's arguments, so a test that hands
``os.environ.copy()`` to a subprocess helper prints the whole environment when the
helper raises, and the push gate writes that report to a log on disk. Measured
2026-11-27: a messaging token reached a gate log and, from there, a session
transcript.

The report is scrubbed after pytest builds it and before any reporter, the junit
writer or an xdist worker's serializer reads it. Three rules apply, because a
rendered report shows a value in three shapes:

* a value found under a secret-named key of any mapping reachable from the failing
  frames, or of ``os.environ``, is replaced wherever it appears;
* the head or tail of such a value beside pytest's ``...`` truncation marker is
  replaced, since ``saferepr`` cuts a long repr in the middle;
* the value of a secret-named key in a dict-shaped repr is replaced, which covers a
  mapping the frames no longer hold.

A secret name is an environment-variable-shaped name (upper case) containing one of
the credential words below. Lower-case keys are left alone: those are a test's own
data, and blanking them would hide the very values a failing assertion compares.
"""

from __future__ import annotations

import dataclasses
import os
import re
import types
from collections.abc import Mapping

REDACTED = "[redacted]"
MIN_SECRET_LENGTH = 6
ELLIPSIS = "..."
_WALK_DEPTH = 4
_WALK_BUDGET = 20000

_ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")
_CREDENTIAL_WORD = re.compile(
    r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE"
)
_PAIR = re.compile(
    r"""(?P<head>(?P<q>['"])(?P<name>[A-Z_][A-Z0-9_]*)(?P=q)\s*:\s*)"""
    r"""(?P<value>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")"""
)
_OPAQUE = (types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType)


def secret_name(name: object) -> bool:
    return (
        isinstance(name, str)
        and _ENV_NAME.fullmatch(name) is not None
        and _CREDENTIAL_WORD.search(name) is not None
    )


def _mapping_secrets(mapping: Mapping, found: set[str]) -> None:
    try:
        items = list(mapping.items())
    except Exception:
        return
    for name, value in items:
        if (
            secret_name(name)
            and isinstance(value, str)
            and len(value) >= MIN_SECRET_LENGTH
        ):
            found.add(value)


class _Walker:
    def __init__(self) -> None:
        self.found: set[str] = set()
        self.seen: set[int] = set()
        self.budget = _WALK_BUDGET

    def visit(self, obj: object, depth: int) -> None:
        if depth > _WALK_DEPTH or self.budget <= 0 or isinstance(obj, (str, bytes)):
            return
        if id(obj) in self.seen or isinstance(obj, _OPAQUE):
            return
        self.seen.add(id(obj))
        self.budget -= 1
        if isinstance(obj, Mapping):
            _mapping_secrets(obj, self.found)
            try:
                children = list(obj.values())
            except Exception:
                return
        elif isinstance(obj, (list, tuple, set, frozenset)):
            children = list(obj)
        else:
            try:
                children = list(vars(obj).values())
            except TypeError:
                return
        for child in children:
            self.visit(child, depth + 1)


def _exceptions(error: BaseException | None):
    seen: set[int] = set()
    pending = [error]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending += [current.__cause__, current.__context__]
        pending += list(getattr(current, "exceptions", ()))


def secret_values(error: BaseException | None) -> list[str]:
    """Secret values in ``os.environ`` and in every frame ``error`` passed through."""
    walker = _Walker()
    _mapping_secrets(os.environ, walker.found)
    for exception in _exceptions(error):
        tb = exception.__traceback__
        while tb is not None:
            try:
                local_values = list(tb.tb_frame.f_locals.values())
            except Exception:
                local_values = []
            for value in local_values:
                walker.visit(value, 0)
            tb = tb.tb_next
    forms = set(walker.found)
    forms |= {repr(value)[1:-1] for value in walker.found}
    return sorted(forms, key=len, reverse=True)


def _redact_pair(match: re.Match) -> str:
    if not secret_name(match["name"]):
        return match[0]
    quote = match["value"][0]
    return f"{match['head']}{quote}{REDACTED}{quote}"


def _cut_value_spans(text: str, values: list[str]) -> list[tuple[int, int]]:
    """Spans holding the head of a value just before ``...`` or its tail just after."""
    spans = []
    for mark in re.finditer(re.escape(ELLIPSIS), text):
        start, end = mark.start(), mark.end()
        before = text[max(0, start - MIN_SECRET_LENGTH) : start]
        after = text[end : end + MIN_SECRET_LENGTH]
        for value in values:
            if len(before) == MIN_SECRET_LENGTH and before in value:
                size = min(len(value), start)
                while (
                    size >= MIN_SECRET_LENGTH
                    and text[start - size : start] != value[:size]
                ):
                    size -= 1
                if size >= MIN_SECRET_LENGTH:
                    spans.append((start - size, start))
            if len(after) == MIN_SECRET_LENGTH and after in value:
                size = min(len(value), len(text) - end)
                while (
                    size >= MIN_SECRET_LENGTH
                    and text[end : end + size] != value[-size:]
                ):
                    size -= 1
                if size >= MIN_SECRET_LENGTH:
                    spans.append((end, end + size))
    return spans


def redact_text(text: str, values: list[str]) -> str:
    merged: list[list[int]] = []
    for start, end in sorted(_cut_value_spans(text, values)):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    for start, end in reversed(merged):
        text = text[:start] + REDACTED + text[end:]
    for value in values:
        text = text.replace(value, REDACTED)
    return _PAIR.sub(_redact_pair, text)


def _scrub(obj: object, values: list[str]) -> object:
    if isinstance(obj, str):
        return redact_text(obj, values)
    if isinstance(obj, list):
        obj[:] = [_scrub(item, values) for item in obj]
        return obj
    if isinstance(obj, tuple):
        return tuple(_scrub(item, values) for item in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            current = getattr(obj, field.name)
            scrubbed = _scrub(current, values)
            if scrubbed is not current:
                object.__setattr__(obj, field.name, scrubbed)
    return obj


def redact_report(report, error: BaseException | None) -> None:
    """Scrub ``report``'s failure text and captured sections in place."""
    values = secret_values(error)
    report.longrepr = _scrub(report.longrepr, values)
    report.sections = [
        (title, redact_text(content, values)) for title, content in report.sections
    ]
