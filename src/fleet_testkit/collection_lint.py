"""The pytest collection check: lint every collected test file, and cap cases per function.

Registered by :mod:`fleet_testkit.plugin` (its ``pytest_plugins``) so every run that loads
the required plugin runs it, whatever ``testkit_enabled`` says; it holds no state outside
``config.stash``, so it is also safe to load alone in an in-process ``pytester`` run.

``testkit_lint`` (ini): ``off`` | ``warn`` | ``enforce`` (default ``off``; a repo opts in). At
``enforce`` a collected file with a violation outside the baseline, or one the linter cannot
evaluate, fails collection naming the file, line and rule; a function that collects more
than the case cap without ``@pytest.mark.exhaustive`` and is not baselined fails the same
way (TK013, the collected count the static rule cannot see).

A file's result is cached on its content, the linter version, the rule-set digest, the mode
and that file's slice of the baseline, so a warm collection re-reads one small cache
file per test file instead of re-parsing it.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from . import baseline as baseline_mod
from . import lint, settings

MODES = ("off", "warn", "enforce")
_STATE = pytest.StashKey["LintState"]()


def pytest_addoption(parser):
    parser.addini(
        "testkit_lint",
        "Test-authoring lint at collection: off, warn or enforce.",
        default="off",
    )
    parser.getgroup("fleet-testkit").addoption(
        "--testkit-lint-cases-out",
        action="store",
        default=None,
        metavar="FILE",
        help="Write a baseline line for every function over the case cap (seeding only).",
    )


@dataclass
class LintState:
    mode: str
    root: Path
    settings: lint.Settings | None = None
    known: frozenset[str] = frozenset()
    by_path: dict[str, list[str]] = field(default_factory=dict)
    error: str | None = None
    cache_dir: Path = field(default_factory=lambda: _cache_dir())
    digests: dict[str, str] = field(default_factory=dict)
    linted: int = 0
    cached: int = 0
    warnings: list[str] = field(default_factory=list)


def _cache_dir() -> Path:
    configured = os.environ.get("FLEET_TESTKIT_LINT_CACHE")
    if configured:
        return Path(configured)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "fleet-testkit" / "lint"


def pytest_configure(config):
    mode = str(config.getini("testkit_lint")).strip().lower()
    if mode not in MODES:
        raise pytest.UsageError(
            f"testkit_lint must be one of {', '.join(MODES)}, not {mode!r}"
        )
    config.addinivalue_line(
        "markers",
        "exhaustive: a full parametrize cross over the case cap; the PR lane runs its partitions",
    )
    try:
        configured = settings.for_config(config)
    except settings.SettingsError as exc:
        raise pytest.UsageError(f"fleet-testkit: {exc}") from exc
    state = LintState(mode=mode, root=configured.root)
    config.stash[_STATE] = state
    if mode == "off" and not config.getoption("--testkit-lint-cases-out"):
        return
    try:
        state.settings = lint.load_settings(state.root)
        state.known = baseline_mod.load(configured.baseline_path)
    except (lint.LintEvaluationError, baseline_mod.BaselineError) as exc:
        state.error = str(exc)
        return
    state.by_path = baseline_mod.by_path(state.known)


def _slice_digest(state: LintState, relpath: str) -> str:
    if relpath not in state.digests:
        state.digests[relpath] = baseline_mod.digest(state.by_path.get(relpath, ()))
    return state.digests[relpath]


def relpath_of(state: LintState, path: Path) -> str:
    text = os.fspath(path)
    prefix = os.fspath(state.root) + os.sep
    if text.startswith(prefix):
        return text[len(prefix) :].replace(os.sep, "/")
    return lint._relpath(state.root, Path(path))


def _cache_key(state: LintState, relpath: str, content: bytes) -> str:
    assert state.settings is not None
    parts = (
        relpath,
        hashlib.sha256(content).hexdigest(),
        lint.LINTER_VERSION,
        state.settings.digest,
        state.mode,
        _slice_digest(state, relpath),
    )
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _check_file(state: LintState, path: Path) -> tuple[list[str], str | None]:
    """Rendered violations outside the baseline, and an evaluation error (or ``None``)."""
    if state.error:
        return [], state.error
    assert state.settings is not None
    relpath = relpath_of(state, path)
    try:
        content = path.read_bytes()
    except OSError as exc:
        return [], f"{relpath}: cannot read: {exc}"
    key = _cache_key(state, relpath, content)
    clean = state.cache_dir / key[:2] / key
    entry = clean.with_name(f"{key}.json")
    if os.path.exists(clean):
        state.cached += 1
        return [], None
    try:
        rendered = json.loads(entry.read_text(encoding="utf-8"))["violations"]
        state.cached += 1
        return rendered, None
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        source = content.decode("utf-8")
        violations = lint.lint_source(source, relpath, state.settings, path)
    except UnicodeDecodeError as exc:
        return [], f"{relpath}: cannot read: {exc}"
    except lint.LintEvaluationError as exc:
        return [], str(exc)
    except Exception as exc:  # noqa: BLE001 - a crash in the linter refuses, never passes
        return [], f"{relpath}: linter crashed: {type(exc).__name__}: {exc}"
    state.linted += 1
    rendered = [v.render() for v in violations if v.baseline_line not in state.known]
    target = entry if rendered else clean
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        tmp.write_text(
            json.dumps({"violations": rendered}) if rendered else "", encoding="utf-8"
        )
        tmp.replace(target)
    except OSError:
        pass
    return rendered, None


def _refusal(relpath: str, rendered: list[str], error: str | None) -> str:
    if error:
        return (
            f"fleet-testkit lint (testkit_lint = enforce): evaluation error: {error}\n"
            "Collection refuses a file the linter cannot evaluate."
        )
    return (
        f"fleet-testkit lint (testkit_lint = enforce) refused {relpath}:\n"
        + "\n".join(f"  {line}" for line in rendered)
        + "\nFix each as its message says, or mark a reviewed line "
        "`# fleet-testkit: allow <reason>`. The baseline only shrinks."
    )


@pytest.hookimpl(tryfirst=True)
def pytest_collection(session):
    """Under xdist, warm the shared cache starting at this worker's share of the files.

    Every worker collects every file, so a cold cache would have each one lint the whole
    tree. Starting each worker at its own offset splits that work N ways; by the time a
    worker reaches another's share, those results are already cached.
    """
    state = session.config.stash.get(_STATE, None)
    worker = os.environ.get("PYTEST_XDIST_WORKER", "")
    count = os.environ.get("PYTEST_XDIST_WORKER_COUNT", "")
    if state is None or state.mode == "off" or state.error or not count.isdigit():
        return None
    if not worker.removeprefix("gw").isdigit():
        return None
    config = session.config
    from_testpaths = config.args_source == pytest.Config.ArgsSource.TESTPATHS
    base = Path(config.rootpath if from_testpaths else config.invocation_params.dir)
    targets = [arg.split("::", 1)[0] for arg in config.args]
    files = [p for p in lint.iter_test_files(base, targets) if p.name != "conftest.py"]
    start = len(files) * int(worker.removeprefix("gw")) // max(int(count), 1)
    for path in files[start:] + files[:start]:
        if path.is_file():
            _check_file(state, path)
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_make_collect_report(collector):
    if not isinstance(collector, pytest.Module):
        return None
    state = collector.config.stash.get(_STATE, None)
    if state is None or state.mode == "off":
        return None
    rendered, error = _check_file(state, Path(collector.path))
    if not rendered and not error:
        return None
    if state.mode == "warn":
        state.warnings.extend(rendered or [f"evaluation error: {error}"])
        return None
    return pytest.CollectReport(
        collector.nodeid,
        "failed",
        _refusal(relpath_of(state, Path(collector.path)), rendered, error),
        [],
    )


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(session, config, items):
    state = config.stash.get(_STATE, None)
    if state is None or (
        state.mode == "off" and not config.getoption("--testkit-lint-cases-out")
    ):
        return
    if state.settings is None:
        return
    counts: dict[tuple[Path, str], list[pytest.Item]] = {}
    for item in items:
        if not isinstance(item, pytest.Function):
            continue
        qualname = (
            f"{item.cls.__qualname__}.{item.originalname}"
            if item.cls
            else item.originalname
        )
        counts.setdefault((item.path, qualname), []).append(item)
    cap = state.settings.case_cap
    over: list[tuple[lint.Violation, pytest.Item]] = []
    for (path, qualname), members in counts.items():
        if len(members) <= cap or members[0].get_closest_marker("exhaustive"):
            continue
        relpath = relpath_of(state, path)
        line = (members[0].location[1] or 0) + 1
        over.append(
            (
                lint.Violation(
                    "TK013",
                    relpath,
                    line,
                    0,
                    qualname,
                    "",
                    f"{relpath}::{qualname} collects {len(members)} cases, cap {cap}",
                ),
                members[0],
            )
        )
    cases_out = config.getoption("--testkit-lint-cases-out")
    if cases_out and os.environ.get("PYTEST_XDIST_WORKER", "gw0") == "gw0":
        Path(cases_out).write_text(
            baseline_mod.render(v.baseline_line for v, _ in over), encoding="utf-8"
        )
    if state.mode == "off":
        return
    for violation, item in over:
        if violation.baseline_line in state.known:
            continue
        if state.mode == "warn":
            state.warnings.append(violation.render())
            continue
        report = pytest.CollectReport(
            item.parent.nodeid if item.parent is not None else item.nodeid,
            "failed",
            _refusal(violation.path, [violation.render()], None),
            [],
        )
        config.hook.pytest_collectreport(report=report)


def pytest_terminal_summary(terminalreporter, config):
    state = config.stash.get(_STATE, None)
    if state is None or state.mode == "off":
        return
    if state.warnings:
        terminalreporter.section(
            "fleet-testkit lint (testkit_lint = warn)", yellow=True
        )
        for line in state.warnings:
            terminalreporter.write_line(line)
    if config.option.verbose >= 0:
        terminalreporter.write_line(
            f"fleet-testkit lint: {state.linted} linted, {state.cached} cached (testkit_lint = {state.mode})"
        )
