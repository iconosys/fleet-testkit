"""Home fixtures the plugin gives every test.

``scratch_home`` is the boundary: every test runs with ``HOME`` (and ``USERPROFILE`` on
Windows, which ``Path.home()`` reads there) pointed at a fresh directory of its own, so a
test that reads ``~/.claude`` sees an empty scratch home on a developer's machine and on
the scheduled runner (``HOME=/nonexistent``) alike, and a child it starts inherits the
same scratch home. A test that wants a home of its own still sets ``HOME`` itself.

A test whose subject is the installed host itself carries one of the markers the
``testkit_real_home_markers`` ini option names, and keeps the inherited home; the opt-out
is a marker a reviewer sees on the test, never a silent default. ``INHERITED_HOME`` is the
home the run started with, taken when the plugin loads, for a guard that must name the
operator's real home to protect it.

``isolated_home`` is the opt-in widening TK009 names: a fresh home, with every XDG base
directory moved under it too. It is opt-in because suites pin some XDG directories on
purpose (a suite may share one ``XDG_STATE_HOME`` sandbox across workers for its locks).
"""

from __future__ import annotations

import os
from shutil import rmtree as _rmtree
from collections.abc import Iterator
from pathlib import Path

import pytest

HOME_KEYS = ("HOME", "USERPROFILE") if os.name == "nt" else ("HOME",)

XDG_HOMES = {
    "XDG_CONFIG_HOME": ".config",
    "XDG_CACHE_HOME": ".cache",
    "XDG_DATA_HOME": ".local/share",
    "XDG_STATE_HOME": ".local/state",
    "XDG_RUNTIME_DIR": ".run",
}

REAL_HOME_MARKERS_INI = "testkit_real_home_markers"

_PHASE_PASSED = pytest.StashKey[dict[str, bool]]()

INHERITED_HOME = Path.home()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini(
        REAL_HOME_MARKERS_INI,
        "Markers whose tests keep the inherited HOME instead of the per-test scratch "
        "home, for tests whose subject is the installed host.",
        type="linelist",
        default=[],
    )


def _fresh_home(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    home = tmp_path_factory.mktemp("home")
    for key in HOME_KEYS:
        monkeypatch.setenv(key, str(home))
    return home


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    report = yield
    item.stash.setdefault(_PHASE_PASSED, {})[report.when] = report.passed
    return report


def _discard_home(request: pytest.FixtureRequest) -> bool:
    """The ``tmp_path_retention_policy`` rule pytest applies to ``tmp_path``, for the home.

    The home comes from ``tmp_path_factory``, which that policy never cleans per test, so a
    red run kept one home per test until the whole run root aged out (two such
    roots held 1.1M inodes of a Linux host's tmpfs ``/tmp``).
    """
    if request.config.getini("tmp_path_retention_policy") != "failed":
        return False
    phases = request.node.stash.get(_PHASE_PASSED, {})
    return phases.get("setup", False) and phases.get("call", False)


@pytest.fixture(autouse=True)
def scratch_home(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    for name in request.config.getini(REAL_HOME_MARKERS_INI):
        if request.node.get_closest_marker(name) is not None:
            yield INHERITED_HOME
            return
    home = _fresh_home(tmp_path_factory, monkeypatch)
    yield home
    if _discard_home(request):
        _rmtree(home, ignore_errors=True)


@pytest.fixture
def isolated_home(
    scratch_home: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    home = scratch_home
    if not home.is_relative_to(tmp_path_factory.getbasetemp()):
        home = _fresh_home(tmp_path_factory, monkeypatch)
    for key, relative in XDG_HOMES.items():
        path = home / relative
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        monkeypatch.setenv(key, str(path))
    return home
