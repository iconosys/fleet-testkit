"""The collection check: every collected test file is linted, and the case cap is enforced.

Each case collects a synthetic tree in process with ``pytester``, loading only
``fleet_testkit.collection_lint`` -- the module the required plugin registers -- because the
supervising half of ``fleet_testkit.plugin`` must never be loaded in process: it would stop
the outer run's own lease at unconfigure. One case runs a real child pytest to prove the
required plugin registers the check even while ``testkit_enabled = false``.
"""

from __future__ import annotations

import os
import statistics
import sys
import textwrap
import time

import pytest
from fleet_testkit import lint

ISOLATE = [
    "-p",
    "no:fleet_testkit",
    "-p",
    "no:fleet_testkit_temproot",
    "-p",
    "fleet_testkit.collection_lint",
]

SLEEPER = """
import time
from app import compute


def test_compute():
    time.sleep(0.2)
    assert compute(1) == 2
"""

CLEAN = """
from app import compute


def test_compute():
    assert compute(1) == 2
"""

GENERATED_CROSS = """
import pytest
from app import combine

CASES = [(a, b) for a in range({rows}) for b in range(1)]


@pytest.mark.parametrize(("a", "b"), CASES)
def test_combine(a, b):
    assert combine(a, b) >= 0
"""


@pytest.fixture
def tree(pytester, tmp_path, monkeypatch):
    monkeypatch.setenv("FLEET_TESTKIT_LINT_CACHE", str(tmp_path / "lint-cache"))
    for name in ("PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT"):
        monkeypatch.delenv(name, raising=False)
    pytester.makeini("[pytest]\ntestkit_lint = enforce\n")
    (pytester.path / "app.py").write_text(
        "def compute(x):\n    return x + 1\n\n\ndef combine(a, b):\n    return a + b\n"
    )
    return pytester


def _put(pytester, **files):
    for name, source in files.items():
        (pytester.path / f"{name}.py").write_text(source)


def _collect(pytester, *args):
    return pytester.runpytest_inprocess("--collect-only", "-q", *ISOLATE, *args)


def _seed(pytester):
    assert lint.main(["baseline", "seed", "--root", str(pytester.path), "."]) == 0


def test_given_violation_outside_baseline_at_enforce_when_collected_then_fails_naming_file_and_rule(
    tree,
):
    _put(tree, test_sleeper=SLEEPER)
    result = _collect(tree)
    assert result.ret != 0
    result.stdout.fnmatch_lines(["*test_sleeper.py:7:* TK001 *"])


def test_negative_control_given_clean_file_when_collected_then_passes(tree):
    _put(tree, test_clean=CLEAN)
    result = _collect(tree)
    assert result.ret == 0
    result.stdout.fnmatch_lines(["*test_compute*"])


def test_given_an_xdist_worker_when_collecting_cold_then_it_warms_the_cache_first(
    tree, monkeypatch
):
    _put(tree, test_sleeper=SLEEPER, test_clean=CLEAN)
    _seed(tree)
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw1")
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "2")
    warmed = _collect(tree, "-v")
    assert warmed.ret == 0
    warmed.stdout.fnmatch_lines(["*fleet-testkit lint: 2 linted, 2 cached*"])


def test_given_violation_in_baseline_when_collected_then_passes(tree):
    _put(tree, test_sleeper=SLEEPER)
    _seed(tree)
    assert _collect(tree).ret == 0


def test_given_warn_mode_when_collected_then_passes_and_reports(tree):
    _put(tree, test_sleeper=SLEEPER)
    result = _collect(tree, "-o", "testkit_lint=warn")
    assert result.ret == 0
    result.stdout.fnmatch_lines(["*test_sleeper.py:7:* TK001 *"])


def test_given_testkit_enabled_false_when_the_required_plugin_collects_then_lint_still_runs(
    pytester, tmp_path, managed_run
):
    pytester.makeini("[pytest]\ntestkit_enabled = false\ntestkit_lint = enforce\n")
    _put(pytester, test_sleeper=SLEEPER)
    result = managed_run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "fleet_testkit",
            "-p",
            "no:cacheprovider",
        ],  # fleet-testkit: allow plugin.py's own registration is the subject, and loading it in process would stop this run's lease
        cwd=pytester.path,
        env={**os.environ, "FLEET_TESTKIT_LINT_CACHE": str(tmp_path / "cache")},
        timeout=120,
    )
    out = result.stdout
    assert result.returncode != 0, out
    assert "DISABLED by testkit_enabled=false" in out
    assert "TK001" in out


@pytest.mark.parametrize(
    "change",
    ["content", "linter-version", "rule-set", "mode", "baseline"],
)
def test_given_changed_cache_input_when_collected_again_then_relints_else_reuses(
    tree, monkeypatch, change
):
    _put(tree, test_sleeper=SLEEPER, test_clean=CLEAN)
    _seed(tree)
    first = _collect(tree, "-v")
    first.stdout.fnmatch_lines(["*fleet-testkit lint: 2 linted, 0 cached*"])
    unchanged = _collect(tree, "-v")
    unchanged.stdout.fnmatch_lines(["*fleet-testkit lint: 0 linted, 2 cached*"])
    extra = []
    if change == "content":
        _put(tree, test_clean=CLEAN + "\n\nLIMIT = 1\n")
    elif change == "linter-version":
        monkeypatch.setattr(lint, "LINTER_VERSION", lint.LINTER_VERSION + "-next")
    elif change == "rule-set":
        (tree.path / "pyproject.toml").write_text(
            "[tool.fleet-testkit.lint]\ncase_cap = 40\n"
        )
    elif change == "mode":
        extra = ["-o", "testkit_lint=warn"]
    elif change == "baseline":
        baseline = tree.path / ".fleet-testkit-baseline.txt"
        baseline.write_text(baseline.read_text().replace("\t1\n", "\t2\n"))
    again = _collect(tree, "-v", *extra)
    if change == "content":
        again.stdout.fnmatch_lines(["*fleet-testkit lint: 1 linted, 1 cached*"])
    elif change == "baseline":
        again.stdout.fnmatch_lines(["*fleet-testkit lint: 1 linted, 1 cached*"])
    else:
        again.stdout.fnmatch_lines(["*fleet-testkit lint: 2 linted, 0 cached*"])


@pytest.mark.parametrize(
    ("arm", "named"),
    [
        ("malformed-baseline", "malformed baseline line"),
        ("crash", "linter crashed"),
        ("budget", "budget"),
        ("bad-config-row", "doc_consumers"),
    ],
)
def test_given_lint_cannot_evaluate_at_enforce_when_collected_then_fails_naming_the_error(
    tree, monkeypatch, arm, named
):
    _put(tree, test_clean=CLEAN)
    if arm == "malformed-baseline":
        (tree.path / ".fleet-testkit-baseline.txt").write_text("not a baseline line\n")
    elif arm == "crash":

        def explode(model):
            raise RuntimeError("rule blew up")

        monkeypatch.setattr(lint, "CHECKS", [*lint.CHECKS, explode])
    elif arm == "budget":
        (tree.path / "pyproject.toml").write_text(
            "[tool.fleet-testkit.lint]\nbudget_s = 0\n"
        )
    elif arm == "bad-config-row":
        (tree.path / "pyproject.toml").write_text(
            '[tool.fleet-testkit.lint]\ndoc_consumers_file = "config/test-gate.toml"\n'
        )
        (tree.path / "config").mkdir()
        (tree.path / "config" / "test-gate.toml").write_text(
            '[[doc_consumers]]\ndoc = "docs/gone.md"\nentry_point = "app.py:compute"\n'
        )
    result = _collect(tree)
    assert result.ret != 0
    assert "evaluation error" in result.stdout.str()
    assert named in result.stdout.str()


@pytest.mark.parametrize(("rows", "refused"), [(51, True), (50, False)])
def test_given_generated_cross_when_collected_then_cap_refuses_over_fifty(
    tree, rows, refused
):
    _put(tree, test_cross=GENERATED_CROSS.format(rows=rows))
    result = _collect(tree)
    if refused:
        assert result.ret != 0
        result.stdout.fnmatch_lines(["*TK013*test_cross.py::test_combine*51 cases*"])
    else:
        assert result.ret == 0


def test_given_generated_cross_marked_exhaustive_when_collected_then_passes(tree):
    source = GENERATED_CROSS.format(rows=60).replace(
        "@pytest.mark.parametrize", "@pytest.mark.exhaustive\n@pytest.mark.parametrize"
    )
    _put(tree, test_cross=source)
    assert _collect(tree).ret == 0


def test_given_cases_out_when_collected_then_baseline_seeded_from_it_passes_the_cap(
    tree,
):
    _put(tree, test_cross=GENERATED_CROSS.format(rows=60))
    cases = tree.path / "cases.txt"
    recorded = _collect(
        tree, "-o", "testkit_lint=off", f"--testkit-lint-cases-out={cases}"
    )
    assert recorded.ret == 0
    assert cases.read_text().count("\tTK013\t") == 1
    assert (
        lint.main(
            ["baseline", "seed", "--root", str(tree.path), "--cases", str(cases), "."]
        )
        == 0
    )
    assert _collect(tree).ret == 0


@pytest.mark.slow(
    reason="wall-clock benchmark of the lint overhead budget; timing asserts stay out of the PR lane"
)
def test_given_500_file_tree_when_collected_warm_then_lint_adds_at_most_ten_percent(
    tree,
):
    for index in range(500):
        (tree.path / f"test_file_{index:03d}.py").write_text(
            textwrap.dedent(
                f"""
                from app import compute


                def test_compute_{index}():
                    assert compute({index}) == {index + 1}
                """
            )
        )
    _collect(tree)
    disabled, warm = [], []
    for _ in range(5):
        for arm, args in ((disabled, ("-o", "testkit_lint=off")), (warm, ())):
            started = time.perf_counter()
            assert _collect(tree, *args).ret == 0
            arm.append(time.perf_counter() - started)
    ratio = statistics.median(warm) / statistics.median(disabled)
    print(
        f"500-file collection: lint-off median {statistics.median(disabled):.3f}s, warm median {statistics.median(warm):.3f}s, ratio {ratio:.3f}"
    )
    assert ratio <= 1.10
