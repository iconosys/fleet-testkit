"""The static gate must catch aliases, and must be shown catching nothing when off.

The rules run as TK010 and TK011 through ``fleet-testkit-lint``; the parity test at the end
holds the linter to exactly what these rules report on every fixture in this file.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fleet_testkit import lint
from fleet_testkit.astgate import ALLOW_COMMENT, AmbientViolation, check_source


def main(argv):
    return lint.main(["--root", argv[0], "--no-baseline", argv[0]])


VIOLATIONS = [
    ("import subprocess\nsubprocess.Popen(['x'])\n", "subprocess.Popen"),
    ("import subprocess\nsubprocess.run(['x'])\n", "subprocess.run"),
    ("import subprocess as sp\nsp.Popen(['x'])\n", "subprocess.Popen"),
    ("from subprocess import Popen\nPopen(['x'])\n", "subprocess.Popen"),
    ("from subprocess import run as go\ngo(['x'])\n", "subprocess.run"),
    ("import os\nos.system('x')\n", "os.system"),
    ("import os\nos.posix_spawn('/bin/x', ['x'], {})\n", "os.posix_spawn"),
    ("import os\nos.fork()\n", "os.fork"),
    ("import os\nos.execv('/bin/x', ['x'])\n", "os.execv"),
    (
        "import multiprocessing\nmultiprocessing.Process(target=None)\n",
        "multiprocessing.Process",
    ),
    ("import pty\npty.spawn(['x'])\n", "pty.spawn"),
    (
        "import asyncio\nasyncio.create_subprocess_exec('x')\n",
        "asyncio.create_subprocess_exec",
    ),
]


@pytest.mark.parametrize(
    ("source", "symbol"), VIOLATIONS, ids=[v[1] for v in VIOLATIONS]
)
def test_given_raw_spawn_shape_when_checked_then_reported(source, symbol):
    found = check_source(source, Path("sample.py"))
    assert [v.symbol for v in found] == [symbol]


def test_given_dotted_module_path_when_checked_then_still_resolved():
    source = (
        "import multiprocessing.context\nmultiprocessing.context.Process(target=None)\n"
    )
    assert [v.symbol for v in check_source(source, Path("s.py"))] == [
        "multiprocessing.Process"
    ]


def test_given_managed_spawn_when_checked_then_clean():
    source = "from fleet_testkit import spawn\nspawn.run(['x'])\nspawn.popen(['y'])\n"
    assert check_source(source, Path("s.py")) == []


def test_given_unrelated_run_attribute_when_checked_then_not_a_false_positive():
    # A method named `run` on something that is not subprocess must not trip it;
    # a gate that fires on innocent code gets disabled by the first person it annoys.
    source = "import mymodule\nmymodule.run(['x'])\nself_runner.Popen()\n"
    assert check_source(source, Path("s.py")) == []


def test_given_allow_comment_on_the_line_then_exempted():
    source = f"import subprocess\nsubprocess.Popen(['x'])  # {ALLOW_COMMENT}: bootstraps the venv\n"
    assert check_source(source, Path("s.py")) == []


def test_given_allow_comment_on_another_line_then_still_reported():
    # The allowance is scoped to its own call site, not to the file.
    source = f"import subprocess  # {ALLOW_COMMENT}\nsubprocess.Popen(['x'])\n"
    assert len(check_source(source, Path("s.py"))) == 1


def test_given_violating_file_when_cli_runs_then_exits_nonzero(tmp_path, capsys):
    bad = tmp_path / "test_bad.py"
    bad.write_text("import subprocess\nsubprocess.Popen(['x'])\n")
    assert main([str(tmp_path)]) == 1
    assert "raw process creation" in capsys.readouterr().err


def test_negative_control_given_clean_file_when_cli_runs_then_exits_zero(
    tmp_path, capsys
):
    # NEGATIVE CONTROL for the CLI: a directory with no violation must exit 0.
    # Without this, an always-failing gate would look identical to a working one.
    good = tmp_path / "test_good.py"
    good.write_text("from fleet_testkit import spawn\nspawn.run(['x'])\n")
    assert main([str(tmp_path)]) == 0
    assert capsys.readouterr().err == ""


# --- absence-named test reaching un-isolated ambient host state ----
#
# Frozen against the exact historical shape: `_guard()` shelled out with no
# `env=` at all, so `test_given_no_agents_dir_...` silently read whatever the
# real ~/.claude/agents on the authoring machine contained.

_UNAWARE_HELPER = """
import subprocess


def _guard(payload, cwd=None):
    return subprocess.run(["bash", "hook.sh"], cwd=cwd, capture_output=True)


def test_given_no_agents_dir_when_write_capable_type_then_still_blocks(tmp_path):
    result = _guard({"subagent_type": "engineer"}, tmp_path)
    assert result.returncode == 2
"""

_AWARE_HELPER = """
import os
import subprocess


def _guard(payload, cwd=None, user_config_dir=None):
    env = dict(os.environ)
    if user_config_dir is not None:
        env["CLAUDE_CONFIG_DIR"] = str(user_config_dir)
    return subprocess.run(
        ["bash", "hook.sh"], cwd=cwd, capture_output=True, env=env
    )


def test_given_no_agents_dir_when_write_capable_type_then_still_blocks(tmp_path):
    result = _guard(
        {"subagent_type": "engineer"}, tmp_path, user_config_dir=tmp_path / "cfg"
    )
    assert result.returncode == 2
"""


def test_given_historical_chassis_468_shape_when_checked_then_reported():
    found = [
        v
        for v in check_source(_UNAWARE_HELPER, Path("s.py"))
        if isinstance(v, AmbientViolation)
    ]
    assert [v.test_name for v in found] == [
        "test_given_no_agents_dir_when_write_capable_type_then_still_blocks"
    ]
    assert "_guard()" in found[0].detail


def test_given_the_historical_fix_shape_when_checked_then_clean():
    # Paired allow-path: the ONLY change from the violating sample above is
    # that `_guard` now threads an explicit `env=` and the test supplies its
    # override — the real historical fix. Proves the rule discriminates on
    # isolation, not merely on "this file mentions subprocess".
    found = [
        v
        for v in check_source(_AWARE_HELPER, Path("s.py"))
        if isinstance(v, AmbientViolation)
    ]
    assert found == []


def test_given_direct_unisolated_subprocess_in_absence_test_when_checked_then_reported():
    source = (
        "import subprocess\n\n\n"
        "def test_given_config_file_missing_then_fails_loud():\n"
        "    result = subprocess.run(['tool'], capture_output=True)\n"
        "    assert result.returncode != 0\n"
    )
    found = [
        v for v in check_source(source, Path("s.py")) if isinstance(v, AmbientViolation)
    ]
    assert len(found) == 1


def test_given_explicit_env_kwarg_on_the_same_call_when_checked_then_clean():
    # One-field change from the violation above: an explicit `env=` on the
    # exact call site is accepted outright, no fixture required.
    source = (
        "import subprocess\n\n\n"
        "def test_given_config_file_missing_then_fails_loud():\n"
        "    result = subprocess.run(['tool'], capture_output=True, env={})\n"
        "    assert result.returncode != 0\n"
    )
    found = [
        v for v in check_source(source, Path("s.py")) if isinstance(v, AmbientViolation)
    ]
    assert found == []


def test_given_monkeypatch_setenv_present_when_checked_then_clean():
    # monkeypatch.setenv edits the real os.environ a no-`env=` subprocess.run
    # inherits implicitly — genuine isolation, not merely a hint of one.
    source = _UNAWARE_HELPER.replace(
        "def test_given_no_agents_dir_when_write_capable_type_then_still_blocks(tmp_path):\n"
        '    result = _guard({"subagent_type": "engineer"}, tmp_path)\n',
        "def test_given_no_agents_dir_when_write_capable_type_then_still_blocks(\n"
        "    monkeypatch, tmp_path\n"
        "):\n"
        '    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))\n'
        '    result = _guard({"subagent_type": "engineer"}, tmp_path)\n',
    )
    found = [
        v for v in check_source(source, Path("s.py")) if isinstance(v, AmbientViolation)
    ]
    assert found == []


def test_given_the_same_unsafe_call_in_a_non_absence_named_test_when_checked_then_clean():
    # Discriminator check: the absence-name filter is doing real narrowing —
    # the identical unsafe shape under an ordinary name must not be flagged
    # (unscoped scanning trips on ~half the suite; see the module docstring).
    source = _UNAWARE_HELPER.replace(
        "test_given_no_agents_dir_when_write_capable_type_then_still_blocks",
        "test_given_engineer_type_when_write_capable_then_blocks",
    )
    found = [
        v for v in check_source(source, Path("s.py")) if isinstance(v, AmbientViolation)
    ]
    assert found == []


@pytest.mark.parametrize(
    ("body", "expected_symbol"),
    [
        # `key` is a bare Name, not a literal, so this isolates the call-shape
        # detector from the separate literal-argument detector exercised below.
        ("os.path.expanduser(key)", "os.path.expanduser"),
        ("Path.home()", "Path.home"),
        ("os.environ.get('HOME')", "os.environ.get"),
        ("os.getenv('HOME')", "os.getenv"),
    ],
)
def test_given_direct_ambient_symbol_in_absence_test_when_checked_then_reported(
    body, expected_symbol
):
    source = (
        "import os\nfrom pathlib import Path\n\n\n"
        "def test_given_config_key_missing_then_falls_back():\n"
        f"    value = {body}\n"
        "    assert value is not None\n"
    )
    found = [
        v for v in check_source(source, Path("s.py")) if isinstance(v, AmbientViolation)
    ]
    assert [v.detail for v in found] == [expected_symbol]


def test_given_hardcoded_home_literal_in_absence_test_when_checked_then_reported():
    # The literal has to be a Call argument to be visible to this detector —
    # see the docstring-false-positive test below for why a bare assignment
    # or prose mention is deliberately NOT scanned.
    source = (
        "def test_given_manifest_missing_then_reports_absent():\n"
        "    assert_path_absent('/Users/dev/projects')\n"
    )
    found = [
        v for v in check_source(source, Path("s.py")) if isinstance(v, AmbientViolation)
    ]
    assert len(found) == 1


def test_given_hardcoded_path_only_in_a_docstring_when_checked_then_not_a_false_positive():
    # A prose mention of a real path in a docstring is not a Call argument —
    # The historical fix's own docstring says "~/.claude/agents" in prose, and a
    # naive Constant-string scan would have flagged its own regression test.
    source = (
        "def test_given_no_agents_dir_when_write_capable_type_then_still_blocks():\n"
        "    '''No installed profiles is a hole: the developer's live\n"
        "    ~/.claude/agents at /Users/dev/projects must not leak in.'''\n"
        "    assert True\n"
    )
    found = [
        v for v in check_source(source, Path("s.py")) if isinstance(v, AmbientViolation)
    ]
    assert found == []


def test_given_allow_comment_on_the_ambient_call_when_checked_then_exempted():
    source = (
        f"import subprocess\n\n\n"
        "def test_given_config_file_missing_then_fails_loud():\n"
        f"    result = subprocess.run(['tool'], capture_output=True)  # {ALLOW_COMMENT}: no HOME dependency\n"
        "    assert result.returncode != 0\n"
    )
    found = [
        v for v in check_source(source, Path("s.py")) if isinstance(v, AmbientViolation)
    ]
    assert found == []


def test_given_ambient_violation_when_cli_runs_then_exits_nonzero_and_names_absence(
    tmp_path, capsys
):
    bad = tmp_path / "test_bad.py"
    bad.write_text(_UNAWARE_HELPER)
    assert main([str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert " TK011 " in err
    assert "ambient host state" in err


def test_negative_control_given_isolated_absence_test_when_cli_runs_then_ambient_rule_is_silent(
    tmp_path, capsys
):
    # NEGATIVE CONTROL, paired with the positive control above: the properly
    # fixed shape must not trip THIS rule. `_AWARE_HELPER` still uses raw
    # `subprocess.run` (the real historical fix does too — it drives a real
    # bash script boundary), so it still trips the unrelated
    # process-creation rule; that is expected and orthogonal, not asserted
    # away here.
    good = tmp_path / "test_good.py"
    good.write_text(_AWARE_HELPER)
    main([str(tmp_path)])
    err = capsys.readouterr().err
    assert " TK011 " not in err


PARITY_SOURCES = [
    *(source for source, _ in VIOLATIONS),
    "import multiprocessing.context\nmultiprocessing.context.Process(target=None)\n",
    "from fleet_testkit import spawn\nspawn.run(['x'])\nspawn.popen(['y'])\n",
    "import mymodule\nmymodule.run(['x'])\nself_runner.Popen()\n",
    f"import subprocess\nsubprocess.Popen(['x'])  # {ALLOW_COMMENT}: bootstraps the venv\n",
    f"import subprocess  # {ALLOW_COMMENT}: reason\nsubprocess.Popen(['x'])\n",
    _UNAWARE_HELPER,
    _AWARE_HELPER,
]


@pytest.mark.parametrize("source", PARITY_SOURCES)
def test_given_astgate_fixture_when_linted_then_tk010_and_tk011_match_astgate(
    tmp_path, source
):
    """The registry reports exactly what the two astgate rules report."""
    path = tmp_path / "test_fixture.py"
    path.write_text(source)
    settings = lint.load_settings(tmp_path)
    linted = {
        (v.rule, v.line, v.col)
        for v in lint.lint_file(path, settings)
        if v.rule in ("TK010", "TK011")
    }
    expected = {
        ("TK011" if isinstance(v, AmbientViolation) else "TK010", v.line, v.col)
        for v in check_source(source, path)
    }
    assert linted == expected
