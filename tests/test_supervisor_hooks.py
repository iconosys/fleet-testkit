"""The supervisor's protect hook: named in config, passed on argv, resolved only when used."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from fleet_testkit import client, policy
from fleet_testkit_nested_helpers import wait_path_gone

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX supervisor only"
)

HOOK_MODULE = """
import os
import pathlib
import sys

NOT_CALLABLE = 3


def protect(value):
    pathlib.Path(os.environ["SAMPLE_HOOK_RECORD"]).write_text(
        value + "\\n" + sys.argv[0]
    )
    return os.open(os.devnull, os.O_RDONLY)
"""

PASSING_TEST = """
def test_passes():
    assert True
"""

HOOKS_TABLE = (
    "[tool.fleet-testkit.hooks]\n"
    'supervisor_protect = "{hook}"\n'
    'supervisor_protect_when_env = "SAMPLE_BATCH"\n'
)


def _hooked_project(nested, hook: str) -> Path:
    nested.ini(testkit_lint="off")
    nested.write("sample_hooks.py", HOOK_MODULE)
    nested.write("test_sample.py", PASSING_TEST)
    (nested.root / "pyproject.toml").write_text(
        HOOKS_TABLE.format(hook=hook), encoding="utf-8"
    )
    return nested.root / "hook-record.txt"


def _env(nested, record: Path, **overrides) -> dict:
    return nested.env(
        SAMPLE_HOOK_RECORD=str(record),
        PYTHONPATH=os.pathsep.join(
            filter(None, (str(nested.root), nested.env().get("PYTHONPATH")))
        ),
        **overrides,
    )


def test_given_a_configured_hook_and_its_variable_when_a_run_starts_then_the_supervisor_calls_it_with_the_value(
    nested,
):
    record = _hooked_project(nested, "sample_hooks:protect")

    result = nested.run(env=_env(nested, record, SAMPLE_BATCH="leaf-1"))

    assert result.returncode == 0, result.output
    value, caller = record.read_text(encoding="utf-8").splitlines()
    assert value == "leaf-1"
    assert Path(caller).name == "supervisor_main.py", caller


def test_given_a_configured_hook_without_its_variable_when_a_run_starts_then_it_is_not_called(
    nested,
):
    record = _hooked_project(nested, "sample_hooks:protect")
    env = _env(nested, record)
    env.pop("SAMPLE_BATCH", None)

    result = nested.run(env=env)

    assert result.returncode == 0, result.output
    assert not record.exists()


@pytest.mark.parametrize(
    "hook",
    [
        "no_such_module_anywhere:protect",
        "sample_hooks:missing",
        "sample_hooks:NOT_CALLABLE",
    ],
    ids=["unimportable", "missing-attribute", "not-callable"],
)
def test_given_a_broken_hook_when_a_run_starts_then_the_run_stops_naming_the_hook(
    nested, hook
):
    record = _hooked_project(nested, hook)

    result = nested.run(env=_env(nested, record, SAMPLE_BATCH="leaf-1"))

    assert result.returncode != 0, result.output
    assert hook in result.output, result.output
    assert "passed" not in result.output


@pytest.mark.parametrize(
    "hook",
    ["no_such_module_anywhere:protect", "sample_hooks:NOT_CALLABLE"],
    ids=["unimportable", "not-callable"],
)
def test_given_a_broken_hook_on_argv_when_the_supervisor_starts_then_it_exits_non_zero_naming_it(
    tmp_path, monkeypatch, hook
):
    record = _hook_dir(tmp_path, monkeypatch)

    with policy.sanctioned(), pytest.raises(client.SupervisorStartError) as refused:
        client.start_supervisor(protect_hook=hook, protect_when_env="SAMPLE_BATCH")

    assert hook in str(refused.value)
    assert "rc=0" not in str(refused.value)
    assert not record.exists()


def test_given_a_pyproject_naming_a_hook_when_the_supervisor_gets_none_on_argv_then_it_calls_nothing(
    tmp_path, monkeypatch
):
    record = _hook_dir(tmp_path, monkeypatch)
    (tmp_path / "pyproject.toml").write_text(
        HOOKS_TABLE.format(hook="sample_hooks:protect"), encoding="utf-8"
    )

    with policy.sanctioned():
        _run_id, sock_path = client.start_supervisor()
    lease = client.LeaseClient(sock_path, role="run")
    lease.close()

    assert not record.exists(), "the supervisor read the hook from pyproject.toml"
    assert wait_path_gone(sock_path), "the supervisor never shut down"


def _hook_dir(tmp_path: Path, monkeypatch) -> Path:
    (tmp_path / "sample_hooks.py").write_text(HOOK_MODULE, encoding="utf-8")
    record = tmp_path / "record.txt"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLEET_TESTKIT_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("SAMPLE_BATCH", "leaf-1")
    monkeypatch.setenv("SAMPLE_HOOK_RECORD", str(record))
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, (str(tmp_path), os.environ.get("PYTHONPATH")))),
    )
    return record
