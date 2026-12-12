"""A failing test's report never carries a secret-named variable's value.

Measured 2026-11-27: a test handed ``os.environ.copy()`` to ``fleet_testkit.run(...,
check=True)``, the command failed, and pytest's long traceback printed that frame's
arguments, the whole environment, into the push gate's log. Each test here runs a real
nested pytest whose failing test hands a sentinel to a subprocess helper, and reads the
run's own output: the sentinel must be gone while the failure is still named.
"""

from __future__ import annotations

import pytest

SENTINEL = "vslp57-sentinel-value-0123456789"

FAILING_RUN = f"""
import os
import sys

import fleet_testkit


def test_helper_fails_with_a_secret_in_its_env():
    environment = {{**os.environ, "FIXTURE_API_TOKEN": "{SENTINEL}"}}
    fleet_testkit.run(
        [sys.executable, "-c", "raise SystemExit(3)"], env=environment, check=True
    )
"""

SMALL_ENV_RUN = f"""
import os
import sys

import fleet_testkit


def test_helper_fails_with_a_small_env():
    fleet_testkit.run(
        [sys.executable, "-c", "raise SystemExit(3)"],
        env={{"PATH": os.environ["PATH"], "FIXTURE_API_TOKEN": "{SENTINEL}"}},
        check=True,
    )
"""

EXPORTED_ASSERT = f"""
import os


def test_exported_secret_reaches_an_assertion(monkeypatch):
    monkeypatch.setenv("FIXTURE_SESSION_SECRET", "{SENTINEL}")
    assert os.environ["FIXTURE_SESSION_SECRET"] == "something else"
"""


@pytest.mark.parametrize(
    ("source", "args", "failure"),
    [
        pytest.param(
            FAILING_RUN, ("-rfE", "-vv"), "CalledProcessError", id="gate-flags"
        ),
        pytest.param(
            FAILING_RUN, ("-n", "1", "-rfE", "-vv"), "CalledProcessError", id="xdist"
        ),
        pytest.param(FAILING_RUN, ("-l",), "CalledProcessError", id="showlocals"),
        pytest.param(SMALL_ENV_RUN, (), "CalledProcessError", id="default-truncated"),
        pytest.param(EXPORTED_ASSERT, ("-vv",), "AssertionError", id="exported"),
    ],
)
def test_given_a_failing_test_with_a_secret_in_a_helper_env_when_pytest_reports_it_then_the_value_is_redacted_and_the_failure_named(
    nested, source, args, failure
):
    nested.write("test_secret_env.py", source)
    junit = nested.root / "report.xml"

    result = nested.run(*args, f"--junitxml={junit}", "test_secret_env.py")

    output = result.output
    observed = {
        "exit": result.returncode,
        "leaked_in_output": SENTINEL in output,
        "leaked_in_junit": SENTINEL in junit.read_text(encoding="utf-8"),
        "names_the_file": "test_secret_env.py" in output,
        "names_the_failure": failure in output,
        "marks_the_redaction": "[redacted]" in output,
    }
    assert observed == {
        "exit": 1,
        "leaked_in_output": False,
        "leaked_in_junit": False,
        "names_the_file": True,
        "names_the_failure": True,
        "marks_the_redaction": True,
    }
