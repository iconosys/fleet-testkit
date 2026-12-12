"""A --collect-only run must not require a supervisor, and a real run still must.

`pytest --collect-only` executes no test body, so it starts no test subprocess and
there is nothing for the supervisor to own. Demanding one anyway is not a stricter
guard, it is an outage: a consumer's push gate runs exactly
`pytest --collect-only -q`, so on a platform where the supervisor cannot start the
gate aborted before collecting a single test and no commit could be pushed at all.

The pair below is the whole point. Both runs are given a deliberately unstartable
supervisor, so the ONLY difference between them is `--collect-only`:

  collect-only  -> collects, because nothing can spawn
  real run      -> still refuses, because something can

Without the second case the first would pass just as well against a build that had
simply stopped enforcing containment, which is the failure this file exists to make
impossible to ship.
"""

from __future__ import annotations

# An over-long socket directory makes the supervisor unstartable on EVERY platform:
# client.socket_path_for compares the candidate path against _MAX_SOCKET_PATH_BYTES
# (100) unconditionally, so this reproduces "the supervisor cannot start" without
# depending on the host being Windows, and the test therefore fails for the right
# reason on a POSIX machine too.
_OVERLONG = "s" * 80


def _unstartable_env(nested, tmp_path):
    socket_dir = tmp_path / _OVERLONG
    socket_dir.mkdir(parents=True, exist_ok=True)
    return nested.env(FLEET_TESTKIT_SOCKET_DIR=str(socket_dir))


def _sample_suite(nested):
    nested.ini(testkit_enabled="true")
    nested.write(
        "test_sample.py",
        "def test_one():\n    assert True\n",
    )


def test_given_no_startable_supervisor_when_collecting_only_then_collection_succeeds(
    nested, tmp_path
):
    _sample_suite(nested)
    result = nested.run("--collect-only", env=_unstartable_env(nested, tmp_path))
    assert "could not start its supervisor" not in result.output, (
        "a collect-only run demanded a supervisor it does not need:\n" + result.output
    )
    assert result.returncode == 0, (
        f"collect-only exited {result.returncode}, expected 0:\n{result.output}"
    )
    assert "test_one" in result.output, (
        "collection reported success without naming the collected test:\n"
        + result.output
    )


def test_given_no_startable_supervisor_when_running_tests_then_the_run_is_refused(
    nested, tmp_path
):
    """The failure-path control: containment is still mandatory when bodies execute.

    This is what stops the fix above from being a blanket escape hatch. If this ever
    goes green, the guard has been disabled rather than narrowed.
    """
    _sample_suite(nested)
    result = nested.run(env=_unstartable_env(nested, tmp_path))
    assert result.returncode != 0, (
        "a real run started with no supervisor, so its subprocesses were unowned:\n"
        + result.output
    )
    assert "could not start its supervisor" in result.output, (
        "the run failed for some other reason, so this control proves nothing:\n"
        + result.output
    )
