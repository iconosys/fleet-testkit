"""The runtime audit hook: catches what the AST rule structurally cannot see."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest
from fleet_testkit_nested_helpers import SENTINEL, NestedRunner

import fleet_testkit
from fleet_testkit import identity, ledger, policy

INSTALLED_PACKAGE = Path(fleet_testkit.__file__).resolve().parent

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX process groups only"
)

# A raw spawn reached through a name bound at runtime. The AST rule cannot
# resolve this — the attribute lookup does not exist until the line executes —
# which is precisely why the audit hook is the load-bearing layer.
DYNAMIC_ALIAS = """
def test_dynamic_alias_raw_spawn():
    import importlib
    module = importlib.import_module("subprocess")
    launcher = getattr(module, "".join(["Po", "pen"]))
    proc = launcher(["bash", "-c", "echo hi"])
    proc.wait()
"""

DIRECT_RAW = """
def test_direct_raw_spawn():
    proc = subprocess.Popen(["bash", "-c", "echo hi"])
    proc.wait()
"""

OS_SYSTEM = """
def test_os_system():
    os.system("true")
"""


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("dynamic_alias", DYNAMIC_ALIAS),
        ("direct", DIRECT_RAW),
        ("os_system", OS_SYSTEM),
    ],
)
def test_given_enforce_mode_when_test_path_spawns_raw_then_test_fails(
    nested, sentinel_source, name, body
):
    nested.write("test_sample.py", sentinel_source(body))
    result = nested.run("--testkit-spawn-policy=enforce")
    assert result.returncode != 0, f"raw spawn ({name}) was allowed\n{result.output}"
    assert "unmanaged process creation" in result.output


def test_negative_control_given_policy_disabled_then_raw_spawn_is_allowed(
    nested, sentinel_source
):
    # NEGATIVE CONTROL. Same source, policy switched off at the hook: the run
    # must pass, proving the enforcement above is doing the work.
    nested.write("test_sample.py", sentinel_source(DYNAMIC_ALIAS))
    env = nested.env(
        FLEET_TESTKIT_NEGATIVE_CONTROL="1", FLEET_TESTKIT_DISABLE="spawn_policy"
    )
    result = nested.run("--testkit-spawn-policy=enforce", env=env)
    assert result.returncode == 0, (
        f"negative control was still rejected — the policy proves nothing\n{result.output}"
    )


def test_given_warn_mode_when_test_path_spawns_raw_then_warns_without_failing(
    nested, sentinel_source
):
    nested.write("test_sample.py", sentinel_source(DIRECT_RAW))
    result = nested.run("--testkit-spawn-policy=warn")
    assert result.returncode == 0, f"warn mode failed the run\n{result.output}"
    # The summary section, not the hook's stderr write: inside a passing test
    # that write is captured and therefore never shown, which would make WARN
    # mode silent — a migration aid nobody can see is not a migration aid.
    assert "unmanaged process creation" in result.output
    assert "test_sample.py" in result.output
    # the violation is also DURABLE, in the run's own ledger, naming
    # the file, line and test -- and digested with the same function the supervisor
    # uses, so a process this raw spawn leaves behind joins back to this record.
    violations = nested.ledger_records("violation")
    assert len(violations) == 1, violations
    [violation] = violations
    assert violation["file"].endswith("test_sample.py")
    assert isinstance(violation["line"], int) and violation["line"] > 0
    assert violation["nodeid"] == "test_sample.py::test_direct_raw_spawn"
    assert violation["cmd_digest"] == ledger.cmd_digest(["bash", "-c", "echo hi"])
    assert violation["run_id"] == nested.ledger_records("run_origin")[0]["run_id"]


def test_given_enforce_in_the_ini_and_no_flag_then_a_raw_spawn_still_fails(
    nested, sentinel_source
):
    """The ini key alone must enforce, with nothing on the command line.

    Every arm above passes `--testkit-spawn-policy` explicitly, so all of them would
    keep passing if the ini key were ignored outright. A repo turns the policy up by
    writing `testkit_spawn_policy = enforce` in its own `[tool.pytest.ini_options]`
    and running a bare `pytest`, and that is the path a consumer turning it up would land on --
    so it is the path that needs an arm of its own.
    """
    nested.write("test_sample.py", sentinel_source(DIRECT_RAW))
    nested.ini(testkit_spawn_policy="enforce")

    result = nested.run()  # deliberately no --testkit-spawn-policy

    assert result.returncode != 0, (
        "the ini key did not enforce without the flag, so a repo cannot turn the "
        f"policy up from its own configuration\n{result.output}"
    )
    assert "unmanaged process creation" in result.output


def test_negative_control_given_warn_in_the_ini_and_no_flag_then_the_run_passes(
    nested, sentinel_source
):
    """NEGATIVE CONTROL for the arm above: same file, same absent flag, `warn` instead.

    Without this, a nested run that failed for any unrelated reason -- a missing
    supervisor, a bad ini, a collection error -- would satisfy the `returncode != 0`
    assertion above and the arm would prove nothing about the policy.
    """
    nested.write("test_sample.py", sentinel_source(DIRECT_RAW))
    nested.ini(testkit_spawn_policy="warn")

    result = nested.run()

    assert result.returncode == 0, (
        f"`warn` in the ini failed the run, so the arm above is not about enforce\n"
        f"{result.output}"
    )
    assert "unmanaged process creation" in result.output


def test_given_disable_switch_without_the_arming_token_then_it_is_refused(
    nested, sentinel_source
):
    """The negative-control escape hatch must not be reachable by accident.

    Setting FLEET_TESTKIT_DISABLE alone does nothing; the arming token has to be
    set too. Otherwise the switch built to prove the guard works would become
    the switch used to turn it off.
    """
    nested.write("test_sample.py", sentinel_source(DIRECT_RAW))
    env = nested.env(FLEET_TESTKIT_DISABLE="spawn_policy")  # no arming token
    result = nested.run("--testkit-spawn-policy=enforce", env=env)
    assert result.returncode != 0, (
        "FLEET_TESTKIT_DISABLE worked without the arming token — the escape hatch "
        f"is reachable by accident\n{result.output}"
    )


def test_given_managed_spawn_when_policy_enforced_then_allowed(nested, sentinel_source):
    """The sanctioned route must not trip the hook it is exempt from."""
    nested.write(
        "test_sample.py",
        sentinel_source(
            f"""
def test_managed_spawn_is_allowed(managed_spawn):
    handle = managed_spawn(["bash", "-c", {SENTINEL!r}])
    record(handle.pgid)
    handle.reap()
"""
        ),
    )
    result = nested.run("--testkit-spawn-policy=enforce")
    assert result.returncode == 0, (
        f"the managed spawn API tripped its own policy\n{result.output}"
    )


def test_given_an_xdist_run_of_spawn_free_tests_then_no_worker_records_a_violation(
    nested,
):
    """Xdist's own worker start-up must not read as a raw spawn.

    Each worker's ``pytest_sessionstart`` reports ``platform.platform()``, which on
    Linux runs ``uname -p`` once per process. Every frame below it is library code
    down to execnet's exec'd bootstrap, so the policy recorded one UNATTRIBUTED
    ``<string>:8`` violation per worker in every ``-n`` run, a standing false row in
    the ledger that no test can own or clear.
    """
    nested.write(
        "test_sample.py", "def test_one():\n    pass\n\n\ndef test_two():\n    pass\n"
    )
    result = nested.run("-n", "2", "--testkit-spawn-policy=warn")
    assert result.returncode == 0, result.output
    violations = nested.ledger_records("violation")
    assert violations == [], f"{violations}\n{result.output}"


def test_given_an_xdist_run_when_test_code_itself_runs_uname_then_it_is_still_recorded(
    nested,
):
    """The warm-up exempts xdist's probe, never the same command from a test.

    The worker-start fix runs ``uname -p`` once under ``sanctioned()``. A test line that
    spawns that command raw must still be caught and attributed to that line, so the
    warm-up cannot hide a genuine unmanaged spawn.
    """
    nested.write(
        "test_sample.py",
        "import subprocess\n"
        "\n"
        "\n"
        "def test_raw_uname():\n"
        "    subprocess.run(['uname', '-p'], capture_output=True, check=False)\n",
    )
    result = nested.run("-n", "2", "--testkit-spawn-policy=warn")
    assert result.returncode == 0, result.output
    popen_rows = [
        row
        for row in nested.ledger_records("violation")
        if row["event"] == "subprocess.Popen"
    ]
    assert len(popen_rows) == 1, f"{popen_rows}\n{result.output}"
    [row] = popen_rows
    assert row["cmd_digest"] == ledger.cmd_digest(["uname", "-p"])
    assert row["attribution"] == policy.ATTRIBUTED
    assert row["file"].endswith("test_sample.py")
    assert row["nodeid"] == "test_sample.py::test_raw_uname"


class TestViolationRecordFields:
    """The record the hook persists must join to what the reaper sees."""

    @pytest.mark.parametrize(
        ("event", "args"),
        [
            ("subprocess.Popen", ("bash", ["bash", "-c", "x"], None, None)),
            ("os.posix_spawn", ("/bin/bash", ["bash", "-c", "x"], {})),
            ("os.exec", ("/bin/bash", ["bash", "-c", "x"], {})),
            ("os.spawn", (0, "/bin/bash", ["bash", "-c", "x"], {})),
            ("subprocess.Popen", ("bash", (b"bash", b"-c", b"x"), None, None)),
        ],
    )
    def test_the_digest_equals_the_supervisors_for_the_same_argv(self, event, args):
        assert policy._argv_digest(event, args) == ledger.cmd_digest(
            ["bash", "-c", "x"]
        )

    def test_os_system_digests_the_command_as_one_token(self):
        assert policy._argv_digest("os.system", ("true",)) == ledger.cmd_digest(
            ["true"]
        )

    @pytest.mark.parametrize(
        ("event", "args"),
        [("os.fork", ()), ("_posixsubprocess.fork_exec", ([b"x"], [b"x"], None))],
    )
    def test_events_carrying_no_argv_yield_no_digest(self, event, args):
        assert policy._argv_digest(event, args) is None

    def test_the_current_nodeid_is_read_without_its_stage_suffix(self, monkeypatch):
        monkeypatch.setenv(
            "PYTEST_CURRENT_TEST", "tests/test_a.py::test_x[a (b)] (call)"
        )
        assert policy.current_nodeid() == "tests/test_a.py::test_x[a (b)]"
        monkeypatch.delenv("PYTEST_CURRENT_TEST")
        assert policy.current_nodeid() is None

    def test_one_popen_call_persists_one_record_not_one_per_audit_event(
        self, monkeypatch
    ):
        """`Popen` raises its own event and then `fork_exec` from the same frame."""
        monkeypatch.setattr(policy.POLICY, "ledger", ledger.Ledger("unit-run"))
        monkeypatch.setattr(policy.POLICY, "_persisted", set())
        site = {"file": "/repo/tests/t.py", "line": 3, "nodeid": "t.py::t"}
        policy._persist(
            dict(site, event="subprocess.Popen", cmd_digest=ledger.cmd_digest(["x"]))
        )
        policy._persist(dict(site, event="_posixsubprocess.fork_exec", cmd_digest=None))
        policy._persist(
            dict(site, event="subprocess.Popen", cmd_digest=ledger.cmd_digest(["y"]))
        )

        records = [
            r for r in ledger.Ledger("unit-run").read()[0] if r["kind"] == "violation"
        ]
        assert [r["cmd_digest"] for r in records] == [
            ledger.cmd_digest(["x"]),
            ledger.cmd_digest(["y"]),
        ]

    def test_a_hook_with_no_ledger_persists_nothing_and_raises_nothing(
        self, monkeypatch
    ):
        monkeypatch.setattr(policy.POLICY, "ledger", None)
        policy._persist({"file": "/f", "line": 1, "cmd_digest": None})


def test_given_the_identity_fallback_probe_then_no_violation_is_attributed_to_its_caller(
    tmp_path,
):
    """This package's OWN `ps` fallback must not be reported against a test line.

    The hook attributes a spawn to the innermost test-path frame, so an unsanctioned
    probe inside `identity` surfaces as a violation at whatever line called
    `residue.find` -- advising "use fleet_testkit.spawn" at a call site that creates no
    process. Measured on a host with no readable `/proc`:
    `test_scratch_residue.py` reported 10 call sites, three of them (191, 218, 357) plain
    `residue.find` calls.

    `procfs_root=` forces the fallback rung on EVERY host, which is what keeps this test
    able to fail on Linux as well -- there the first rung would otherwise answer from
    procfs and no process would be created at all.
    """
    assert any(__file__.startswith(root) for root in policy.POLICY.test_roots), (
        "this file is not inside the configured test roots, so the policy would "
        "attribute nothing here and this test could not fail"
    )
    before = len(policy.POLICY.violations)

    token = identity.start_token(os.getpid(), procfs_root=tmp_path / "absent-procfs")

    assert token is not None, (
        "the `ps` fallback did not produce a token, so no subprocess was created and "
        "this test is not exercising the probe it names"
    )
    assert policy.POLICY.violations[before:] == [], (
        "the identity ladder's own probe was reported as an unmanaged test-path spawn"
    )


# --------------------------------------------------------------- who asked
#
# A `tests/` directory beside production code, so the nested run's default test root is
# `tests/` and a module at the nested root is PRODUCTION code to the policy. `python -m
# pytest` puts the cwd on sys.path, which is how the nested tests import their neighbours.

PRODUCTION_MODULE = """
import subprocess


def ship(argv):
    # Production code creating a process in-process on a test's behalf: a direct,
    # short-lived child of the pytest process, not a test payload.
    return subprocess.run(argv, check=True)
"""

TEST_THROUGH_PRODUCTION = """
import prod_helper


def test_production_spawns_on_my_behalf():
    prod_helper.ship(["true"])
"""

TEST_LINE_SPAWNS = """
import subprocess


def test_i_spawn_raw_myself():
    subprocess.run(["true"], check=True)
"""

TEST_PATH_HELPER = """
import subprocess


def spawn_for(argv):
    return subprocess.run(argv, check=True)
"""

TEST_THROUGH_TEST_PATH_HELPER = """
import helpers


def test_my_own_helper_spawns():
    helpers.spawn_for(["true"])
"""

TEST_THROUGH_EXEC_STRING = """
import subprocess


def test_spawn_from_an_exec_string():
    exec("subprocess.run(['true'], check=True)", {"subprocess": subprocess})
"""


def _write_two_root_layout(nested, test_body: str, **neighbours: str) -> None:
    (nested.root / "tests").mkdir(exist_ok=True)
    nested.write("tests/test_sample.py", test_body)
    for name, source in neighbours.items():
        nested.write(name, source)


class TestTheInnermostFrameDecides:
    """Attribute the spawn to who CREATED it.

    Measured before this change: 571 of 856 runtime violation sites
    were production code under ``scripts/`` spawning in-process, each blamed on the test
    line that called it, so a consumer test file with zero raw spawns
    left and still failed under ``enforce``.
    """

    def test_given_production_code_spawns_on_a_tests_behalf_then_no_violation(
        self, nested
    ):
        _write_two_root_layout(
            nested, TEST_THROUGH_PRODUCTION, **{"prod_helper.py": PRODUCTION_MODULE}
        )
        result = nested.run("--testkit-spawn-policy=enforce")
        assert result.returncode == 0, (
            f"a production spawn was blamed on the calling test line\n{result.output}"
        )
        assert "unmanaged process creation" not in result.output
        assert nested.ledger_records("violation") == []

    def test_given_the_same_layout_when_the_test_line_spawns_then_it_is_still_caught(
        self, nested
    ):
        # NEGATIVE CONTROL for the arm above: the only difference is WHO calls
        # subprocess, so a pass here proves the layout, not the policy, was not what
        # let the production spawn through.
        _write_two_root_layout(nested, TEST_LINE_SPAWNS)
        result = nested.run("--testkit-spawn-policy=enforce")
        assert result.returncode != 0, (
            f"a raw spawn on the test line was allowed\n{result.output}"
        )
        assert "unmanaged process creation" in result.output

    def test_given_a_test_path_helper_spawns_then_the_helper_line_is_named(
        self, nested
    ):
        _write_two_root_layout(
            nested,
            TEST_THROUGH_TEST_PATH_HELPER,
            **{"tests/helpers.py": TEST_PATH_HELPER},
        )
        result = nested.run("--testkit-spawn-policy=warn")
        assert result.returncode == 0, result.output
        [violation] = nested.ledger_records("violation")
        assert violation["file"].endswith(os.path.join("tests", "helpers.py")), (
            violation
        )
        assert violation["attribution"] == policy.ATTRIBUTED
        assert violation["nodeid"].endswith("::test_my_own_helper_spawns")

    def test_given_an_unresolvable_innermost_frame_then_the_violation_is_recorded_unattributed(
        self, nested
    ):
        _write_two_root_layout(nested, TEST_THROUGH_EXEC_STRING)
        result = nested.run("--testkit-spawn-policy=warn")
        assert result.returncode == 0, result.output
        assert "UNATTRIBUTED" in result.output, result.output
        [violation] = nested.ledger_records("violation")
        assert violation["attribution"] == policy.UNATTRIBUTED
        assert violation["file"] == "<string>"
        assert violation["nodeid"].endswith("::test_spawn_from_an_exec_string")


class TestLibraryFrameClassification:
    @pytest.mark.parametrize(
        "filename",
        [
            policy.__file__,
            os.__file__ if hasattr(os, "__file__") else "<frozen os>",
            "<frozen os>",
            "<frozen importlib._bootstrap>",
            pytest.__file__,
        ],
    )
    def test_interpreter_and_installed_code_is_transparent(self, filename):
        assert policy._is_library_frame(filename), filename

    @pytest.mark.parametrize(
        "filename",
        [__file__, "<frozen myapp.main>", "<string>", "", "/repo/scripts/x.py"],
    )
    def test_project_code_and_unresolvable_names_are_not(self, filename):
        assert not policy._is_library_frame(filename), filename

    def test_called_from_this_test_line_then_attributed_here(self):
        assert any(__file__.startswith(root) for root in policy.POLICY.test_roots)
        attribution = policy._attribute()
        assert attribution is not None
        file, line, kind = attribution
        assert file == __file__ and kind == policy.ATTRIBUTED and line > 0

    def test_given_bytecode_cached_under_a_moved_checkouts_path_then_frames_resolve_by_module_file(
        self, tmp_path
    ):
        """Pytest's assertion-rewrite cache reuses a pyc whose source mtime and size
        match, and its loader never rewrites ``co_filename``, so a checkout that was MOVED keeps
        the old path in every rewritten module, this plugin included. Measured: the session home
        renamed `.worktrees/session-2` -> `session-host-2` read ``co_filename`` under `session-2`, so the
        policy's own `_hook` frame matched neither `_PACKAGE_ROOT` nor a test root, `_attribute`
        returned None for every spawn, and the policy recorded nothing: it failed open. A
        function-level test because building a stale rewrite cache through the nested runner
        means moving a checkout mid-test; the frame shape below is exactly what that leaves.
        """
        gone = tmp_path / "moved-away"
        # A test-path caller whose code names a path that no longer exists.
        caller = compile(
            "result = policy._attribute()", str(gone / "tests" / "test_x.py"), "exec"
        )
        namespace = {"policy": policy, "__file__": __file__}
        exec(caller, namespace)
        file, _line, kind = namespace["result"]
        assert (file, kind) == (__file__, policy.ATTRIBUTED)

        # This package's own frames under the stale path stay transparent.
        relay = compile(
            "def relay():\n    return policy._attribute()\n",
            str(gone / "fleet_testkit" / "policy.py"),
            "exec",
        )
        package_globals = {"policy": policy, "__file__": policy.__file__}
        exec(relay, package_globals)
        file, _line, kind = package_globals["relay"]()
        assert (file, kind) == (__file__, policy.ATTRIBUTED)

    def test_called_through_an_exec_string_then_unattributed(self):
        namespace = {"policy": policy}
        exec("result = policy._attribute()", namespace)
        assert namespace["result"][0] == "<string>"
        assert namespace["result"][2] == policy.UNATTRIBUTED

    def test_called_from_a_module_outside_every_test_root_then_none(self, tmp_path):
        import importlib.util

        module_path = tmp_path / "production_module.py"
        module_path.write_text(
            "from fleet_testkit import policy\n\n\ndef ask():\n    return policy._attribute()\n",
            encoding="utf-8",
        )
        assert not any(
            str(module_path).startswith(root) for root in policy.POLICY.test_roots
        )
        spec = importlib.util.spec_from_file_location("production_module", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.ask() is None

    def test_transparent_wrapper_code_is_skipped_while_unregistered_sibling_is_attributed(
        self,
    ):
        probe_globals: dict[str, object] = {
            "policy": policy,
            "__file__": __file__,
            "__fleet_testkit_transparent_codes__": set(),
        }
        code = compile(
            "def transparent_relay():\n"
            "    return policy._attribute()\n"
            "def opaque_sibling():\n"
            "    return policy._attribute()\n",
            __file__,
            "exec",
        )
        exec(code, probe_globals)
        transparent = probe_globals["transparent_relay"]
        opaque = probe_globals["opaque_sibling"]
        probe_globals["__fleet_testkit_transparent_codes__"].add(transparent.__code__)

        opaque_call_line = 4
        file, line, kind = transparent()
        assert (file, kind) == (__file__, policy.ATTRIBUTED)
        assert line > opaque_call_line

        opaque_file, opaque_line, opaque_kind = opaque()
        assert (opaque_file, opaque_kind) == (__file__, policy.ATTRIBUTED)
        assert opaque_line == opaque_call_line

    def test_given_stale_bytecode_whose_old_path_still_exists_then_same_basename_resolves_to_module_file(
        self, tmp_path
    ):
        """When a checkout is copied or its old path is recreated on disk,
        ``os.path.exists(co_filename)`` is True even though pytest's assertion-rewrite
        cache still carries the old checkout's path. Same-basename stale bytecode must
        still resolve via ``__file__``, while an existing file with a different basename
        compiled into a module's globals keeps its own path.
        """
        sibling_policy = tmp_path / "sibling-checkout" / "fleet_testkit" / "policy.py"
        sibling_policy.parent.mkdir(parents=True)
        sibling_policy.write_text("", encoding="utf-8")

        relay = compile(
            "def relay():\n    return policy._attribute()\n",
            str(sibling_policy),
            "exec",
        )
        package_globals = {"policy": policy, "__file__": policy.__file__}
        exec(relay, package_globals)
        file, _line, kind = package_globals["relay"]()
        assert (file, kind) == (__file__, policy.ATTRIBUTED)

        different_file = tmp_path / "other_script.py"
        different_file.write_text("", encoding="utf-8")
        caller = compile("result = policy._attribute()", str(different_file), "exec")
        namespace = {"policy": policy, "__file__": __file__}
        exec(caller, namespace)
        assert namespace["result"] is None


def _isolated_runner_env(runner: NestedRunner) -> dict[str, str]:
    env = runner.env()
    env.pop("PYTHONPYCACHEPREFIX", None)
    env["PYTHONPATH"] = str(runner.src_dir)
    return env


def test_given_copied_checkout_with_warm_pyc_and_original_still_on_disk_then_spawn_policy_still_enforces(
    tmp_path,
):
    """A copied or recreated checkout whose pytest-rewritten ``policy.*.pyc``
    names an old path that STILL EXISTS on disk must still enforce the spawn policy.
    """
    old_wt = tmp_path / "old_wt"
    shutil.copytree(
        INSTALLED_PACKAGE,
        old_wt / "src" / "fleet_testkit",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (old_wt / "pytest.ini").write_text(
        "[pytest]\ntestpaths = tests\n", encoding="utf-8"
    )
    (old_wt / "tests").mkdir(parents=True)
    (old_wt / "tests" / "test_warm.py").write_text(
        "def test_warm():\n    assert True\n", encoding="utf-8"
    )
    warm_runner = NestedRunner(
        tmp_path / "warm-state", root=old_wt, src_dir=old_wt / "src"
    )
    try:
        warm = warm_runner.run(
            "-o",
            "testkit_lint=off",
            str(old_wt / "tests" / "test_warm.py"),
            env=_isolated_runner_env(warm_runner),
        )
    finally:
        warm_runner.cleanup()
    assert warm.returncode == 0, warm.output
    rewritten_pycs = list(
        (old_wt / "src" / "fleet_testkit" / "__pycache__").glob("policy.*pytest*.pyc")
    )
    assert rewritten_pycs, "expected pytest assertion-rewrite pyc for policy.py"

    copied_wt = tmp_path / "copied_wt"
    shutil.copytree(old_wt, copied_wt)
    (copied_wt / "tests" / "test_raw.py").write_text(TEST_LINE_SPAWNS, encoding="utf-8")

    copied_runner = NestedRunner(
        tmp_path / "copied-state", root=copied_wt, src_dir=copied_wt / "src"
    )
    try:
        result = copied_runner.run(
            "-o",
            "testkit_lint=off",
            "--testkit-spawn-policy=enforce",
            str(copied_wt / "tests" / "test_raw.py"),
            env=_isolated_runner_env(copied_runner),
        )
    finally:
        copied_runner.cleanup()
    assert result.returncode != 0, (
        f"raw spawn was allowed in copied checkout\n{result.output}"
    )
    assert "unmanaged process creation" in result.output, result.output
    assert "test_raw.py" in result.output, result.output


def test_given_symlinked_checkout_when_test_spawns_raw_then_enforced_and_production_spawn_allowed(
    tmp_path,
):
    """Running pytest through a symlinked checkout path keeps unresolved
    spellings in ``__file__`` and ``co_filename``; both package-frame transparency and
    test-root matching must still enforce test-path spawns while allowing production code.
    """
    real_wt = tmp_path / "real_wt"
    shutil.copytree(
        INSTALLED_PACKAGE,
        real_wt / "src" / "fleet_testkit",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (real_wt / "pytest.ini").write_text(
        "[pytest]\ntestpaths = tests\n", encoding="utf-8"
    )
    (real_wt / "tests").mkdir(parents=True)
    (real_wt / "prod_helper.py").write_text(PRODUCTION_MODULE, encoding="utf-8")
    (real_wt / "tests" / "test_raw.py").write_text(TEST_LINE_SPAWNS, encoding="utf-8")
    (real_wt / "tests" / "test_prod.py").write_text(
        TEST_THROUGH_PRODUCTION, encoding="utf-8"
    )
    link_wt = tmp_path / "link_wt"
    link_wt.symlink_to(real_wt)

    raw_runner = NestedRunner(
        tmp_path / "link-raw-state", root=link_wt, src_dir=link_wt / "src"
    )
    try:
        raw_result = raw_runner.run(
            "-o",
            "testkit_lint=off",
            "--testkit-spawn-policy=enforce",
            str(link_wt / "tests" / "test_raw.py"),
            env=_isolated_runner_env(raw_runner),
        )
    finally:
        raw_runner.cleanup()
    assert raw_result.returncode != 0, (
        f"raw spawn was allowed in symlinked checkout\n{raw_result.output}"
    )
    assert "unmanaged process creation" in raw_result.output, raw_result.output
    assert "test_raw.py" in raw_result.output, raw_result.output

    prod_runner = NestedRunner(
        tmp_path / "link-prod-state", root=link_wt, src_dir=link_wt / "src"
    )
    try:
        prod_result = prod_runner.run(
            "-o",
            "testkit_lint=off",
            "--testkit-spawn-policy=enforce",
            str(link_wt / "tests" / "test_prod.py"),
            env=_isolated_runner_env(prod_runner),
        )
    finally:
        prod_runner.cleanup()
    assert prod_result.returncode == 0, (
        f"production spawn was rejected in symlinked checkout\n{prod_result.output}"
    )
    assert "unmanaged process creation" not in prod_result.output, prod_result.output
