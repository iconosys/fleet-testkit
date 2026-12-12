"""The pytest adapter: leases, per-test attribution, fail-loud cleanup.

The plugin is not the lifetime mechanism and must never be presented as one. It
runs inside the process that may be ``SIGKILL``ed. What it provides is
attribution (which test owned which group), ordinary teardown, spawn policy, and
the loud failure — while the supervisor provides the safety that survives the
plugin's own death.

Ordering is fixed everywhere below: reap first, then fail. Failing before
cleanup leaves the machine contaminated; cleaning without failing turns a defect
into an invisible garbage collector.
"""

from __future__ import annotations

import os
import platform
from pathlib import Path

import pytest

from . import (
    client,
    incidents,
    ledger,
    policy,
    report_redaction,
    scratch,
    settings,
    supervisor,
    temproot,
    worktree_sweep,
)
from .client import ENV_RUN_ID, ENV_SOCKET

pytest_plugins = [
    "fleet_testkit.collection_lint",
    "fleet_testkit.checkouts",
    "fleet_testkit.fixtures",
]

#: The exit status of a run refused on an open incident from its own checkout.
#: Not pytest's 4: that is every usage error -- a bad flag, a supervisor that cannot start,
#: a cross-tree import -- so a gate reading 4 could not tell this refusal from those, nor
#: route it. pytest's own codes are 0-5; 6 is outside them and below the shell's 124+.
EXIT_OPEN_INCIDENT = 6


def pytest_addoption(parser):
    group = parser.getgroup("fleet-testkit")
    group.addoption(
        "--testkit-spawn-policy",
        action="store",
        default=None,
        choices=[policy.MODE_OFF, policy.MODE_WARN, policy.MODE_ENFORCE],
        help="Runtime policy for raw process creation from test paths.",
    )
    parser.addini(
        "testkit_spawn_policy",
        "Runtime policy for raw process creation from test paths: off, warn, enforce.",
        default=policy.MODE_WARN,
    )
    parser.addini(
        "testkit_test_roots",
        "Paths whose Python frames count as test-path code for the spawn policy. "
        "Defaults to the repo's testpaths.",
        type="pathlist",
        default=[],
    )
    parser.addini(
        "testkit_enabled",
        "Set false to run without the process guard. Recorded loudly, never silent.",
        type="bool",
        default=True,
    )


class GuardPlugin:
    def __init__(self, config):
        self.config = config
        self.is_worker = hasattr(config, "workerinput")
        self.worker_id = (
            os.environ.get("PYTEST_XDIST_WORKER") if self.is_worker else None
        )
        self.lease: client.LeaseClient | None = None
        self.run_id: str | None = None
        self.startup_error: str | None = None

    def start(self) -> None:
        if self.is_worker:
            sock = os.environ.get(ENV_SOCKET)
            self.run_id = os.environ.get(ENV_RUN_ID)
            if not sock:
                self.startup_error = (
                    "xdist worker started with no supervisor socket in its "
                    "environment. The controller must configure the guard before "
                    "workers are launched; running unguarded is not an option."
                )
                return
            self.lease = client.LeaseClient(
                sock, role="worker", worker_id=self.worker_id
            )
            # xdist's worker `pytest_sessionstart` reports
            # `platform.platform()`, which on Linux runs `uname -p` once per process
            # and caches it. Every frame under that call is library code down to
            # execnet's exec'd bootstrap, so the policy recorded it as an UNATTRIBUTED
            # raw spawn in every worker. Warm the cache here, inside the sanctioned
            # start-up, so the synchronous probe runs where it is exempt by definition.
            # Warm the call xdist makes, not one of its parts: on macOS it also runs
            # `file -b <interpreter>` through platform.architecture(), and only
            # platform.platform() caches the whole answer.
            platform.platform()
        else:
            self.run_id, sock_path = client.start_supervisor(
                **settings.for_config(self.config).supervisor_args()
            )
            # PUBLISHED FOR TWO CONSUMERS, AND THEY ARE NOT THE SAME CONSUMER.
            #
            #   * xdist workers, which execnet launches FROM this process after this
            #     point and which therefore inherit this variable directly;
            #   * managed children, which `spawn.popen` reaches by snapshotting
            #     `dict(os.environ)` of the REQUESTING process at call time. Until
            #     that snapshot existed there was none: the supervisor forked two statements
            #     ABOVE this line, so a managed child inherited an environment from
            #     before this publication and the variable never reached it. That is
            #     why the nested-run exemption could not fire for a managed child
            #     -- one publication, two consumers, only one of which
            #     could see it.
            #
            # And an inherited value EVIDENCES AN ENCLOSING RUN; it never confers
            # worker-hood. Worker role is `hasattr(config, "workerinput")` above,
            # which only execnet sets, so a nested NON-xdist pytest that inherits this
            # socket takes the `else:` branch it is standing in, starts its own
            # supervisor, and overwrites the value on the next line with its own. It
            # joins no lease. One carrier variable, two predicates; pinned by
            # tests/test_spawn_env_contract.py's nested-identity test so the two
            # cannot quietly be collapsed into one bit.
            os.environ[ENV_SOCKET] = str(sock_path)
            os.environ[ENV_RUN_ID] = self.run_id
            self.lease = client.LeaseClient(sock_path, role="run")
        client.set_current(self.lease)

    def teardown(self, item) -> None:
        """After user fixtures have finalized, nothing owned by this test may live."""
        if self.lease is None:
            return
        forced = self.lease.reap(nodeid=item.nodeid, reason="teardown")
        if not forced:
            return
        detail = "\n".join(
            f"  pgid={entry['pgid']} pid={entry['pid']} "
            f"signals={','.join(entry['signals']) or 'none'} "
            f"cmd_digest={entry['cmd_digest']}"
            for entry in forced
        )
        pytest.fail(
            f"{len(forced)} process group(s) owned by this test were still alive at "
            "teardown. They have been reaped, so the machine is safe, but the test "
            "violated its ownership contract:\n"
            f"{detail}\n"
            "End the payload before the test does — a fixture, a context manager, or "
            "an explicit reap(). An expected long-lived service is not an allowed leak.",
            pytrace=False,
        )

    def arm_worktree_sweep(self, config) -> dict | None:
        """Hand the supervisor this run's checkout, so it can sweep after this process dies.

        THIS process is the only one that can describe the sweep -- ``config.rootpath`` and
        the scratch roots are its knowledge, and the supervisor deliberately holds none of it
        -- and the SUPERVISOR is the only one that can perform it, because the failure being
        covered is this process being ``SIGKILL``ed. So the description is pushed at session
        start, while there is still a process able to push it.

        Never fatal to a run. A repo that ships no sweeper is not a fault, and an arming call
        that failed must not take down a suite that is otherwise fine.
        """
        if self.lease is None:
            return None
        configured = settings.for_config(config)
        spec = worktree_sweep.spec_for(
            Path(config.rootpath),
            scratch.scratch_roots(),
            configured.worktree_sweeper_argv,
            cwd=configured.root,
        )
        if spec is None:
            return None
        try:
            return self.lease.arm_worktree_sweep(spec)
        except Exception:  # noqa: BLE001 - hygiene arming must not turn a green run red
            return None

    def sweep(self) -> list[dict]:
        if self.lease is None:
            return []
        if supervisor.disabled(supervisor.DISABLE_SESSION_SWEEP):
            # Negative control only. The end-of-session sweeper is an
            # unconditional backstop in production; it has a switch so a control
            # can isolate the supervisor's own lease-EOF path from it.
            return []
        scope = {"worker_id": self.worker_id} if self.is_worker else {}
        return self.lease.reap(reason="session_sweep", **scope)

    def total_forced_reaps(self) -> list[dict]:
        """Every forced reap the supervisor performed this run, including ones it
        did on its own after a worker died with no teardown to run."""
        if self.lease is None:
            return []
        return self.lease.stats().get("forced_reaps", [])

    def stop(self) -> None:
        client.set_current(None)
        if self.lease is not None:
            self.lease.close(orderly=True)
            self.lease = None


_PLUGIN: GuardPlugin | None = None


def _default_test_roots(config) -> list[str]:
    configured = [str(path) for path in config.getini("testkit_test_roots")]
    if configured:
        return configured
    testpaths = [str(config.rootpath / path) for path in config.getini("testpaths")]
    if testpaths:
        return testpaths
    candidate = config.rootpath / "tests"
    return [str(candidate if candidate.is_dir() else config.rootpath)]


def pytest_configure(config):
    global _PLUGIN
    try:
        settings.for_config(config)
    except settings.SettingsError as exc:
        raise pytest.UsageError(f"fleet-testkit: {exc}") from exc
    if not config.getini("testkit_enabled"):
        _announce(
            config,
            "DISABLED by testkit_enabled=false. Test subprocesses are unowned in this run.",
        )
        return

    mode = config.getoption("--testkit-spawn-policy") or config.getini(
        "testkit_spawn_policy"
    )
    policy.POLICY.configure(mode, _default_test_roots(config))
    policy.install()

    # READ BEFORE `GuardPlugin.start()` CAN WRITE IT. `start()` publishes this same
    # variable into *this* process's `os.environ` so execnet-launched xdist workers
    # inherit it, and it runs earlier in this very function than the incident check
    # below -- so reading the variable at check time answers "did this run start a
    # supervisor", not "was this run launched inside another one". An earlier version took the
    # late reading and silently disabled the open-incident refusal for EVERY top-level
    # run; see `_check_open_incidents`.
    inherited_socket = bool(os.environ.get(ENV_SOCKET))

    # A --collect-only run imports modules and resolves fixtures signatures; it executes
    # no test body, so it starts no test subprocess and there is nothing for a supervisor
    # to own. Requiring one anyway turned a platform gap into an unpushable repository:
    # A push gate may gate every push on exactly `pytest --collect-only -q`, and on
    # Windows the supervisor cannot start at all (no AF_UNIX, no os.getuid, no pass_fds
    # support in Popen), so that gate aborted with a UsageError before collecting a single
    # test and no commit could be pushed from the host.
    #
    # This is deliberately NOT a containment escape hatch, and the difference matters:
    #   * the spawn policy above stays installed, so a process created during collection
    #     is still a violation and still fails the run;
    #   * the managed path still fails closed, because spawn.popen goes through
    #     client.require_current() and there is no lease for it to return;
    #   * open incidents from a previous run are still reported below, so a forced cleanup
    #     cannot go quiet just because this run happens to be collect-only;
    #   * it keys on pytest's own --collect-only, never on the platform or an env var, so
    #     no caller can use it to run test bodies unguarded.
    if config.getoption("collectonly", default=False):
        _announce(
            config,
            "collect-only run: no supervisor started, because no test body executes. "
            "The spawn policy is still installed, so collection-time spawns still fail.",
        )
        _check_open_incidents(
            nested=inherited_socket,
            origin=incidents.capture_origin(config.rootpath),
            announce=lambda message: _announce(config, message),
        )
        return

    plugin = GuardPlugin(config)
    # Starting the supervisor is itself a spawn; it is sanctioned by definition.
    try:
        with policy.sanctioned():
            plugin.start()
    except Exception as exc:
        # Fail closed, and fail readably. A guard that cannot start must stop the
        # run at startup, never downgrade it to an unguarded one — but an
        # INTERNALERROR traceback tells the reader nothing about what to do.
        raise pytest.UsageError(
            f"fleet-testkit could not start its supervisor, so this run "
            f"would have no process containment: {type(exc).__name__}: {exc}"
        ) from exc
    if plugin.startup_error:
        raise pytest.UsageError(f"fleet-testkit: {plugin.startup_error}")
    if plugin.lease.sock_path.is_dir():
        _announce(
            config,
            "Unix socket bind denied: using Linux FIFO leases with full external supervision.",
        )
    _PLUGIN = plugin
    config.pluginmanager.register(plugin, "fleet-testkit-runtime")

    # Spawn-policy violations are persisted into THIS run's ledger --
    # controller and workers alike share the run id -- so a raw spawn that outlives the
    # run can still be joined to the test that made it by the next run's sweep.
    if plugin.run_id:
        policy.POLICY.ledger = ledger.Ledger(plugin.run_id)

    if not plugin.is_worker:
        # Who this run is, written into the supervisor's own ledger so an
        # incident that process writes later -- after this one may be dead -- can be
        # joined to the checkout, branch and session that produced it.
        origin = incidents.capture_origin(config.rootpath)
        if plugin.run_id:
            try:
                ledger.Ledger(plugin.run_id).append("run_origin", origin=origin)
            except ledger.LedgerUnwritable:
                pass
        _check_open_incidents(
            nested=inherited_socket,
            origin=origin,
            announce=lambda message: _announce(config, message),
        )


def _check_open_incidents(
    *,
    nested: bool,
    origin: dict | None = None,
    announce=None,
) -> None:
    """Report a previous run's forced cleanup, and refuse ONLY the run that can act on it.

    This is the only mechanism covering a run whose reporting process was itself
    killed. Without it the supervisor's cleanup would be a silent green and the
    defect that caused it would disappear.

    WHO IS REFUSED (honouring the design's banner-not-failure decision and its AC
    "shall not fail the current run"). Until 2026-10-08 every open incident on the
    host refused every pytest run in every checkout, which is the option the design rejected,
    and under machine contention one killed run became a standing outage for ten
    sessions. Now: an incident whose ``origin`` matches THIS run (same worktree, else
    same repository and real branch) and whose ``cause`` is a leak -- or unreadable --
    refuses this run until acknowledged, because this checkout is the one with a test
    to fix. The refusal exits :data:`EXIT_OPEN_INCIDENT`, never pytest's shared usage
    code 4, so a gate can tell it from a red run and from every other usage error by
    status alone. Every other open incident is one banner line, through ``announce``. A record
    with no origin refuses nobody: it cannot name who could act. A ``killed`` record
    refuses nobody: the run died from outside and there is nothing to fix. Before any of
    that, incidents whose origin can no longer act (worktree gone, branch absent or
    merged) are acknowledged by the system with the proof in the ack.

    NOT in a NESTED pytest, though. Two shapes reach here that way: an xdist worker,
    and a pytest that a test spawned as an *instrument* rather than as a run whose
    health is being judged. Neither can be the reporter -- the enclosing run already
    is, and it is the one whose exit code a human reads -- and neither can act on the
    remedy, since acknowledging would discard an incident the parent still has to
    report. Refusing there attributes a sibling event to whatever test did the
    spawning: measured 2026-10-02, a mid-run `scratch_residue_sweep` incident turned
    the POSITIVE control of tests/test_cross_tree_import_guard.py red with exit 4,
    which reads as the cross-tree guard refusing an in-tree resolution it should allow.

    AN INHERITED SOCKET IS EVIDENCE OF AN ENCLOSING RUN, NEVER A LEASE. That is the
    whole of what `nested` asserts. A non-xdist child that inherits it is exempt here
    and then starts its own supervisor and overwrites it (`GuardPlugin.start()`), so a
    stale or forged value cannot weaken containment -- it can only skip a report the
    enclosing run still makes. Worker-hood is a different predicate on a different
    carrier (`config.workerinput`, which only execnet sets) and the two must not be
    merged. Until spawns carried their requester's environment this exemption was unreachable for a managed child at all,
    because the variable never arrived: see the publish site in `start()`.

    ``nested`` IS A PARAMETER AND MUST NOT BE RE-DERIVED HERE. An earlier version read
    ``os.environ[ENV_SOCKET]`` at this point, on the stated premise that the top-level
    run sets it "after this module is configured". It does not: `GuardPlugin.start()`
    publishes it into this same process's environment from `pytest_configure`, earlier
    in that function than this call -- so by the time this ran, EVERY top-level run
    looked nested and the refusal was inert. Measured on macOS: with one open
    incident planted, a top-level run exits 4 and names it before the regression,
    and exits 0 with the test passing after it. `pytest_configure` therefore samples the
    inherited value before anything can write it, and passes it in.

    The unit tests of this function could not see that: they set or delete the
    variable themselves and assert on the branch taken, which is a statement about the
    function and not about its caller. The end-to-end oracles are
    test_scratch_residue.py's abrupt-death test and
    test_supervisor_fault_injection.py's refuses-to-green test, which drive a real
    child pytest and were both red.
    """
    if nested:
        return
    try:
        open_set = ledger.open_incidents()
    except ledger.LedgerDirectoryMissing:
        # No run has ever written a ledger under this state dir -- the first pytest on a
        # machine, or a fresh sandboxed XDG_STATE_HOME. That is a different fact from
        # "the ledger was read and holds no open incident", and it is benign HERE
        # because nothing can have been killed before anything was recorded. The
        # distinction is the API's to make, and this is the one caller that
        # may collapse it.
        return
    if not open_set:
        return
    say = announce if announce is not None else _say_stderr
    live = incidents.expire_moot(open_set)
    refusing = [
        incident
        for incident in live
        if isinstance(origin, dict) and incidents.refuses(incident, origin)
    ]
    for incident in live:
        if incident not in refusing:
            say(incidents.banner(incident))
    if not refusing:
        return
    lines = []
    for incident in refusing:
        # READ DEFENSIVELY, AND STILL REFUSE. These records are written by a process
        # that may have been SIGKILLed mid-append, so a truncated or wrong-shaped one
        # is precisely the case this check exists to cover -- and the shape it reports
        # is the one thing it must not depend on. `groups` as the integer 1 raised
        # `TypeError: 'int' object is not iterable` out of `pytest_configure`, which
        # surfaces as an INTERNALERROR naming neither the incident nor the remedy: a
        # crash in the guard where the reader was owed the guard's report. An owner
        # that cannot be resolved is `unknown`; the well-formed owners beside it are
        # still listed, because partial attribution beats none. The refusal text for
        # WELL-FORMED records is unchanged by this, byte for byte -- measured
        # 2026-10-04, sha256 ecff56e0444a107f90f892ed41fc76a5204744faea34d1561ef23d022efbd982
        # (459 bytes) on both arms for the same two records.
        groups = incident.get("groups")
        if not isinstance(groups, list):
            groups = []
        # Shared with the acknowledge CLI: a nodeid-less residue group renders `unknown`,
        # never the literal `None` the inline `str(group.get("nodeid"))` produced.
        owners = ledger.incident_owners(incident)
        lines.append(
            f"  run_id={incident.get('run_id')} "
            f"detected_by={incident.get('detected_by')} "
            f"cause={incident.get('cause') or incidents.UNKNOWN} "
            f"groups={len(groups)} owners={', '.join(owners) or 'unknown'}"
        )
    # THE REMEDY CARRIES THE STATE DIR AND `--yes`, because without both it names a
    # command that CANNOT clear this incident (found while blocked by it).
    # `conftest.py` pins `XDG_STATE_HOME` to a sandbox for every pytest process, so the
    # ledger this gate just read is NOT the one a bare `python -m
    # fleet_testkit.acknowledge` reads -- that one resolves `$HOME/.local/state` and
    # prints "fleet-testkit: no open incidents." while this refusal keeps firing, which
    # reads as the gate being broken rather than as the remedy being aimed elsewhere.
    # Measured 2026-10-04: incident in a per-user XDG state sandbox, bare acknowledge
    # exit 0 "no open incidents", gate still refusing. `--yes` was the second half: the
    # CLI exits 1 and re-prints without it, so even the right ledger needed another lap.
    #
    # This is the module's own "a precondition satisfiable in principle but unreachable
    # in practice" class, applied to its own instructions: the refusal was correct, the
    # machine was safe, and the one action it named did nothing.
    pytest.exit(
        "fleet-testkit: a previous run IN THIS CHECKOUT died and left processes the "
        "supervisor had to reap. That run could not report its own failure, so it is "
        "reported here, to the one checkout that can act on it:\n"
        + "\n".join(lines)
        + "\n"
        "The machine is already safe. Once the owning test is fixed, acknowledge with:\n"
        f"  FLEET_TESTKIT_STATE_DIR={ledger.state_dir()} python -m "
        "fleet_testkit.acknowledge --yes\n"
        f"(this run's incident ledger is {ledger.ledger_dir()}; pytest pins "
        "XDG_STATE_HOME, so a bare acknowledge reads a different one and reports no "
        "open incidents. FLEET_TESTKIT_STATE_DIR is named rather than XDG_STATE_HOME "
        "because it is the direct override and is correct however this dir resolved.)",
        returncode=EXIT_OPEN_INCIDENT,
    )


def _say_stderr(message: str) -> None:
    import sys

    print(message, file=sys.__stderr__, flush=True)


def _announce(config, message: str) -> None:
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(f"FLEET-TESTKIT: {message}", yellow=True)
    else:
        print(f"FLEET-TESTKIT: {message}")


def pytest_sessionstart(session):
    """Join this run's scratch root to its supervisor ledger.

    Session start, not configure: temproot publishes the root in ITS configure and this
    module starts the supervisor in its own, and pytest fixes no order between the two
    plugins' configure hooks. Every configure has run by the time this fires.
    """
    if _PLUGIN is None or _PLUGIN.is_worker or not _PLUGIN.run_id:
        return
    owner = temproot._owner_record(session.config.rootpath.name)
    temproot.record_ledger_run(session.config, _PLUGIN.run_id, owner)
    wrapper = getattr(session.config, temproot._WRAPPER_ATTR, None)
    ledger.Ledger(_PLUGIN.run_id).append(
        "run_root",
        path=str(wrapper.absolute()) if isinstance(wrapper, Path) else None,
        owner={
            key: owner[key] for key in ("pid", "start_token", "boot_token", "pid_ns")
        },
    )
    _PLUGIN.arm_worktree_sweep(session.config)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    """Scrub secret values before any reporter, junit or xdist reads it."""
    report = yield
    if report.longrepr is not None:
        error = call.excinfo.value if call.excinfo is not None else None
        report_redaction.redact_report(report, error)
    return report


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item):
    if _PLUGIN is not None:
        _PLUGIN.teardown(item)


def pytest_sessionfinish(session, exitstatus):
    if _PLUGIN is None:
        return
    # Safety action first, unconditionally.
    _PLUGIN.sweep()
    if _PLUGIN.is_worker:
        # A worker cannot decide the run's result; the controller reads the
        # supervisor's cumulative tally, which includes reaps done for workers
        # that died with no teardown to run.
        return
    # Only reaps the guard had to perform count. A test that cleaned up through
    # the managed API did nothing wrong, and marking that red would train people
    # to stop using the API.
    forced = [
        entry
        for entry in _PLUGIN.total_forced_reaps()
        if supervisor.is_violation(entry.get("reason"))
    ]
    if not forced:
        return
    session.exitstatus = 1
    details = []
    for entry in forced:
        # Ownership was captured at spawn time and retained in the supervisor's
        # tally, even if the worker died before it could run teardown.
        owner = f"owner={entry['nodeid']}" if entry.get("nodeid") else "owner unknown"
        if entry.get("worker_id"):
            owner += f" ({entry['worker_id']})"
        details.append(f"pgid={entry.get('pgid')} reason={entry.get('reason')} {owner}")
    detail = ", ".join(details)
    _announce_red(
        session.config,
        f"reaped {len(forced)} leaked process group(s) this run: {detail}. "
        "The run is marked failed.",
    )


def _announce_red(config, message: str) -> None:
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(f"FLEET-TESTKIT: {message}", red=True)
    else:
        print(f"FLEET-TESTKIT: {message}")


def pytest_terminal_summary(terminalreporter):
    """Report spawn-policy violations where they can actually be seen.

    In WARN mode the hook's stderr write happens inside a captured test, so it
    is invisible unless that test fails — which is exactly the run where nobody
    needs telling. The summary section is outside capture, so a migrating repo
    sees its remaining raw-spawn call sites on every run.
    """
    violations = policy.POLICY.violations
    if not violations:
        return
    terminalreporter.section("fleet-testkit: unmanaged process creation", red=True)
    seen = set()
    unattributed = 0
    for record in violations:
        key = (record["file"], record["line"], record["event"])
        if key in seen:
            continue
        seen.add(key)
        line = f"  {record['file']}:{record['line']} raised {record['event']}"
        if record.get("attribution") == policy.UNATTRIBUTED:
            # a spawn whose innermost non-library frame has no source
            # path is reported, not dropped -- nobody can own it, so nobody can clear it.
            unattributed += 1
            line += " UNATTRIBUTED (no resolvable source path for the innermost frame)"
        terminalreporter.write_line(line)
    terminalreporter.write_line(
        f"  {len(seen)} call site(s). Each creates a process the supervisor does "
        "not own, so nothing reaps it when the worker or the run is killed. "
        "Use fleet_testkit.spawn."
        + (f" {unattributed} of them could not be attributed." if unattributed else "")
    )


def pytest_unconfigure(config):
    global _PLUGIN
    if _PLUGIN is not None:
        _PLUGIN.stop()
        config.pluginmanager.unregister(name="fleet-testkit-runtime")
        _PLUGIN = None


# ---------------------------------------------------------------------- fixtures


@pytest.fixture
def managed_spawn():
    """Spawn payloads the supervisor owns for the duration of this test.

    Anything still alive at teardown is reaped and the test fails. Ownership is
    not something a test can forget — only something it can violate loudly.
    """
    from . import spawn as spawn_module

    handles = []

    def _spawn(argv, **kwargs):
        handle = spawn_module.popen(argv, **kwargs)
        handles.append(handle)
        return handle

    try:
        yield _spawn
    finally:
        for handle in handles:
            handle.reap(reason="fixture_teardown")
            handle.close()


@pytest.fixture
def managed_run():
    """A ``subprocess.run``-shaped call whose timeout reaps the whole group."""
    from . import spawn as spawn_module

    return spawn_module.run


@pytest.fixture
def detached_payload(tmp_path):
    """Start a payload that detaches from every owner, bounded by its own deadline.

    For the shape ``managed_spawn`` cannot cover: a tmux server, a daemonising launcher,
    anything that is PPID 1 with its own process group before the command that created it
    returns. See :mod:`fleet_testkit.detached` for the measurement.

    ``scratch_root`` defaults to this test's ``tmp_path``, which is inside the run's
    scanned scratch tree -- that is what makes the payload visible to the path-keyed
    residue guard instead of invisible in whatever directory the test happened to run in.

    Teardown closes every payload and FAILS the test if any of them needed forcing, had a
    failing teardown command, or left its deadline armed. A payload the deadline had to
    kill is a leak that merely expired on time.
    """
    from . import detached as detached_module

    payloads = []

    def _start(launch_argv, **kwargs):
        kwargs.setdefault("scratch_root", tmp_path)
        payload = detached_module.start(launch_argv, **kwargs)
        payloads.append(payload)
        return payload

    yield _start

    unclean = []
    for payload in payloads:
        record = payload.close()
        if not record.clean:
            unclean.append(f"  cwd={payload.cwd} {record.describe()}")
    if unclean:
        pytest.fail(
            f"{len(unclean)} detached payload(s) did not end cleanly:\n"
            + "\n".join(unclean)
            + "\nThe teardown command must end the payload, and must be idempotent. "
            "A payload left for its deadline to kill is still a leak.",
            pytrace=False,
        )
