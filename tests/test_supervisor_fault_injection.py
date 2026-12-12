"""Fault injection: prove each containment guarantee, and prove it can fail.

Every protected assertion below is paired with a negative control that disables
exactly one component and demonstrates the sentinel surviving or the run wrongly
greening. A guard that has never been observed failing is not trusted here — the
fleet deleted five such gates on 2026-07-26, and a sixth was rejected for
detecting its own `ps` probe as a leak.

The disable switches are refused unless FLEET_TESTKIT_NEGATIVE_CONTROL=1
is also set, so the escape hatch cannot be reached by accident or quietly.
"""

from __future__ import annotations

import sys

import pytest

from fleet_testkit_nested_helpers import (
    SENTINEL,
    group_alive,
    wait_for_incident,
    wait_for_reap,
    wait_gone,
)

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX process groups only"
)

NEGATIVE_CONTROL = {"FLEET_TESTKIT_NEGATIVE_CONTROL": "1"}


# --------------------------------------------------------------------------- 1
# A test spawns a Bash loop with `sleep` grandchildren and returns without
# cleanup: the group is reaped and the owning test fails.


ABANDON = f"""
def test_abandons_a_sentinel(managed_spawn):
    handle = managed_spawn(["bash", "-c", {SENTINEL!r}])
    record(handle.pgid)
    time.sleep(0.4)
"""

ABANDON_NO_FIXTURE = f"""
def test_abandons_a_sentinel():
    handle = spawn.popen(["bash", "-c", {SENTINEL!r}])
    record(handle.pgid)
    time.sleep(0.4)
"""


def test_given_abandoned_group_when_test_ends_then_reaped_and_owning_test_fails(
    nested, sentinel_source
):
    nested.write("test_sample.py", sentinel_source(ABANDON_NO_FIXTURE))
    result = nested.run()

    assert result.pgids, "sample never spawned a sentinel"
    pgid = result.pgids[0]
    # Reap first: the machine is safe regardless of the result.
    assert wait_gone(pgid), f"group {pgid} survived teardown\n{result.output}"
    # Then fail loudly: silent reaping is the invisible-garbage-collector failure.
    assert result.returncode != 0, f"leak did not fail the run\n{result.output}"
    assert "ownership contract" in result.output


def test_negative_control_given_guard_disabled_then_sentinel_survives_and_run_greens(
    nested, sentinel_source
):
    # NEGATIVE CONTROL for the whole guard. With testkit_enabled=false the plugin
    # takes no ownership at all, so the identical sample must leak AND pass.
    nested.ini(testkit_enabled="false")
    nested.write(
        "test_sample.py",
        sentinel_source(
            f"""
def test_abandons_a_sentinel():
    proc = subprocess.Popen(["bash", "-c", {SENTINEL!r}], start_new_session=True)
    record(proc.pid)
    time.sleep(0.4)
"""
        ),
    )
    result = nested.run()

    pgid = result.pgids[0]
    assert group_alive(pgid), (
        "negative control did not leak — the protected test above proves nothing"
    )
    assert result.returncode == 0, (
        "negative control did not green — it must show the leak going unreported"
    )


# --------------------------------------------------------------------------- 2
# Grandchildren: nothing live and nothing zombie attributable to the group.


def test_given_bash_with_sleep_grandchildren_when_reaped_then_group_is_empty(
    nested, sentinel_source
):
    nested.write("test_sample.py", sentinel_source(ABANDON_NO_FIXTURE))
    result = nested.run()
    pgid = result.pgids[0]
    assert wait_gone(pgid), (
        f"group {pgid} still has a live member — a `sleep` grandchild outlived the "
        f"bash leader, which a bare-pid kill is exactly what produces\n{result.output}"
    )


# --------------------------------------------------------------------------- 2b
# A managed timeout must reap the whole group before it returns control to the
# test; a direct-child-only timeout would leave the Bash descendant alive.


TIMED_OUT = f"""
def test_times_out_a_sentinel():
    handle = spawn.popen(["bash", "-c", {SENTINEL!r}])
    record(handle.pgid)
    try:
        handle.communicate(timeout=0.2)
    except spawn.ManagedTimeout:
        pass
    else:
        raise AssertionError("sentinel unexpectedly completed")
"""


def test_given_managed_timeout_when_enabled_then_no_process_group_survives(
    nested, sentinel_source
):
    nested.ini(testkit_enabled="true")
    nested.write("test_sample.py", sentinel_source(TIMED_OUT))
    result = nested.run()

    assert result.pgids, f"sample never spawned a sentinel\n{result.output}"
    assert wait_gone(result.pgids[0]), (
        f"group {result.pgids[0]} survived its managed timeout\n{result.output}"
    )
    # Stale-orphan reconciliation chose reap + loud banner +
    # durable incident, never a silent reap. A managed timeout that needed the
    # supervisor to reap a leaked group must therefore fail the run, not pass it.
    assert result.returncode != 0, (
        f"a reaped leak must fail the run per the loud-reap rule, not pass silently\n{result.output}"
    )
    assert "reaped 1 leaked process group" in result.output, (
        f"expected the loud reap banner in output\n{result.output}"
    )


# --------------------------------------------------------------------------- 3
# An xdist worker is SIGKILLed with a managed child and grandchild live.


WORKER_SUICIDE = f"""
def test_kills_its_own_worker(managed_spawn):
    handle = managed_spawn(["bash", "-c", {SENTINEL!r}])
    record(handle.pgid)
    time.sleep(0.4)
    # No teardown can run after this line. Not a fixture, not a finally, not an
    # atexit hook. This is the failure mode the supervisor exists for.
    os.kill(os.getpid(), signal.SIGKILL)
"""


def test_given_worker_sigkilled_when_supervisor_notices_lease_eof_then_group_reaped(
    nested, sentinel_source
):
    nested.ini(testkit_enabled="true")
    nested.write("test_sample.py", sentinel_source(WORKER_SUICIDE))
    result = nested.run("-n", "2", "--max-worker-restart", "4")

    assert result.pgids, f"sample never spawned a sentinel\n{result.output}"
    pgid = result.pgids[0]
    assert wait_gone(pgid), (
        f"group {pgid} survived its worker's SIGKILL — the supervisor did not act "
        f"on lease EOF\n{result.output}"
    )
    # The claim is specifically that the *supervisor* cleaned up on lease EOF,
    # without any worker teardown. "The group is gone" alone does not establish
    # that — the controller's end-of-run sweeper would also have got there. The
    # ledger records which layer acted, so assert on that.
    worker_lost = [
        r
        for r in nested.ledger_records("reaped")
        if r.get("pgid") == pgid and r.get("reason") == "worker_lost"
    ]
    assert worker_lost, (
        "the group was cleaned, but not by lease-EOF detection — no reaped record "
        f"with reason=worker_lost. Records: {nested.ledger_records('reaped')}"
    )
    assert result.returncode != 0, (
        f"a dead worker's leak greened the run\n{result.output}"
    )


def test_negative_control_given_lease_reap_disabled_then_worker_leak_survives(
    nested, sentinel_source
):
    # NEGATIVE CONTROL. Every reaping layer is switched off, so the SIGKILLed
    # worker's payload must be observed surviving the entire run — the exact
    # pre-fix world that put 80 ppid=1 orphans on this machine.
    #
    # Disabling all four layers rather than only lease-EOF reaping is deliberate.
    # Two earlier versions of this control passed for the wrong reason: first the
    # supervisor's shutdown sweep cleaned up anyway, then the controller's
    # end-of-session sweeper did. A control that a backstop can satisfy is not a
    # control. The narrower claim — that lease-EOF is the layer that acts — is
    # asserted in the protected test above by reason=worker_lost in the ledger.
    nested.write("test_sample.py", sentinel_source(WORKER_SUICIDE))
    env = nested.env(
        **NEGATIVE_CONTROL,
        FLEET_TESTKIT_DISABLE="lease_reap,run_reap,shutdown_reap,session_sweep",
    )
    result = nested.run("-n", "2", "--max-worker-restart", "4", env=env)

    assert result.pgids, f"sample never spawned a sentinel\n{result.output}"
    pgid = result.pgids[0]
    assert group_alive(pgid), (
        "negative control did not leak — with every reaping layer disabled the "
        "sentinel should have survived, so the protected test proves nothing"
    )
    assert not [
        r for r in nested.ledger_records("reaped") if r.get("reason") == "worker_lost"
    ], "lease-EOF reaping ran despite being disabled — the switch does not work"


# --------------------------------------------------------------------------- 4
# The pytest controller is SIGKILLed. Nothing in-process runs at all.


CONTROLLER_VICTIM = f"""
def test_holds_a_sentinel_until_killed(managed_spawn):
    handle = managed_spawn(["bash", "-c", {SENTINEL!r}])
    record(handle.pgid)
    time.sleep(60)
"""


def test_given_controller_sigkilled_when_run_lease_closes_then_whole_run_reaped(
    nested, sentinel_source
):
    nested.ini(testkit_enabled="true")
    nested.write("test_sample.py", sentinel_source(CONTROLLER_VICTIM))
    result = nested.run(kill_after=60, timeout=90)

    pgid = result.pgids[0]
    assert wait_gone(pgid), (
        f"group {pgid} survived a SIGKILLed controller — the supervisor is inside "
        "the failure domain it is supposed to be outside of"
    )
    # Which LAYER cleaned it, not merely that it is gone. The shutdown sweep and the
    # session sweeper would both satisfy wait_gone, and this test's subject is run-lease
    # closure specifically. Its control below now disables every layer, so this is the
    # only place that narrow claim is made — the same division as the worker-death pair.
    assert wait_for_reap(nested, pgid, "run_lost"), (
        "the group was cleaned, but not by run-lease closure — no reaped record with "
        f"reason=run_lost. Records: {nested.ledger_records('reaped')}"
    )


def test_negative_control_given_run_reap_disabled_then_killed_run_leaks(
    nested, sentinel_source
):
    # NEGATIVE CONTROL for run-lease reaping.
    #
    # All four layers off, not just the two this control names in its title. With only
    # `lease_reap,run_reap` disabled the supervisor's shutdown sweep stayed live as a
    # backstop, so the leak this control must OBSERVE was racing a cleanup that would
    # remove it: it passed run alone (1 passed, 12 deselected) and in its own file
    # (13 passed), and FAILED under the full 82-test suite on `group_alive(...) is
    # False`. Reproduced before it, so the race predates the spawn-drain fix. A
    # control whose verdict depends on load is not a control — and this is the same
    # defect the worker-death control above already records fixing twice.
    #
    # The narrow claim this gives up — that run-lease closure is the layer that acts —
    # is asserted by reason=run_lost in the protected test above.
    nested.write("test_sample.py", sentinel_source(CONTROLLER_VICTIM))
    env = nested.env(
        **NEGATIVE_CONTROL,
        FLEET_TESTKIT_DISABLE="lease_reap,run_reap,shutdown_reap,session_sweep",
    )
    result = nested.run(kill_after=60, timeout=90, env=env)

    pgid = result.pgids[0]
    assert group_alive(pgid), (
        "negative control did not leak — with every reaping layer disabled the "
        "sentinel should have survived a SIGKILLed controller, so the protected "
        "test proves nothing"
    )
    assert not [
        r for r in nested.ledger_records("reaped") if r.get("reason") == "run_lost"
    ], "run-lease reaping ran despite being disabled — the switch does not work"


# --------------------------------------------------------------------------- 4b
# An UNMANAGED grandchild outlives its parent: the subreaper arm.
#
# bash is managed; the `setsid sleep` it starts is not -- its own session, its own
# group, and bash exits at once, so the sleep is orphaned. On a kernel with
# PR_SET_CHILD_SUBREAPER it reparents onto the supervisor rather than init, which is the
# only reason anything can still find it when the controller is SIGKILLed. Nothing
# path-keyed would: its cwd is the test root, not the scratch tree.

ORPHAN_VICTIM = """
def test_orphans_a_grandchild_then_hangs(managed_spawn, tmp_path):
    marker = tmp_path / "grandchild.pid"
    handle = managed_spawn(["bash", "-c", "setsid sleep 600 & echo $! > '" + str(marker) + "'"])
    handle.wait(timeout=10)
    for _ in range(200):
        if marker.exists() and marker.read_text().strip():
            break
        time.sleep(0.05)
    record(int(marker.read_text().strip()))
    time.sleep(60)
"""


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="subreaper is Linux only"
)
def test_given_controller_sigkilled_when_an_unmanaged_grandchild_was_orphaned_then_the_subreaper_arm_reaps_it(
    nested, sentinel_source
):
    nested.write("test_sample.py", sentinel_source(ORPHAN_VICTIM))
    result = nested.run(kill_after=60, timeout=90)

    pgid = result.pgids[0]
    armed = nested.ledger_records("subreaper")
    assert armed and armed[0]["state"] == "armed", armed
    assert wait_gone(pgid), (
        f"the orphaned unmanaged grandchild (pgid={pgid}) survived a SIGKILLed "
        "controller -- the subreaper arm did not reap what reparented onto it"
    )
    # POLLED, not read once (see wait_for_reap): the supervisor writes this record on
    # its own timeline after the controller is already dead, and wait_gone proves only
    # that the group is gone. The first cut of this test read once and saw [] while the
    # record landed a moment later.
    adopted = [r for r in wait_for_reap(nested, pgid, "run_lost") if r.get("adopted")]
    assert adopted and any(pgid in r.get("pids", []) for r in adopted), (
        f"no adopted reap record names pgid {pgid}: {nested.ledger_records('reaped')}"
    )
    # Reaped BEFORE the incident was written: the run_lost incident lists it, and as a
    # killed-class incident it is system-acknowledged, so it refuses nobody. The
    # incident follows the reap record by one append, so it is polled the same way.
    incidents = wait_for_incident(nested, "run_lost")
    assert incidents and all(r.get("cause") == "killed" for r in incidents), incidents
    assert any(
        group.get("adopted") and pgid in group.get("pids", [])
        for record in incidents
        for group in record["groups"]
    ), incidents


# --------------------------------------------------------------------------- 5
# A killed run cannot report its own failure, so the NEXT run reports it.


CLEAN = """
def test_trivially_clean():
    assert True
"""


def test_given_killed_run_left_an_incident_then_it_is_recorded_as_killed_and_the_next_invocation_runs(
    nested, sentinel_source
):
    """A run SIGKILLed from outside leaves
    residue that is reaped and recorded -- by the supervisor's run-lease arm or by the
    next run's configure-time sweep, whichever sees it -- with cause `killed`, acknowledged
    by the system in the same append sequence with the reason. So the next run, even in the
    same checkout, starts. Until 2026-10-08 it exited 4 and told the reader to fix a test
    that had not leaked. The incident is asserted AFTER the following run, because the
    sweep arm writes it at that run's configure, which is also when the old gate refused."""
    nested.write("test_sample.py", sentinel_source(CONTROLLER_VICTIM))
    killed = nested.run(kill_after=60, timeout=90)
    assert killed.pgids

    # A fresh, entirely clean suite in the same state dir AND the same checkout starts.
    nested.write("test_sample.py", CLEAN)
    following = nested.run()
    assert following.returncode == 0, (
        "the next run was refused on a killed run's residue -- the host-wide latch the origin-only refusal "
        f"removes\n{following.output}"
    )

    incidents = nested.ledger_records("incident")
    assert incidents, (
        f"a killed run's residue was reaped silently: no incident at all\n{killed.output}"
    )
    assert all(r.get("cause") == "killed" for r in incidents), incidents
    acks = {r.get("incident_id") for r in nested.ledger_records("incident_ack")}
    assert {r["incident_id"] for r in incidents} <= acks, (
        "a killed-class incident was left open; the system must acknowledge it as it writes it"
    )
    system_acks = [
        r
        for r in nested.ledger_records("incident_ack")
        if isinstance(r.get("actor"), dict)
        and r["actor"].get("system") == "fleet-testkit"
    ]
    assert system_acks and all("reason" in r["actor"] for r in system_acks), system_acks


def test_given_a_leak_incident_from_this_checkout_then_next_invocation_refuses_to_green(
    nested,
):
    """DISCRIMINATING ARM for the test above: the gate still has teeth where the origin-only refusal keeps
    them. A `leak`-class incident whose origin is THIS checkout refuses the next run here
    until acknowledged. Planted rather than produced, because producing one needs a test
    that finishes AND leaks past its own residue scan."""
    from fleet_testkit import ledger

    ledger.Ledger("residue-leak-here", nested.state_dir / "ledger").append(
        "incident",
        incident_id="leak-1",
        detected_by="scratch_residue_sweep",
        groups=[{"pgid": 4242, "cmd_digest": "deadbeef00000000"}],
        acknowledged=False,
        cause="leak",
        origin={
            "schema": 2,
            "worktree": str(nested.root),
            "repo": nested.root.name,
            "branch": None,
            "git_common_dir": None,
            "session": None,
        },
    )
    nested.write("test_sample.py", CLEAN)
    following = nested.run()
    assert following.returncode != 0, (
        "a leak in this very checkout did not refuse its next run -- the signal rotted\n"
        f"{following.output}"
    )
    # the refusal is told apart from a red run (1) and from every other usage
    # error (4) by its exit status alone, so a gate can route it without reading text.
    assert following.returncode == 6, following.output
    assert "previous run IN THIS CHECKOUT died" in following.output
    assert "cause=leak" in following.output


# --------------------------------------------------------------------------- 6
# A child that ignores SIGTERM is escalated to SIGKILL.


TERM_IGNORING = """
def test_spawns_a_term_ignoring_child(managed_spawn):
    handle = managed_spawn(
        ["bash", "-c", "trap '' TERM; while true; do sleep 1; done"]
    )
    record(handle.pgid)
    time.sleep(0.5)
"""


def test_given_child_ignores_sigterm_when_reaped_then_escalates_to_sigkill(
    nested, sentinel_source
):
    nested.write("test_sample.py", sentinel_source(TERM_IGNORING))
    result = nested.run()
    pgid = result.pgids[0]
    assert wait_gone(pgid), (
        f"group {pgid} ignored SIGTERM and was never escalated to SIGKILL"
    )
    # Assert against the ledger, not the terminal: the durable record is what the
    # design relies on, and which layer printed what depends on whether the
    # fixture or the teardown hook got there first.
    reaped = [r for r in nested.ledger_records("reaped") if r.get("pgid") == pgid]
    assert reaped, f"no `reaped` record was written for pgid {pgid}"
    signals = reaped[0].get("signals", [])
    # The count stays an EXACT equality; what varies is which branch the reaper took,
    # and the reaper records that rather than leaving the test to guess.
    #
    # `trap '' TERM; while true; do sleep 1; done` forks a fresh `sleep` every second.
    # `killpg` reaches the members the group had when it was called, so a `sleep`
    # forked concurrently with the escalation is linked into the group afterwards and
    # never receives that SIGKILL, while its parent bash does. The reaper's
    # grandchild sweep then has a live survivor to kill and emits a third signal.
    # Measured: instrumenting the sweep showed the survivor as `ppid=1 stat=S sleep 1`
    # -- running and already reparented to init, not a zombie pending reap. So the
    # third signal is correct behaviour, and the old `== ["SIGTERM", "SIGKILL"]`
    # asserted a property the production reaper does not have: 1 fail / 10 isolated
    # runs on macOS.
    #
    # Widening to "two kills or three" was rejected. Measured against an injected
    # spurious extra kill, that allowlist stayed GREEN -- it cannot tell a third
    # signal the sweep justified from one nothing justified, which is precisely the
    # unbounded-kill-loop regression this negative-control suite exists to catch.
    expected = ["SIGTERM", "SIGKILL"]
    if reaped[0].get("group_swept"):
        expected.append("SIGKILL")
    assert signals == expected, (
        f"expected TERM then escalation to KILL "
        f"(group_swept={reaped[0].get('group_swept')!r} -> {expected}), "
        f"recorded {signals}"
    )


# --------------------------------------------------------------------------- 7
# A clean run must be left completely alone.


def test_given_no_survivors_when_session_ends_then_result_unchanged_and_zero_reaps(
    nested, sentinel_source
):
    nested.write(
        "test_sample.py",
        sentinel_source(
            """
def test_spawns_and_finishes(managed_spawn):
    result = spawn.run(["bash", "-c", "echo done"])
    assert result.returncode == 0
    assert "done" in result.stdout
"""
        ),
    )
    result = nested.run()
    assert result.returncode == 0, (
        f"a clean run was failed by the guard\n{result.output}"
    )
    assert "reaped" not in result.output.lower(), (
        f"a clean run reported forced reaps\n{result.output}"
    )


# --------------------------------------------------------------------------- 8
# Collateral safety: an unregistered look-alike is never touched.


def test_given_lookalike_process_not_in_registry_when_run_ends_then_left_alive(
    nested, sentinel_source
):
    """A developer's own process sharing the payload's command line survives.

    The sample plants an unmanaged look-alike with the *identical* argv to the
    managed sentinel. Cleanup keyed on a command line would kill both; cleanup
    keyed on a registered group id kills only the one it created.
    """
    nested.write(
        "test_sample.py",
        sentinel_source(
            f"""
def test_managed_and_lookalike(managed_spawn):
    lookalike = subprocess.Popen(["bash", "-c", {SENTINEL!r}], start_new_session=True)
    record(lookalike.pid)
    handle = managed_spawn(["bash", "-c", {SENTINEL!r}])
    record(handle.pgid)
    time.sleep(0.4)
    handle.reap()
"""
        ),
    )
    result = nested.run()
    lookalike_pgid, managed_pgid = result.pgids[0], result.pgids[1]
    assert wait_gone(managed_pgid), "the managed group was not reaped"
    assert group_alive(lookalike_pgid), (
        "cleanup killed a process it did not create — ownership was proved by "
        "something other than a registered group id"
    )
