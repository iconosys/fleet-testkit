"""The `process_ownership` guard: no process a test starts may outlive it.

Hazard: a test spawns a payload and cleans it up in a
`try/finally`. That covers only the paths on which the interpreter still
unwinds. Under `SIGKILL`, a thread-method timeout, or a dead xdist worker it
does not run at all, and the payload is reparented to init and lives for days.
Measured twice on this machine: 30 survivors, then 80 from a single test, plus
40 more inside three deleted worktrees at five days old.

Containment has three layers, and only the first survives abrupt owner death:

1. the external supervisor, which is the payload's real parent and learns of
   owner death from a closed socket rather than from any Python that has to run;
2. per-test teardown reaping with loud attribution, for every ordinary path;
3. the spawn policy, which stops an unmanaged process being created at all.
"""

from __future__ import annotations

from .. import client, policy
from .base import EnforceResult, Guard, Phase, ProbeResult

VERSION_INTRODUCED = "0.1.0"


class ProcessOwnershipGuard(Guard):
    name = "process_ownership"
    phase = Phase.RUNTEST_TEARDOWN
    since = VERSION_INTRODUCED

    def enforce(self, ctx) -> EnforceResult:
        """Reap every group owned by `ctx.nodeid`, then report what was forced.

        Safety action is unconditional; success is conditional. The caller fails
        the owning test *after* this returns — never before, because failing
        first would leave the host contaminated.
        """
        lease = ctx.lease if getattr(ctx, "lease", None) else client.current()
        if lease is None:
            return EnforceResult()
        forced = lease.reap(nodeid=getattr(ctx, "nodeid", None), reason="teardown")
        return EnforceResult(
            changed=[f"pgid={entry['pgid']}" for entry in forced],
            actions=[
                f"reaped pgid={entry['pgid']} signals={','.join(entry['signals'])}"
                for entry in forced
            ],
        )

    # ------------------------------------------------------------------- probes

    def probe(self, victim) -> ProbeResult:
        """A sample suite that abandons a Bash-plus-`sleep` group must go red,
        and the group must be gone."""
        try:
            result = victim.run_sample(abandon_sentinel=True, guard_enabled=True)
        except Exception as exc:  # noqa: BLE001 - 2026-07-29: any failure from an
            # arbitrary victim probe suite must become a structured errored()
            # result, not crash the audit run; surfaced via ProbeResult, not swallowed.
            return ProbeResult.errored(f"{type(exc).__name__}: {exc}")
        if result.group_alive:
            return ProbeResult.failed(
                "the abandoned process group survived teardown", pgid=result.pgid
            )
        if result.returncode == 0:
            return ProbeResult.failed(
                "the leak was cleaned but the run stayed green — silent reaping"
            )
        return ProbeResult.passed("group reaped and the owning run went red")

    def negative_control(self, victim) -> ProbeResult:
        """The identical sample with the guard off must leak AND green.

        Returning PASS here means the protected probe above is indistinguishable
        from a no-op, which the audit reports as a distinct, more serious class
        of failure than a non-conformant repo.
        """
        try:
            result = victim.run_sample(abandon_sentinel=True, guard_enabled=False)
        except Exception as exc:  # noqa: BLE001 - 2026-07-29: any failure from an
            # arbitrary victim probe suite must become a structured errored()
            # result, not crash the audit run; surfaced via ProbeResult, not swallowed.
            return ProbeResult.errored(f"{type(exc).__name__}: {exc}")
        if not result.group_alive:
            return ProbeResult.passed(
                "control did not leak — the guard cannot be shown to matter"
            )
        if result.returncode != 0:
            return ProbeResult.passed(
                "control leaked but the run still went red for another reason"
            )
        return ProbeResult.failed(
            "control leaked and greened, as required", pgid=result.pgid
        )


class SpawnPolicyGuard(Guard):
    """Rejects process creation that never reaches the supervisor at all."""

    name = "spawn_policy"
    phase = Phase.IMPORT
    since = VERSION_INTRODUCED

    def enforce(self, ctx) -> EnforceResult:
        policy.POLICY.configure(ctx.mode, ctx.test_roots)
        policy.install()
        return EnforceResult(actions=[f"audit hook installed in {ctx.mode} mode"])

    def probe(self, victim) -> ProbeResult:
        try:
            result = victim.run_sample(raw_spawn=True, guard_enabled=True, enforce=True)
        except Exception as exc:  # noqa: BLE001 - 2026-07-29: any failure from an
            # arbitrary victim probe suite must become a structured errored()
            # result, not crash the audit run; surfaced via ProbeResult, not swallowed.
            return ProbeResult.errored(f"{type(exc).__name__}: {exc}")
        if result.returncode == 0:
            return ProbeResult.failed("a raw spawn from a test path was allowed")
        return ProbeResult.passed(
            "raw spawn rejected before the child escaped ownership"
        )

    def negative_control(self, victim) -> ProbeResult:
        try:
            result = victim.run_sample(raw_spawn=True, guard_enabled=False)
        except Exception as exc:  # noqa: BLE001 - 2026-07-29: any failure from an
            # arbitrary victim probe suite must become a structured errored()
            # result, not crash the audit run; surfaced via ProbeResult, not swallowed.
            return ProbeResult.errored(f"{type(exc).__name__}: {exc}")
        if result.returncode != 0:
            return ProbeResult.passed(
                "control was rejected anyway — policy proves nothing"
            )
        return ProbeResult.failed("control allowed the raw spawn, as required")
