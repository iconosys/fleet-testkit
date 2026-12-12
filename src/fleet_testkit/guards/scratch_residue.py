"""The `scratch_residue` guard: nothing rooted in a run's scratch tree outlives it.

Hazard: the three layers `process_ownership` describes all key on
*ownership*, and a process the supervisor never created has none. Measured
2026-09-28: a consumer's test drove its own process launcher, which is
production code and spawns a CLI with a raw `subprocess.Popen(...,
start_new_session=True)`. The payload that test needs is a `/bin/sh` wrapper with
SIGTERM masked looping on `sleep 10`, so only a SIGKILL to its group ends it -- and
the only code that would send one lives inside the pytest process. SIGKILL the run
inside that two-second window and the wrapper is immortal: reparented to init, its
own session leader, respawning `sleep 10` children for 1 day 16 hours with its cwd
already deleted. Alongside it, 71 retained scratch roots at 38.5 GB.

This guard keys on PATH rather than ownership, which is what lets it see an unowned
payload: every such process was started from, or sits in, the run's own scratch tree.
It has two arms and only the second survives abrupt owner death:

1. session finish, in-process: reap what is still rooted in this run's tree and turn
   the run red, so an ordinary leak is attributed to the run that caused it;
2. the next run's configure: reap what is rooted in a provably DEAD run's tree, write
   an incident so the existing open-incident check refuses to start clean, and only
   then reclaim the tree -- processes before directories, because the path is the last
   surviving link between a survivor and the test that started it.

What it cannot catch is stated in :mod:`fleet_testkit.residue`.
"""

from __future__ import annotations

from .. import residue
from .base import EnforceResult, Guard, Phase, ProbeResult

VERSION_INTRODUCED = "0.2.0"


class ScratchResidueGuard(Guard):
    name = "scratch_residue"
    phase = Phase.SESSIONFINISH
    since = VERSION_INTRODUCED

    def enforce(self, ctx) -> EnforceResult:
        """Reap every group rooted in ``ctx.root``, then report what was forced.

        An unsupported platform is reported as an explicit action rather than an
        empty one: "I could not look" and "nothing was there" must not render the
        same, which is the move that made a previous guard useless.
        """
        root = getattr(ctx, "root", None)
        if root is None:
            return EnforceResult()
        found = residue.find(root)
        if found == residue.UNSUPPORTED:
            return EnforceResult(actions=[f"residue scan unsupported for {root}"])
        if not found:
            return EnforceResult()
        outcomes = residue.reap(found)  # type: ignore[arg-type]
        return EnforceResult(
            changed=[f"pgid={outcome.pgid}" for outcome in outcomes],
            actions=[
                f"reaped pgid={outcome.pgid} matched_on={outcome.matched_on} "
                f"signals={','.join(outcome.signals)} died={outcome.died}"
                for outcome in outcomes
            ],
        )

    # ------------------------------------------------------------------- probes

    def probe(self, victim) -> ProbeResult:
        """A sample suite whose payload the supervisor never owned, abandoned inside
        the run's scratch tree, must be gone and must have turned the run red."""
        try:
            result = victim.run_sample(abandon_unowned=True, guard_enabled=True)
        except Exception as exc:  # noqa: BLE001 - an arbitrary victim's failure must
            # become a structured errored() result, never crash the audit run.
            return ProbeResult.errored(f"{type(exc).__name__}: {exc}")
        if result.group_alive:
            return ProbeResult.failed(
                "the unowned payload survived the run", pgid=result.pgid
            )
        if result.returncode == 0:
            return ProbeResult.failed(
                "the leak was cleaned but the run stayed green — silent reaping"
            )
        return ProbeResult.passed("unowned payload reaped and the owning run went red")

    def negative_control(self, victim) -> ProbeResult:
        """The identical sample with this guard off must leak AND green.

        A PASS here means the probe above cannot be distinguished from a no-op, and
        the audit treats that as worse than a non-conformant repo.
        """
        try:
            result = victim.run_sample(abandon_unowned=True, guard_enabled=False)
        except Exception as exc:  # noqa: BLE001 - see probe()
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
