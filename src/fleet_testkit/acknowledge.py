"""Acknowledge open incidents so the next run may start clean again.

Deliberately a separate, explicit act. An incident means a run died leaving
processes behind, and clearing that record is a decision a person makes after
fixing the owning test — not something a re-run does for them.

The ledger is host-wide, so this clears a latch for every session on the machine, not
just the caller's: the ack therefore names its actor, and it acts on the set
it just listed rather than re-reading, so what it reports is what it did.

``--yes`` clears only the incidents whose origin is the invoking checkout;
another checkout's incident, or one with no recorded origin, stays open unless it is
named with ``--run-id``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import incidents as incidents_mod
from . import ledger, settings


def _actor_summary(record: dict) -> str:
    actor = record.get("actor")
    if not isinstance(actor, dict):
        return "an actor that recorded nothing about itself"
    parts = [
        f"{key}={actor[key]}"
        for key in ("session", "user", "pid", "cwd")
        if actor.get(key) is not None
    ]
    return " ".join(parts) or "an actor that recorded nothing about itself"


def _when(record: dict) -> str:
    ts = record.get("ts")
    if not isinstance(ts, (int, float)):
        return "at an unrecorded time"
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def _checkout_root() -> Path:
    """The invoking checkout's root: git's top level for the cwd, else the cwd itself."""
    top = incidents_mod._git(["rev-parse", "--show-toplevel"], Path.cwd())
    return Path(top) if top else Path.cwd()


def _origin_summary(incident: dict) -> str:
    origin = incident.get("origin")
    if not isinstance(origin, dict):
        return "no recorded origin"
    return f"worktree={origin.get('worktree')} branch={origin.get('branch')}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fleet_testkit.acknowledge",
        description="Acknowledge open fleet-testkit incidents owned by this checkout.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="acknowledge this checkout's incidents and any named by --run-id",
    )
    parser.add_argument(
        "--run-id",
        action="append",
        default=[],
        dest="run_ids",
        help="also acknowledge another checkout's incident by its run id (repeatable)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        incidents = ledger.open_incidents()
    except ledger.LedgerDirectoryMissing as missing:
        print(
            f"fleet-testkit: {missing} -- nothing has been recorded there, so nothing was read."
        )
        return 0
    if not incidents:
        print(f"fleet-testkit: no open incidents in {ledger.ledger_dir()}.")
        return 0
    checkout = _checkout_root()
    current = incidents_mod.capture_origin(checkout)
    named = set(args.run_ids)
    unknown = named - {str(i.get("run_id")) for i in incidents}
    if unknown:
        print(
            "fleet-testkit: --run-id matches no open incident: "
            + ", ".join(sorted(unknown)),
            file=sys.stderr,
        )
        return 2
    mine = [
        i for i in incidents if incidents_mod.origin_matches(i.get("origin"), current)
    ]
    chosen = [i for i in incidents if i in mine or str(i.get("run_id")) in named]
    left = [i for i in incidents if i not in chosen]
    for incident in incidents:
        owners = ledger.incident_owners(incident)
        groups = incident.get("groups")
        if incident in mine:
            scope = "yours"
        elif str(incident.get("run_id")) in named:
            scope = "other checkout, named by --run-id"
        else:
            scope = f"other checkout, {_origin_summary(incident)}"
        print(
            f"run_id={incident.get('run_id')} "
            f"detected_by={incident.get('detected_by')} "
            f"groups={len(groups) if isinstance(groups, list) else 0} "
            f"owners={', '.join(owners) or 'unknown'} [{scope}]"
        )
    if not args.yes:
        print(
            f"\n{len(incidents)} open incident(s), {len(chosen)} would be acknowledged "
            f"by --yes (those marked yours or named by --run-id); {len(left)} belong "
            "to other checkouts and stay open unless named with --run-id <id>. "
            "Re-run with --yes once the owning tests are fixed.",
            file=sys.stderr,
        )
        return 1
    if not chosen:
        print(
            f"\nfleet-testkit: none of the {len(incidents)} open incident(s) is this "
            "checkout's, so nothing was acknowledged. Name another checkout's with "
            "--run-id <id> --yes.",
            file=sys.stderr,
        )
        return 1
    actor = ledger.default_actor(settings.for_path(checkout).session_id_env)
    result = ledger.acknowledge(chosen, actor=actor)
    print(f"acknowledged {len(result.acknowledged)} incident(s)")
    for incident, prior in result.already_acknowledged:
        print(
            f"already acknowledged before this call: run_id={incident.get('run_id')} "
            f"{_when(prior)} by {_actor_summary(prior)}"
        )
    if left:
        print(
            f"left open: {len(left)} incident(s) from other checkouts: "
            + ", ".join(sorted({str(i.get("run_id")) for i in left}))
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
