"""Entry point of the supervisor process: ``python -m fleet_testkit.supervisor_main``.

The supervisor runs in its own process, started by :func:`fleet_testkit.client.start_supervisor`.
Only that process loads the consumer's configured protect hook, so the hook loader lives here,
in a module the library never imports in-process. Code that imports :mod:`fleet_testkit` for its
helpers therefore never reaches a load of a module named by configuration.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

from .settings import SettingsError
from .supervisor import DEFAULT_GRACE, Supervisor


def resolve_hook(spec: str) -> Callable:
    """Import ``module:function`` and return the callable; any failure names ``spec``."""
    module_name, _, attribute = spec.partition(":")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise SettingsError(
            f"hook {spec!r} cannot be imported: {type(exc).__name__}: {exc}"
        ) from exc
    target = getattr(module, attribute, None)
    if target is None:
        raise SettingsError(
            f"hook {spec!r}: module {module_name!r} has no {attribute!r}"
        )
    if not callable(target):
        raise SettingsError(f"hook {spec!r} is not callable")
    return target


def main(argv: list[str] | None = None) -> int:
    """Serve one run's leases until shutdown.

    The parent already used ``start_new_session``; ``setsid`` here detaches from any terminal
    or job-control context inherited anyway, so a signal aimed at the pytest process group
    cannot reach the supervisor, and EPERM as an existing session leader is fine.
    """
    parser = argparse.ArgumentParser(prog="fleet-testkit-supervisor")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--ready-fd", type=int, default=None)
    parser.add_argument("--grace", type=float, default=DEFAULT_GRACE)
    parser.add_argument("--protect-hook", default=None, metavar="MODULE:FUNCTION")
    parser.add_argument("--protect-when-env", default=None, metavar="VARIABLE")
    args = parser.parse_args(argv)
    if (args.protect_hook is None) != (args.protect_when_env is None):
        parser.error("--protect-hook and --protect-when-env go together")

    try:
        os.setsid()
    except OSError:
        pass

    batch = os.environ.get(args.protect_when_env) if args.protect_when_env else None
    protect = None
    if batch:
        try:
            protect = resolve_hook(args.protect_hook)
        except SettingsError as exc:
            print(f"fleet-testkit-supervisor: {exc}", file=sys.stderr, flush=True)
            return 2
    supervisor = Supervisor(args.run_id, Path(args.socket), grace=args.grace)
    if protect is not None:
        supervisor.batch_cgroup = (batch, protect(batch))
    supervisor.bind()
    if args.ready_fd is not None:
        with os.fdopen(args.ready_fd, "w") as ready:
            ready.write(json.dumps({"pid": os.getpid(), "socket": args.socket}) + "\n")
    try:
        supervisor.serve_forever()
    except KeyboardInterrupt:
        supervisor.running = False
        supervisor._shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
