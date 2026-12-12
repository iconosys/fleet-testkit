"""fleet-testkit — structural containment for test-spawned processes.

A test that starts a process must not be able to leak it, including
when the run is killed, times out, or a parallel worker dies. The three parts:

- ``supervisor`` — an external process, outside every pytest failure domain,
  that is the real parent of every payload and holds a socket lease per owner;
- ``spawn`` — the only sanctioned way to create a process from a test path;
- ``policy`` / ``astgate`` — runtime and static rejection of everything else.

"""

from importlib.metadata import version as _distribution_version

from .spawn import ManagedProcess, ManagedTimeout, popen, run

__all__ = [
    "ManagedProcess",
    "ManagedTimeout",
    "UNIX_SOCKET_PATH_MAX",
    "__version__",
    "popen",
    "run",
    "short_socket_dir",
]


def __getattr__(name: str):
    if name in ("UNIX_SOCKET_PATH_MAX", "short_socket_dir"):
        from . import temproot

        return getattr(temproot, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


#: Derived, never written twice. A hardcoded literal here said ``0.1.0`` while the
#: distribution said ``0.2.0``, and the divergence is worse than cosmetic: ``required_plugins``
#: resolves the DISTRIBUTION version, so a session diagnosing a ``fleet-testkit>=0.2`` refusal
#: reads this attribute, sees ``0.1.0``, and blames a pin that is actually satisfied.
#: No fallback is wired for an uninstalled tree on purpose -- this package reaches callers as a
#: pytest entry-point plugin, so being installed is a precondition, and a ``PackageNotFoundError``
#: naming the missing distribution is a better answer than a stale constant that reads as fact.
__version__ = _distribution_version(__name__)
