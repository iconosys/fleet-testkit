"""Runtime spawn policy, enforced with a CPython audit hook.

The AST rule cannot see a dynamic alias, a name bound at runtime, or a spawn
made from inside a library the test called. The audit hook can, because CPython
raises the event from inside the process-creation primitive itself, after every
layer of indirection has already resolved.

This is a backstop, not a sandbox. CPython documents that audit hooks are not a
sandbox and can be bypassed by code that means to; the contract here is over
cooperative fleet test code, and it is stated that way rather than overclaimed.
"""

from __future__ import annotations

import os
import site
import sys
import sysconfig
import threading
from contextlib import contextmanager
from pathlib import Path

# The process-creation gateways CPython raises audit events for.
# `multiprocessing.Process` needs no entry of its own: every start method
# reaches os.fork or os.posix_spawn, both of which are below.
#
# `_posixsubprocess.fork_exec` is the private primitive `subprocess.Popen` uses
# underneath, and it raises its own event. It is not redundant: hooking only the
# public name would miss a caller that reaches the primitive directly. It was
# absent from the first version of this set and the inventory probe in
# tests/test_contract_and_state.py is what found it — which is the probe doing
# its job rather than restating this list back to itself.
PROCESS_CREATION_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "_posixsubprocess.fork_exec",
        "os.system",
        "os.spawn",
        "os.posix_spawn",
        "os.fork",
        "os.forkpty",
        "os.exec",
        "pty.spawn",
    }
)

MODE_OFF = "off"
MODE_WARN = "warn"
MODE_ENFORCE = "enforce"


def _root_spellings(candidates, *, trailing_sep: bool) -> tuple[str, ...]:
    roots: list[str] = []
    for candidate in candidates:
        if not candidate:
            continue
        raw = os.path.abspath(str(candidate))
        for spelling in (raw, os.path.realpath(raw)):
            root = spelling.rstrip(os.sep) + os.sep if trailing_sep else spelling
            if root not in roots:
                roots.append(root)
    return tuple(roots)


_state = threading.local()
_PACKAGE_ROOT = str(Path(__file__).resolve().parent)
_PACKAGE_ROOTS = _root_spellings(
    (os.path.dirname(os.path.abspath(__file__)),), trailing_sep=True
)

ATTRIBUTED = "test-path"
UNATTRIBUTED = "unattributed"


def _library_roots() -> tuple[str, ...]:
    """Where interpreter-provided code lives: the stdlib and every site-packages.

    Frames under these are TRANSPARENT to attribution: ``subprocess``,
    ``os``, ``multiprocessing`` and any installed wrapper library are how a spawn is
    reached, never who asked for it. Both the configured spelling and its realpath are
    kept, since ``co_filename`` carries whichever form the import system saw.
    """
    paths = sysconfig.get_paths()
    candidates = [
        paths.get(key) for key in ("stdlib", "platstdlib", "purelib", "platlib")
    ]
    try:
        candidates.extend(site.getsitepackages())
    except AttributeError:  # pragma: no cover - some embedded interpreters
        pass
    try:
        candidates.append(site.getusersitepackages())
    except AttributeError:  # pragma: no cover
        pass
    return _root_spellings(candidates, trailing_sep=True)


_LIBRARY_ROOTS = _library_roots()
_FROZEN_PREFIX = "<frozen "


def _is_library_frame(filename: str) -> bool:
    """True for a frame that merely TRANSMITS a spawn: this package, stdlib, site-packages.

    A frozen stdlib module (``<frozen os>`` on 3.11+) has no path and is recognised by
    its module name; a frozen module outside the stdlib is NOT library code and falls
    through to the unresolvable arm in :func:`_attribute`.
    """
    if filename.startswith(_PACKAGE_ROOTS):
        return True
    if filename.startswith(_FROZEN_PREFIX):
        module = filename[len(_FROZEN_PREFIX) :].rstrip(">").partition(".")[0]
        return module in sys.stdlib_module_names
    if filename.startswith(_LIBRARY_ROOTS):
        return True
    if os.path.isabs(filename):
        resolved = os.path.realpath(filename)
        if resolved != filename:
            return resolved.startswith(_PACKAGE_ROOTS) or resolved.startswith(
                _LIBRARY_ROOTS
            )
    return False


class UnmanagedSpawn(RuntimeError):
    """A test path created a process outside the managed spawn API."""


class _Policy:
    def __init__(self) -> None:
        self.mode = MODE_OFF
        self.test_roots: tuple[str, ...] = ()
        self.violations: list[dict] = []
        self.installed = False
        #: The run ledger a violation is persisted into, set by the
        #: plugin once the supervisor has a run id. ``None`` -- a collect-only run, or a
        #: process no plugin configured -- keeps violations in-memory only.
        self.ledger = None
        self._persisted: set[tuple[str, int, str | None]] = set()

    def configure(self, mode: str, test_roots) -> None:
        self.mode = mode
        self.test_roots = _root_spellings(test_roots, trailing_sep=False)


POLICY = _Policy()


@contextmanager
def sanctioned():
    """Mark the current thread's process creation as going through the guard."""
    previous = getattr(_state, "depth", 0)
    _state.depth = previous + 1
    try:
        yield
    finally:
        _state.depth = previous


def is_sanctioned() -> bool:
    return getattr(_state, "depth", 0) > 0


def _disabled() -> bool:
    """Negative-control switch, refused unless explicitly armed."""
    if os.environ.get("FLEET_TESTKIT_NEGATIVE_CONTROL") != "1":
        return False
    raw = os.environ.get("FLEET_TESTKIT_DISABLE", "")
    return "spawn_policy" in {part.strip() for part in raw.split(",") if part.strip()}


def _frame_filename(frame) -> str:
    """The file a frame's code came from, surviving stale cached bytecode across checkouts.

     ``co_filename`` is baked in when a module is compiled. CPython's own loader rewrites it to
     the current source path on every load, but pytest's assertion-rewrite cache does not, and it
     reuses a cached pyc whenever the source's mtime and size match. A checkout that was moved
     or copied therefore runs every rewritten module, this plugin included, under its old path
    : the policy's own frames then matched neither ``_PACKAGE_ROOTS``
     nor a test root, so every spawn attributed to None and the policy failed open. When
     ``co_filename`` differs from the module's live ``__file__``, prefer ``__file__`` if the old
     path no longer exists or if both exist with the same basename (a copied checkout or a
     recreated worktree at the old path). ``<string>``-style names and existing files with a
     different basename compiled into another module's globals pass through unchanged.
    """
    filename = frame.f_code.co_filename
    if not filename or filename.startswith("<"):
        return filename
    module_file = frame.f_globals.get("__file__")
    if not isinstance(module_file, str) or not module_file or filename == module_file:
        return filename
    if not os.path.exists(filename):
        return module_file
    if os.path.basename(filename) == os.path.basename(module_file) and os.path.exists(
        module_file
    ):
        return module_file
    return filename


def _is_transparent_frame(frame) -> bool:
    """True for an instrumentation wrapper frame that delegates spawns verbatim."""
    codes = frame.f_globals.get("__fleet_testkit_transparent_codes__")
    return isinstance(codes, (set, frozenset)) and frame.f_code in codes


def _attribute() -> tuple[str, int, str] | None:
    """Who asked for this spawn: ``(file, line, attribution)``, or ``None``.

    The INNERMOST frame that is not library code decides:

    - under a configured test root -> ``(file, line, ATTRIBUTED)``: test-path code
      created the process and must go through ``fleet_testkit.spawn``;
    - any other real path -> ``None``: production code spawned in-process on a test's
      behalf, a direct short-lived child of the pytest process and not a test payload.
      A test-path frame FURTHER UP the stack does not change that -- the previous
      nearest-test-frame walk blamed the calling test line for 2 of every 3 sites and
      advised ``fleet_testkit.spawn`` where no process is created;
    - no resolvable path (``<string>``, a non-stdlib frozen module, an empty name) ->
      ``(name, line, UNATTRIBUTED)``: recorded rather than skipped, because a
      spawn nobody can be shown to own is the failure mode this policy exists for.
    """
    if not POLICY.test_roots:
        return None
    frame = sys._getframe(1)
    while frame is not None:
        if _is_transparent_frame(frame):
            frame = frame.f_back
            continue
        filename = _frame_filename(frame)
        if _is_library_frame(filename):
            frame = frame.f_back
            continue
        if not filename or filename.startswith("<"):
            return filename or "<unknown>", frame.f_lineno, UNATTRIBUTED
        resolved = os.path.realpath(filename) if os.path.isabs(filename) else filename
        for root in POLICY.test_roots:
            prefix = root.rstrip(os.sep) + os.sep
            if (
                filename == root
                or filename.startswith(prefix)
                or resolved == root
                or resolved.startswith(prefix)
            ):
                return filename, frame.f_lineno, ATTRIBUTED
        return None
    return None


#: Where each process-creation audit event carries the argv it is about to run
#: (CPython's documented event signatures). ``os.fork`` and ``os.forkpty`` carry none,
#: and ``_posixsubprocess.fork_exec`` is deliberately absent: it fires INSIDE the
#: ``subprocess.Popen`` call that already fired its own event with the argv, so the
#: digest comes from that one and this one is deduplicated against it below.
_ARGV_POSITION = {
    "subprocess.Popen": 1,  # (executable, args, cwd, env)
    "os.posix_spawn": 1,  # (path, argv, env)
    "os.exec": 1,  # (path, args, env)
    "os.spawn": 2,  # (mode, path, args, env)
    "os.system": 0,  # (command,)
}


def _argv_digest(event: str, args) -> str | None:
    """The digest the SUPERVISOR would have recorded for this spawn, or ``None``.

    Same function as the managed path (:func:`fleet_testkit.ledger.cmd_digest`), over
    the same tokens, so a residue group reaped later -- whose digest is computed from
    the live process's own command line -- joins to this record on equality. A digest, never the argv: this reaches the durable ledger and an argv can
    carry a credential.
    """
    position = _ARGV_POSITION.get(event)
    if position is None:
        return None
    try:
        argv = args[position]
    except (IndexError, TypeError):
        return None
    if isinstance(argv, (str, bytes, os.PathLike)):
        argv = [argv]
    try:
        tokens = [
            os.fsdecode(part) if isinstance(part, (bytes, os.PathLike)) else str(part)
            for part in argv
        ]
    except (TypeError, ValueError):
        return None
    if not tokens:
        return None
    from . import ledger  # lazy: ledger has no reason to import the policy

    return ledger.cmd_digest(tokens)


def current_nodeid() -> str | None:
    """The test pytest is running in this process right now, or ``None``.

    Read from ``PYTEST_CURRENT_TEST``, which pytest sets for the duration of each
    setup/call/teardown stage as ``"<nodeid> (<stage>)"`` -- in xdist workers too, so
    the one carrier covers every process a violation can happen in.
    """
    raw = os.environ.get("PYTEST_CURRENT_TEST")
    if not raw:
        return None
    nodeid, _, _stage = raw.rpartition(" (")
    return nodeid or raw


def _persist(record: dict) -> None:
    """Append the violation to the run ledger, once per (site, digest).

    Deduplicated so a single ``Popen`` call -- which raises ``subprocess.Popen`` and then
    ``_posixsubprocess.fork_exec`` from the same frame -- leaves one record with the
    digest rather than one with and one without. Never raises: the ledger is a
    diagnostic for the NEXT run's sweep, and an unwritable one must not change what
    this run does with the spawn.
    """
    book = POLICY.ledger
    if book is None:
        return
    site = (record["file"], record["line"])
    digest = record.get("cmd_digest")
    key = (*site, digest)
    if key in POLICY._persisted:
        return
    if digest is None and any(
        (file, line) == site and seen is not None
        for file, line, seen in POLICY._persisted
    ):
        return
    POLICY._persisted.add(key)
    try:
        book.append("violation", **record)
    except Exception:  # noqa: BLE001 - a diagnostic must never alter the spawn
        return


def _hook(event: str, args) -> None:
    if event not in PROCESS_CREATION_EVENTS:
        return
    if POLICY.mode == MODE_OFF or is_sanctioned() or _disabled():
        return
    site = _attribute()
    if site is None:
        return
    filename, lineno, attribution = site
    record = {
        "event": event,
        "file": filename,
        "line": lineno,
        "attribution": attribution,
        "nodeid": current_nodeid(),
        "cmd_digest": _argv_digest(event, args),
        "worker_id": os.environ.get("PYTEST_XDIST_WORKER"),
    }
    POLICY.violations.append(record)
    # Persisted BEFORE the mode decides anything: in warn mode the
    # spawn goes ahead and this record is the only durable link between the process it
    # creates and the test that created it -- the link the next run's sweep joins on
    # when that process outlives its run.
    _persist(record)
    where = f"{filename}:{lineno}"
    if attribution == UNATTRIBUTED:
        where += (
            " (UNATTRIBUTED: the innermost non-library frame has no resolvable "
            "source path, so no test root can own or clear this spawn)"
        )
    message = (
        f"unmanaged process creation: {event} at {where}\n"
        "Test-path code must create processes through fleet_testkit.spawn, "
        "which registers the process group with the external supervisor BEFORE "
        "the payload runs. A raw spawn is unowned: nothing reaps it when the "
        "worker or the run is killed."
    )
    if POLICY.mode == MODE_ENFORCE:
        raise UnmanagedSpawn(message)
    # A CLI runner temporarily replaces ``sys.stderr`` with the command-under-
    # test's captured stream. Reporting through it would corrupt that command's
    # protocol output (for example, a JSON-only resolver response). The original
    # stderr remains visible to pytest's file-descriptor capture, and violations
    # are also reported in the mandatory end-of-run summary.
    print(f"FLEET-TESTKIT WARNING: {message}", file=sys.__stderr__)


def install() -> None:
    """Install the audit hook. Idempotent, and irreversible by design.

    ``sys.addaudithook`` cannot be removed once added, which is a feature here:
    the hook cannot be uninstalled by test code that finds it inconvenient. Its
    *mode* is what changes.
    """
    if POLICY.installed:
        return
    sys.addaudithook(_hook)
    POLICY.installed = True
