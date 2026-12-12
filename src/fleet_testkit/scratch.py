"""Where this fleet's pytest scratch trees live, and where they must still be looked for.

``tempfile.gettempdir()`` was once the only answer. On a machine whose ``/tmp``
is not its own mount that pins every run root, every per-test ``HOME`` tree and every
``.cache/pre-commit`` inside one to whichever filesystem holds ``/tmp``. Measured on
a Linux build host: ``df`` reports ``/tmp`` as ``/dev/root``, 97 GB, which reached 100% and killed
a pre-commit hook with ``ENOSPC`` while a 492 GB ``/data`` sat at 37%. The path string says
nothing about this -- only ``df`` does -- so the choice has to be configurable per machine
rather than derived from a name.

TWO functions, and the second is the whole reason this is a module rather than a constant.

:func:`scratch_root` is the WRITE side: one answer, where new trees go.

:func:`scratch_roots` is the READ side: the UNION of the configured root and the platform
temp dir, so a relocation cannot orphan what the old location still holds. That shape is a
direct response to a measured failure next door: ``uv``'s cache had been relocated to
another volume, and the 12.68 GB pre-relocation copy left in ``$HOME`` was invisible to
``uv cache prune`` forever, because that command operates on the ACTIVE directory. A
relocation whose collectors follow the pointer and whose residue does not is a relocation
that converts bounded garbage into permanent garbage. Every sweeping caller here takes the
union; only the allocator takes the single root.
"""

from __future__ import annotations

import os
import stat
import tempfile
import warnings
from pathlib import Path

#: Highest-precedence knob. Set for one invocation, one shell, or one machine's profile.
ENV_ROOT = "FLEET_TESTKIT_SCRATCH_ROOT"

#: Where the persistent per-machine file lives, overridable so a test never reads the
#: developer's real configuration. Mirrors :func:`fleet_testkit.ledger.state_dir`.
ENV_CONFIG_DIR = "FLEET_TESTKIT_CONFIG_DIR"

#: A one-line plain-text file holding an absolute path. Deliberately NOT TOML: the
#: standalone collector scripts a consumer ships must run under a system interpreter that
#: predates ``tomllib``, and a knob only half the readers can parse is worse than a knob
#: expressed in a format all of them can.
CONFIG_FILENAME = "scratch-root"


def config_path() -> Path:
    """The per-machine configuration file, whether or not it exists."""
    override = os.environ.get(ENV_CONFIG_DIR)
    if override:
        return Path(override) / CONFIG_FILENAME
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "fleet-testkit" / CONFIG_FILENAME


def _configured_value() -> str | None:
    """The raw configured path, environment first, then the file. ``None`` if unset."""
    env = os.environ.get(ENV_ROOT, "").strip()
    if env:
        return env
    try:
        first_line = config_path().read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return first_line.splitlines()[0].strip() if first_line else None


def configured_root() -> Path | None:
    """A usable configured scratch root, or ``None`` to mean "use the platform default".

    Unusable configuration degrades to the default instead of failing, because the caller
    is a pytest plugin: a typo in a machine's knob must not make every suite on that
    machine unrunnable. It warns, so the degradation is not silent -- the mistake this is
    guarding against is a relocation that quietly did not happen.
    """
    value = _configured_value()
    if value is None:
        return None
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        _warn(f"{value!r} is not an absolute path")
        return None
    # Which components do not exist YET, read BEFORE the mkdir -- afterwards they all exist
    # and there is no way to tell what this call created from what it adopted.
    will_create = _absent_components(candidate)
    try:
        candidate.mkdir(mode=_PRIVATE_MODE, parents=True, exist_ok=True)
    except OSError as error:
        _warn(f"{candidate} cannot be created: {type(error).__name__}: {error}")
        return None
    if not os.access(candidate, os.W_OK | os.X_OK):
        _warn(f"{candidate} is not writable")
        return None
    # AFTER the writability check, not before, and the order is load-bearing: tightening the
    # mode GRANTS owner write, so running this first repairs the very condition the check
    # exists to detect and the warning never fires. Caught by
    # `test_given_an_unwritable_configured_root_...`, whose fixture is mode 0o500 -- which the
    # path proof would accept anyway, since it carries no group or other write.
    if not _make_private(candidate, will_create):
        return None
    return candidate


# A scratch root holds one run's whole private state, so it is owner-only. This is the mode
# `mkdir` was already being asked for; the constant exists because the mode is now ALSO a
# post-condition, and the two must not be able to drift apart.
_PRIVATE_MODE = 0o700


def _absent_components(candidate: Path) -> list[Path]:
    """``candidate`` and every ancestor that does not exist yet, deepest first."""
    absent = []
    current = candidate
    while not current.exists():
        absent.append(current)
        if current == current.parent:
            break
        current = current.parent
    return absent


def _make_private(candidate: Path, created: list[Path]) -> bool:
    """Enforce ``_PRIVATE_MODE`` on every component this module is answerable for.

    `mkdir` cannot do this, in two separate ways that each produced a live failure
    (8 red test bodies in a consumer's suite):

    * ``mode=`` applies only when `mkdir` CREATES. A pre-existing root keeps whatever mode it
      had -- a configured root sat at 0775 -- and `os.access(W_OK | X_OK)` passes on a
      group-writable directory we own, so nothing downstream noticed until a consumer that
      walks the path refused it.
    * with ``parents=True`` the mode reaches the LEAF ONLY. Parents are created with
      ``0o777 & ~umask``, which is 0775 wherever the umask is 0002 (this host). So the
      creation path can plant the violation in a parent while the leaf is correct.

    Both matter because the consumer was a permission audit that walks EVERY
    component to `/` and refuses any that is group/other writable without the sticky bit.

    Scope is deliberate: the components this call created, plus the configured root itself.
    An ancestor that already existed is somebody else's directory and is not ours to chmod --
    `/tmp` at 1777 is the obvious case, and it is legitimately exempt via its sticky bit.
    That leaves one residual this function cannot close: a lax PRE-EXISTING ancestor would
    still be refused downstream. It is not silently repaired here, because quietly tightening
    a directory we do not own is the worse failure; the consumer's refusal names the
    offending component.
    """
    for component in dict.fromkeys([*reversed(created), candidate]):
        try:
            # Skip when it already matches. This runs on every pytest startup, so an
            # unconditional chmod would be a standing false filesystem event rather than a
            # one-off (the artifact-writes rule).
            if stat.S_IMODE(component.lstat().st_mode) == _PRIVATE_MODE:
                continue
            os.chmod(component, _PRIVATE_MODE)
        except OSError as error:
            _warn(
                f"{component} could not be made private "
                f"({type(error).__name__}: {error}); a path proof that walks its components "
                f"would refuse it"
            )
            return False
    return True


def _warn(detail: str) -> None:
    warnings.warn(
        f"fleet-testkit scratch root configuration ignored ({detail}); falling back to "
        f"{tempfile.gettempdir()}. Set {ENV_ROOT} or {config_path()}.",
        stacklevel=3,
    )


def _inside_git_checkout(path: Path) -> bool:
    """Detect Git markers under either spelling, ignoring empty sandbox placeholders."""
    seen: set[Path] = set()
    for base in (path, Path(os.path.realpath(path))):
        for ancestor in (base, *base.parents):
            if ancestor in seen:
                continue
            seen.add(ancestor)
            marker = ancestor / ".git"
            if not os.path.lexists(marker):
                continue
            try:
                if marker.is_symlink() or not marker.is_dir() or any(marker.iterdir()):
                    return True
            except OSError:
                return True
    return False


def existing_configured_root() -> Path | None:
    value = _configured_value()
    if not value:
        return None
    candidate = Path(value).expanduser()
    if not candidate.is_absolute() or not candidate.is_dir():
        return None
    if _inside_git_checkout(candidate):
        return None
    return candidate


def existing_roots() -> list[Path]:
    ordered: list[Path] = []
    for base in (existing_configured_root(), Path(tempfile.gettempdir())):
        if base is None:
            continue
        for spelling in (base, Path(os.path.realpath(base))):
            if spelling not in ordered:
                ordered.append(spelling)
    return ordered


def scratch_root() -> Path:
    """Where a NEW scratch tree is allocated. The platform temp dir when unconfigured."""
    return configured_root() or Path(tempfile.gettempdir())


def scratch_roots() -> list[Path]:
    """Every base a sweep must look under, most-current first and de-duplicated.

    Both spellings of each base are included. That is load-bearing on macOS rather than
    defensive: there ``tempfile.gettempdir()`` answers a path under ``/var`` while ``/var``
    is a symlink to ``/private/var``, so a collector that resolves candidate paths but not
    its own roots matches nothing. On Linux the two spellings coincide and the set
    collapses.
    """
    ordered: list[Path] = []
    configured = configured_root()
    for base in (configured, Path(tempfile.gettempdir())):
        if base is None:
            continue
        for spelling in (base, Path(os.path.realpath(base))):
            if spelling not in ordered:
                ordered.append(spelling)
    return ordered
