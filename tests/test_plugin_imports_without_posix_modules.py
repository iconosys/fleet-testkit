"""The plugin pytest loads through ``addopts`` must import on a host without POSIX-only modules.

On Windows ``pwd`` and ``fcntl`` do not exist. ``spawn.py`` imported ``pwd`` at module top, and the
package ``__init__`` imports ``spawn``, so ``-p fleet_testkit`` failed every pytest run there before
collection started. The child interpreter below blocks both modules the way Windows
lacks them, then imports the plugin exactly as pytest does.
"""

from __future__ import annotations

import sys
import textwrap

from fleet_testkit import run

_BLOCK_POSIX_ONLY = textwrap.dedent(
    """
    import importlib.abc
    import sys

    class _WindowsLacks(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name in ("pwd", "fcntl"):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    for name in ("pwd", "fcntl"):
        sys.modules.pop(name, None)
    sys.meta_path.insert(0, _WindowsLacks())
    # Windows has msvcrt where POSIX has fcntl; only its import is exercised here. subprocess
    # picks its platform by importing msvcrt, so it is loaded first to keep this host's.
    import subprocess  # noqa: F401

    if "msvcrt" not in sys.modules:
        import types

        msvcrt = types.ModuleType("msvcrt")
        msvcrt.LK_NBLCK, msvcrt.LK_UNLCK, msvcrt.LK_LOCK = 2, 0, 1
        msvcrt.locking = lambda fd, mode, nbytes: None
        sys.modules["msvcrt"] = msvcrt

    import fleet_testkit
    import fleet_testkit.plugin
    import fleet_testkit.spawn

    print("imported")
    """
)


def test_given_no_pwd_or_fcntl_when_the_plugin_is_imported_then_it_loads() -> None:
    result = run([sys.executable, "-c", _BLOCK_POSIX_ONLY], timeout=60)

    stdout = (
        result.stdout.decode() if isinstance(result.stdout, bytes) else result.stdout
    )
    stderr = (
        result.stderr.decode() if isinstance(result.stderr, bytes) else result.stderr
    )
    assert result.returncode == 0, stderr
    assert stdout.strip() == "imported"
