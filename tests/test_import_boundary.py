"""With no hook configured, the package imports nothing beyond the stdlib and its declared deps.

The check runs in an isolated interpreter (``-I -S``) whose path holds only the standard
library, this package's source and the installed distributions of its declared runtime
dependencies. It imports every module, then drives the supervisor's start-up with a protect
variable set and no hook named, and reports every loaded module that belongs to none of
those. A ``site``-less interpreter cannot see editable installs, so an import of a consumer's
package fails or shows up here rather than being satisfied by the host's environment.
"""

from __future__ import annotations

import json
import os
import re
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

import pytest

from fleet_testkit_nested_helpers import run_isolated

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX supervisor only"
)

SRC = Path(__file__).resolve().parents[1] / "src"

PROBE = r"""
import json
import os
import pkgutil
import importlib
import sys
import threading

sys.path[:] = json.loads(os.environ["BOUNDARY_PATH"])
allowed = set(json.loads(os.environ["BOUNDARY_TOPS"])) | set(sys.stdlib_module_names)

import fleet_testkit

for info in pkgutil.walk_packages(fleet_testkit.__path__, "fleet_testkit."):
    importlib.import_module(info.name)

from fleet_testkit import supervisor_main

read_fd, write_fd = os.pipe()


def report():
    with os.fdopen(read_fd) as ready:
        ready.readline()
    tops = {name.partition(".")[0] for name in list(sys.modules)}
    outside = sorted(
        top for top in tops
        if top not in allowed
        and top != "__main__"
        and not top.startswith("_sysconfigdata_")
    )
    print(json.dumps({"outside": outside, "loaded": sorted(tops)}), flush=True)
    os._exit(0)


threading.Thread(target=report, daemon=True).start()
supervisor_main.main(
    ["--run-id", "boundary", "--socket", os.environ["BOUNDARY_SOCKET"],
     "--ready-fd", str(write_fd)]
)
"""


def _requirement_name(spec: str) -> str | None:
    if ";" in spec and "extra ==" in spec.split(";", 1)[1]:
        return None
    match = re.match(r"[A-Za-z0-9._-]+", spec)
    return match.group(0) if match else None


def _closure(names: list[str]) -> list[metadata.Distribution]:
    seen: dict[str, metadata.Distribution] = {}
    pending = list(names)
    while pending:
        name = pending.pop()
        key = name.lower().replace("_", "-")
        if key in seen:
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        seen[key] = dist
        for spec in dist.requires or []:
            child = _requirement_name(spec)
            if child:
                pending.append(child)
    return list(seen.values())


def _top_levels(dist: metadata.Distribution) -> set[str]:
    tops = set()
    for file in dist.files or []:
        parts = Path(str(file)).parts
        if not parts or parts[0].endswith((".dist-info", ".data")) or parts[0] == "..":
            continue
        top = parts[0]
        tops.add(top[:-3] if top.endswith(".py") else top)
    return tops


def test_given_no_hook_configured_when_every_module_loads_and_the_supervisor_starts_then_nothing_outside_the_boundary_is_imported(
    tmp_path, fleet_socket_dir
):
    declared = [
        _requirement_name(spec)
        for spec in metadata.distribution("fleet-testkit").requires or []
    ]
    declared = [name for name in declared if name]
    assert "pytest" in declared, "the distribution declares no pytest dependency"
    closure = _closure(declared)
    tops = sorted(set().union(*(_top_levels(dist) for dist in closure)))
    roots = sorted({str(Path(str(dist.locate_file(""))).resolve()) for dist in closure})
    stdlib = [sysconfig.get_path("stdlib"), sysconfig.get_path("platstdlib")]
    dynload = [entry for entry in sys.path if entry.endswith("lib-dynload")]
    path = [*dict.fromkeys([*stdlib, *dynload, str(SRC), *roots])]
    print(
        "boundary closure:",
        ", ".join(f"{d.metadata['Name']} {d.version}" for d in closure),
    )

    result = run_isolated(
        PROBE,
        cwd=tmp_path,
        env={
            **os.environ,
            "BOUNDARY_PATH": json.dumps(path),
            "BOUNDARY_TOPS": json.dumps([*tops, "fleet_testkit"]),
            "BOUNDARY_SOCKET": str(fleet_socket_dir / "b.sock"),
            "FLEET_TESTKIT_STATE_DIR": str(tmp_path / "state"),
            "AIH_BATCH_CGROUP": "/not/a/real/leaf",
        },
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert "fleet_testkit" in report["loaded"]
    assert report["outside"] == [], report
