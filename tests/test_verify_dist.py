"""``scripts/verify_dist.sh`` run on the real package and on tampered release files.

The full run builds the sdist and wheel, installs each into a fresh uv venv, runs the
example project against both and this suite against the wheel, so it is marked slow. A
tampered run stops at the sdist inspection, the private-content scan or the import of
every module from the installed copy, before the suite.
"""

from __future__ import annotations

import importlib.util
import io
import shutil
import tarfile
import tomllib
from pathlib import Path

import pytest

from fleet_testkit import spawn

PACKAGE = Path(__file__).resolve().parent.parent
SCRIPT = PACKAGE / "scripts" / "verify_dist.sh"
BUILD_SECONDS = 300
CHECK_SECONDS = 900
FULL_RUN_SECONDS = 3600
COPY_IGNORED = shutil.ignore_patterns(
    ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "dist", "build"
)


@pytest.fixture(scope="module")
def uv() -> str:
    found = shutil.which("uv")
    if found is None:
        pytest.skip("uv is not on PATH; verify_dist.sh builds and installs with it")
    source = Path(importlib.util.find_spec("fleet_testkit").origin).parents[1]
    if source != PACKAGE / "src":
        pytest.skip("fleet_testkit is not imported from this source checkout")
    return found


def _build(uv: str, project: Path, dist: Path) -> Path:
    done = spawn.run(
        [uv, "build", "--quiet", "--out-dir", str(dist), str(project)],
        timeout=BUILD_SECONDS,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return dist


@pytest.fixture(scope="module")
def built(uv: str, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build(uv, PACKAGE, tmp_path_factory.mktemp("built") / "dist")


def _verify(dist: Path | None, timeout: float = CHECK_SECONDS):
    argv = [str(SCRIPT)] if dist is None else [str(SCRIPT), str(dist)]
    return spawn.run(argv, timeout=timeout, cwd=PACKAGE)


def _with_sdist_file(built: Path, target: Path, name: str, text: str) -> Path:
    (sdist,) = built.glob("*.tar.gz")
    (wheel,) = built.glob("*.whl")
    target.mkdir()
    shutil.copy2(wheel, target / wheel.name)
    top = sdist.name.removesuffix(".tar.gz")
    with (
        tarfile.open(sdist) as source,
        tarfile.open(target / sdist.name, "w:gz") as out,
    ):
        for member in source.getmembers():
            out.addfile(member, source.extractfile(member) if member.isfile() else None)
        data = text.encode("utf-8")
        info = tarfile.TarInfo(f"{top}/{name}")
        info.size = len(data)
        out.addfile(info, io.BytesIO(data))
    return target


def _project_version() -> str:
    project = tomllib.loads((PACKAGE / "pyproject.toml").read_text(encoding="utf-8"))
    return project["project"]["version"]


@pytest.mark.slow
def test_given_the_real_package_when_verify_dist_runs_then_every_check_passes(
    uv: str,
) -> None:
    done = _verify(None, timeout=FULL_RUN_SECONDS)

    assert done.returncode == 0, (done.stdout + done.stderr)[-4000:]
    assert "verify_dist: PASS" in done.stdout
    assert f"installed fleet_testkit {_project_version()}" in done.stdout
    assert done.stdout.count("removed it") == 2, done.stdout


def test_given_an_sdist_with_a_private_line_when_verified_then_the_file_and_line_are_named(
    built: Path, tmp_path: Path
) -> None:
    planted = "measured on " + "ai" + "h-ec2-2\n"
    dist = _with_sdist_file(built, tmp_path / "dist", "tests/planted.py", planted)

    done = _verify(dist)

    assert done.returncode == 1, done.stdout + done.stderr
    assert "holds private content" in done.stderr
    assert "tests/planted.py:1: session-name" in done.stderr
    assert "verify_dist: PASS" not in done.stdout


def test_given_an_sdist_with_a_file_outside_the_allowlist_when_verified_then_it_is_named(
    built: Path, tmp_path: Path
) -> None:
    dist = _with_sdist_file(built, tmp_path / "dist", "notes/private.txt", "x\n")

    done = _verify(dist)

    assert done.returncode == 1, done.stdout + done.stderr
    assert "notes/private.txt" in done.stderr
    assert "verify_dist: PASS" not in done.stdout


def test_given_a_wheel_missing_a_runtime_dependency_the_code_imports_when_verified_then_it_fails(
    uv: str, tmp_path: Path
) -> None:
    project = tmp_path / "package"
    shutil.copytree(PACKAGE, project, ignore=COPY_IGNORED)
    pyproject = project / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    assert '    "pytest>=7.0",\n' in text
    pyproject.write_text(text.replace('    "pytest>=7.0",\n', ""), encoding="utf-8")
    dist = _build(uv, project, tmp_path / "dist")

    done = _verify(dist)

    assert done.returncode == 1, done.stdout + done.stderr
    assert "does not import every module" in done.stderr
    assert "No module named 'pytest'" in done.stderr
