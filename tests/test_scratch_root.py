"""Regression coverage for the configurable pytest scratch root.

The defect these pin: the scratch root was ``tempfile.gettempdir()`` with no knob, so on a
machine whose ``/tmp`` shares a filesystem with ``/`` every run root was charged to the
smallest volume on the box. The second, subtler half is the one the uv cache already
demonstrated next door -- a relocation whose collectors follow the pointer while its residue
stays behind makes that residue permanently invisible -- so the union behaviour is pinned
here as a behaviour, not left to the reader of :mod:`fleet_testkit.scratch`.
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from fleet_testkit_nested_helpers import NestedRunner
import pytest

from fleet_testkit import scratch, settings, temproot


def _config(root: Path, *, basetemp: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(rootpath=root, option=SimpleNamespace(basetemp=basetemp))


class TestResolutionLadder:
    def test_given_nothing_configured_when_the_root_resolves_then_it_is_the_platform_temp_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(scratch.ENV_ROOT, raising=False)
        monkeypatch.setenv(scratch.ENV_CONFIG_DIR, str(tmp_path / "empty-config"))
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "plat"))

        assert scratch.configured_root() is None
        assert scratch.scratch_root() == tmp_path / "plat"

    def test_given_a_config_file_when_the_root_resolves_then_the_file_decides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(scratch.ENV_ROOT, raising=False)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / scratch.CONFIG_FILENAME).write_text(
            f"{tmp_path / 'big-volume'}\n", encoding="utf-8"
        )
        monkeypatch.setenv(scratch.ENV_CONFIG_DIR, str(config_dir))

        assert scratch.scratch_root() == tmp_path / "big-volume"

    def test_given_both_a_file_and_the_environment_when_the_root_resolves_then_the_environment_wins(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / scratch.CONFIG_FILENAME).write_text(
            str(tmp_path / "from-file"), encoding="utf-8"
        )
        monkeypatch.setenv(scratch.ENV_CONFIG_DIR, str(config_dir))
        monkeypatch.setenv(scratch.ENV_ROOT, str(tmp_path / "from-env"))

        assert scratch.scratch_root() == tmp_path / "from-env"

    def test_given_a_configured_root_when_it_does_not_exist_yet_then_it_is_created(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "deep" / "nested" / "scratch"
        monkeypatch.setenv(scratch.ENV_ROOT, str(target))

        assert scratch.scratch_root() == target
        assert target.is_dir()

    def test_given_a_relative_configured_root_when_the_root_resolves_then_it_warns_and_falls_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(scratch.ENV_ROOT, "relative/scratch")
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

        with pytest.warns(UserWarning, match="not an absolute path"):
            assert scratch.scratch_root() == tmp_path

    def test_given_an_unwritable_configured_root_when_the_root_resolves_then_it_warns_and_falls_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "locked"
        target.mkdir(mode=0o500)
        monkeypatch.setenv(scratch.ENV_ROOT, str(target))
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        if os.access(target, os.W_OK):
            pytest.skip("this user bypasses directory permissions")

        with pytest.warns(UserWarning, match="not writable"):
            assert scratch.scratch_root() == tmp_path


class TestOldLocationStaysVisible:
    """A relocation must not create residue the collector can no longer see."""

    def test_given_a_relocated_root_when_sweep_bases_resolve_then_the_platform_temp_dir_is_kept(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        platform = tmp_path / "plat"
        platform.mkdir()
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(platform))
        monkeypatch.setenv(scratch.ENV_ROOT, str(tmp_path / "relocated"))

        bases = scratch.scratch_roots()

        assert bases[0] == tmp_path / "relocated", "the configured root is swept first"
        assert platform in bases, (
            "dropping the platform temp dir from the sweep is the uv-cache defect: "
            "residue at the pre-relocation path would become permanently unreclaimable"
        )

    def test_given_nothing_configured_when_sweep_bases_resolve_then_only_the_platform_dir_is_listed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(scratch.ENV_ROOT, raising=False)
        monkeypatch.setenv(scratch.ENV_CONFIG_DIR, str(tmp_path / "empty-config"))
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

        assert scratch.scratch_roots() == [tmp_path]


class TestAllocationHonoursConfiguration:
    def test_given_a_configured_root_when_a_run_publishes_then_the_tree_lands_there(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        platform = tmp_path / "plat"
        platform.mkdir()
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(platform))
        relocated = tmp_path / "relocated"
        monkeypatch.setenv(scratch.ENV_ROOT, str(relocated))
        config = _config(tmp_path / "repo")
        config.rootpath.mkdir()

        temproot.pytest_configure(config)

        basetemp = temproot.managed_basetemp(config)
        assert basetemp is not None
        assert basetemp.is_relative_to(relocated / settings.DEFAULT_MANAGED_FAMILY)
        assert not (platform / settings.DEFAULT_MANAGED_FAMILY).exists()

    def test_given_a_dead_run_at_the_old_location_when_a_relocated_run_sweeps_then_it_is_reclaimed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        platform = tmp_path / "plat"
        stale = platform / settings.DEFAULT_MANAGED_FAMILY / "run-stale"
        stale.mkdir(parents=True)
        (stale / "owner.json").write_text(
            json.dumps(
                {
                    "schema": 2,
                    "host": os.uname().nodename,
                    # A recorded boot that is provably not the current one resolves DEAD
                    # without this test having to own a real process.
                    "pid": 999999,
                    "start_token": "0",
                    "boot_token": "00000000-0000-0000-0000-000000000000",
                    "created_at": time.time() - 86400,
                    "repo": "sample-repo",
                    "state": "finished_fail",
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(platform))
        monkeypatch.setenv(scratch.ENV_ROOT, str(tmp_path / "relocated"))
        config = _config(tmp_path / "repo")
        config.rootpath.mkdir()
        config.getini = lambda name: "0"

        temproot.pytest_configure(config)

        assert not stale.exists(), (
            "a relocated run must still reclaim dead roots at the pre-relocation base"
        )


class TestNestedRunsInheritTheRelocation:
    """A suite that launches pytest in a subprocess must not push scratch back onto `/`.

    MEASURED while proving this issue's own fix: three nested wrappers carrying
    ``"repo": "nested"`` were published straight into the platform temp directory -- the
    97 GB root volume -- by the one suite whose entire purpose is to keep scratch off it.
    The outer run honoured the configuration and its children did not, which is the shape
    that makes a relocation look like it worked while the bytes keep landing in the old
    place.
    """

    def test_given_the_nested_runner_when_it_builds_a_child_environment_then_scratch_is_inside_the_test_tree(
        self, tmp_path: Path
    ) -> None:
        runner = NestedRunner(tmp_path)

        child = runner.env()

        assert Path(child[scratch.ENV_ROOT]).is_relative_to(tmp_path), (
            "a nested run's scratch must live inside the outer run's tree, so it is reaped "
            "with it and lands on the filesystem the outer run was pointed at"
        )


class TestTheResolvedRootIsPrivateWhateverItsHistory:
    """The root's MODE is a post-condition of resolving it, not a wish at creation time.

    MEASURED on a Linux build host: eight test bodies in a consumer's suite failed on
    trunk with a path-trust `ValueError`, because
    the consumer's permission audit walks every component of a path it is asked to trust and
    refuses any that is group/other writable without the sticky bit. The configured root
    sat at 0775, non-sticky.

    Two separate reasons the old code let that through, and each arm below pins one:

    * `mkdir(mode=0o700, exist_ok=True)` applies the mode only when it CREATES. A
      pre-existing directory keeps whatever mode it had, and the only post-condition checked
      was `os.access(W_OK | X_OK)`, which passes on a 0775 directory we own.
    * `mkdir(mode=..., parents=True)` applies the mode to the LEAF ONLY. Missing parents get
      the default `0o777 & ~umask`, which is 0775 under this host's umask of 0002 -- so the
      creation path can plant the refusal in a PARENT while the leaf looks correct.

    The second arm is a latent case rather than the one that was failing: the parent happened
    to exist at 0755. It is pinned because a leaf-only fix would close the active
    failure and leave the creation path able to reproduce it one component up, with the same
    message and a worse hunt.
    """

    @staticmethod
    def _refused_components(leaf: Path, stop: Path) -> list[Path]:
        """Components from ``leaf`` up to and including ``stop`` a path proof would refuse.

        Mirrors a consumer's path-authority predicate rather than asserting a specific mode: the
        contract is "no component this function owns is group/other writable unless it is a
        sticky directory", which is what the consumer actually tests.
        """
        refused = []
        current = leaf
        while True:
            mode = stat.S_IMODE(current.lstat().st_mode)
            if mode & 0o022 and not (current.is_dir() and mode & stat.S_ISVTX):
                refused.append(current)
            if current == stop or current == current.parent:
                break
            current = current.parent
        return refused

    def test_given_a_pre_existing_group_writable_root_when_it_resolves_then_its_mode_is_repaired(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "adopted"
        target.mkdir()
        os.chmod(target, 0o775)
        # Positive control: the fixture is genuinely in the refused state before we resolve.
        # Without this the arm would pass on a host whose umask already produced 0700.
        assert stat.S_IMODE(target.lstat().st_mode) & 0o022, (
            "fixture did not take: the directory must be group/other writable for this arm "
            "to be testing anything"
        )
        monkeypatch.setenv(scratch.ENV_ROOT, str(target))

        assert scratch.scratch_root() == target

        assert self._refused_components(target, target) == [], (
            "resolving an EXISTING configured root must leave it private; a path proof that "
            "walks its components refuses a group-writable non-sticky directory, and "
            "mkdir(exist_ok=True) never revisits the mode"
        )

    def test_given_a_configured_root_whose_parents_are_created_then_no_created_component_is_group_writable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created_top = tmp_path / "deep"
        target = created_top / "nested" / "scratch"
        monkeypatch.setenv(scratch.ENV_ROOT, str(target))

        assert scratch.scratch_root() == target

        assert self._refused_components(target, created_top) == [], (
            "mkdir(parents=True) applies its mode to the leaf only, so the parents it "
            "creates inherit 0o777 & ~umask; a consumer that walks every component refuses "
            "on the parent while the leaf looks correct"
        )
