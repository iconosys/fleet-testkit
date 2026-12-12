"""The SIGKILL backstop for linked worktrees a killed test run left registered.

THE GOVERNING PROPERTY. Every assertion here reads ``git worktree list``, never the filesystem.
"The directory is gone" and "the registration is gone" are different claims, and only the second
one is the defect: a registration whose directory has ALREADY disappeared is what ``git worktree
prune`` handles, so a test that proved only that would pass against the unfixed code. Each case
below therefore asserts that the scratch directory still EXISTS at the moment the sweep runs.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from fleet_testkit import identity, settings, temproot, worktree_registrations
from fleet_testkit import spawn


def _git(repo: Path, *args: str) -> str:
    result = spawn.run(
        ["git", "-C", str(repo), *args],
        check=True,
    )
    return result.stdout


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.email", "test@example.invalid")
    _git(path, "config", "user.name", "Test")
    (path / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(path, "add", "seed.txt")
    _git(path, "commit", "-qm", "seed")
    return path


def _registered_paths(repo: Path) -> set[str]:
    return {
        line.removeprefix("worktree ")
        for line in _git(repo, "worktree", "list", "--porcelain").splitlines()
        if line.startswith("worktree ")
    }


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return _init_repo(tmp_path / "repo")


@pytest.fixture
def fixture_root(tmp_path: Path) -> Path:
    root = tmp_path / settings.DEFAULT_MANAGED_FAMILY / "run-abandoned"
    root.mkdir(parents=True)
    return root


def _add_scratch(repo: Path, fixture_root: Path, name: str = "scratch") -> Path:
    scratch = fixture_root / "pytest" / "test_something0" / name
    _git(repo, "worktree", "add", "--detach", "-q", str(scratch), "HEAD")
    assert scratch.is_dir()
    assert str(scratch) in _registered_paths(repo)
    return scratch


class TestDeregisterUnderKeysOnThePath:
    def test_given_a_registration_whose_directory_still_exists_when_swept_then_it_is_deregistered(
        self, repo: Path, fixture_root: Path
    ) -> None:
        """The case ``git worktree prune`` misses, and the whole reason a backstop is needed."""
        scratch = _add_scratch(repo, fixture_root)
        _git(repo, "worktree", "prune")
        assert str(scratch) in _registered_paths(repo), (
            "positive control: prune must NOT clear this, or the test proves nothing"
        )

        deregistered = worktree_registrations.deregister_under(repo, fixture_root)

        assert deregistered == [scratch]
        assert str(scratch) not in _registered_paths(repo)
        assert scratch.is_dir(), (
            "the sweep deregisters; the tree's owner disposes of the tree"
        )

    def test_given_a_registration_outside_the_fixture_root_when_swept_then_it_survives(
        self, repo: Path, fixture_root: Path, tmp_path: Path
    ) -> None:
        """The sweep is allowlisted by path. A worktree elsewhere is somebody's real work."""
        elsewhere = tmp_path / "elsewhere"
        _git(repo, "worktree", "add", "--detach", "-q", str(elsewhere), "HEAD")
        inside = _add_scratch(repo, fixture_root)

        worktree_registrations.deregister_under(repo, fixture_root)

        registered = _registered_paths(repo)
        assert str(elsewhere) in registered
        assert str(inside) not in registered

    def test_given_a_registration_whose_directory_is_gone_when_swept_then_it_is_deregistered(
        self, repo: Path, fixture_root: Path
    ) -> None:
        """A tree-walking sweep cannot see this one, which is why the repo is the input."""
        scratch = _add_scratch(repo, fixture_root)
        shutil.rmtree(scratch)

        assert worktree_registrations.deregister_under(repo, fixture_root) == [scratch]
        assert str(scratch) not in _registered_paths(repo)


class TestCommonDirResolution:
    def test_given_a_linked_worktree_as_the_repo_when_swept_then_registrations_are_found(
        self, repo: Path, fixture_root: Path, tmp_path: Path
    ) -> None:
        """Tests normally run FROM a worktree in this fleet, where ``.git`` is a file.

        A resolver that only handled a ``.git`` directory would find nothing at all here and
        report a clean sweep, which is the failure mode that reads as success.
        """
        linked = tmp_path / "linked"
        _git(repo, "worktree", "add", "--detach", "-q", str(linked), "HEAD")
        assert (linked / ".git").is_file()
        scratch = _add_scratch(repo, fixture_root)

        assert worktree_registrations.git_common_dir(linked) == repo / ".git"
        assert worktree_registrations.deregister_under(linked, fixture_root) == [
            scratch
        ]
        assert str(scratch) not in _registered_paths(repo)


class TestSessionHooks:
    def test_given_a_finished_session_when_it_finishes_then_its_registrations_are_dropped_first(
        self, repo: Path, tmp_path: Path
    ) -> None:
        """Removing the wrapper tree first would ORPHAN the registration, not clear it."""
        wrapper = tmp_path / settings.DEFAULT_MANAGED_FAMILY / "run-own"
        wrapper.mkdir(parents=True)
        temproot._write_owner(wrapper / "owner.json", temproot._owner_record("repo"))
        scratch = _add_scratch(repo, wrapper)
        config = SimpleNamespace(rootpath=repo)
        setattr(config, temproot._WRAPPER_ATTR, wrapper)
        session = SimpleNamespace(config=config, exitstatus=0)

        hook = temproot.pytest_sessionfinish(session, 0)
        next(hook)
        with pytest.raises(StopIteration):
            next(hook)

        assert not wrapper.exists()
        assert str(scratch) not in _registered_paths(repo)

    def test_given_a_dead_sibling_run_when_a_session_starts_then_its_registrations_are_swept(
        self, repo: Path, tmp_path: Path, monkeypatch
    ) -> None:
        """The SIGKILL arm: no trap ran, the directory survives, a later session collects it."""
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        abandoned = tmp_path / settings.DEFAULT_MANAGED_FAMILY / "run-killed"
        abandoned.mkdir(parents=True)
        record = temproot._owner_record("repo")
        record["pid"] = 999_999_999  # No such process, so liveness resolves DEAD.
        temproot._write_owner(abandoned / "owner.json", record)
        scratch = _add_scratch(repo, abandoned)
        config = SimpleNamespace(rootpath=repo, option=SimpleNamespace(basetemp=None))

        temproot.pytest_configure(config)

        assert scratch.is_dir(), "prune's case must not be what made this pass"
        assert str(scratch) not in _registered_paths(repo)

    def test_given_a_live_sibling_run_when_a_session_starts_then_its_registrations_survive(
        self, repo: Path, tmp_path: Path, monkeypatch
    ) -> None:
        """A running peer's scratch worktree is in use. Sweeping it would break that run."""
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        live = tmp_path / settings.DEFAULT_MANAGED_FAMILY / "run-live"
        live.mkdir(parents=True)
        temproot._write_owner(live / "owner.json", temproot._owner_record("repo"))
        assert temproot._run_root_is_dead(live) is False
        scratch = _add_scratch(repo, live)
        config = SimpleNamespace(rootpath=repo, option=SimpleNamespace(basetemp=None))

        temproot.pytest_configure(config)

        assert str(scratch) in _registered_paths(repo)

    def test_given_a_run_root_without_an_owner_record_when_asked_then_it_is_not_called_dead(
        self, tmp_path: Path
    ) -> None:
        """The legacy predicate is unsatisfiable, so this abstains instead of reusing it."""
        legacy = tmp_path / "run-legacy"
        legacy.mkdir()

        assert temproot._run_root_is_dead(legacy) is False

    def test_given_a_record_whose_boot_predates_this_one_when_asked_then_it_is_dead(
        self, tmp_path: Path
    ) -> None:
        """A reboot decides liveness without touching the process table at all."""
        if identity.boot_id() == "unknown":
            pytest.skip(
                "no boot identity on this platform, so the reboot arm is unreachable"
            )
        rebooted = tmp_path / "run-rebooted"
        rebooted.mkdir()
        record = temproot._owner_record("repo")
        record["boot_token"] = "a-boot-id-from-before-this-one"
        temproot._write_owner(rebooted / "owner.json", record)

        assert identity.boot_id() != record["boot_token"]
        assert temproot._run_root_is_dead(rebooted) is True

    def test_given_an_owner_record_withholding_its_pid_when_asked_then_it_is_not_called_dead(
        self, tmp_path: Path
    ) -> None:
        """No process reference is UNKNOWN, and UNKNOWN is never a licence to act."""
        anonymous = tmp_path / "run-anonymous"
        anonymous.mkdir()
        record = temproot._owner_record("repo")
        record["pid"] = None
        record["start_token"] = None
        temproot._write_owner(anonymous / "owner.json", record)
        assert json.loads((anonymous / "owner.json").read_text())["pid"] is None

        assert temproot._run_root_is_dead(anonymous) is False
