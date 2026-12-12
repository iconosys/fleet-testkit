"""Scratch Git checkouts for tests that must behave the same in both contexts."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import count
from pathlib import Path, PurePath
from subprocess import CompletedProcess
from typing import TypeVar

import pytest

from . import settings, spawn

T = TypeVar("T")


@dataclass(frozen=True)
class CheckoutLayout:
    projects: Path
    repo: Path
    worktree: Path
    other: Path


def _without_git_env(env: Mapping[str, str]) -> dict[str, str]:
    return {key: value for key, value in env.items() if not key.startswith("GIT_")}


@dataclass(frozen=True)
class CheckoutContext:
    layout: CheckoutLayout
    cwd: Path

    def run(
        self,
        argv: Sequence[str | os.PathLike[str]],
        *,
        env: Mapping[str, str] | None = None,
        timeout: float = 60,
        check: bool = False,
    ) -> CompletedProcess[str]:
        """Run an owned command, with ambient Git variables removed by default."""
        return spawn.run(
            argv,
            cwd=self.cwd,
            env=_without_git_env(os.environ) if env is None else dict(env),
            timeout=timeout,
            check=check,
        )

    def call(self, fn: Callable[[], T]) -> T:
        """Run a no-argument callable in this checkout and restore the caller's cwd."""
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(self.cwd)
            return fn()


def _git(cwd: Path, *args: str | Path) -> None:
    env = _without_git_env(os.environ)
    env.update(
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="Checkout fixture",
        GIT_AUTHOR_EMAIL="checkout@example.invalid",
        GIT_COMMITTER_NAME="Checkout fixture",
        GIT_COMMITTER_EMAIL="checkout@example.invalid",
    )
    result = spawn.run(["git", *args], cwd=cwd, env=env, timeout=60)
    if result.returncode:
        pytest.fail(
            f"git {' '.join(map(str, args))} in {cwd}: {result.stderr.strip()}",
            pytrace=False,
        )


def _init(path: Path) -> None:
    _git(path.parent, "init", "-qb", "main", path)
    _git(path, "commit", "-qm", "Initial checkout", "--allow-empty")


@pytest.fixture
def checkout_layout(tmp_path, pytestconfig):
    """Build a fresh primary, nested linked worktree and sibling inside test scratch."""
    if not pytestconfig.getini("testkit_enabled"):
        pytest.fail(
            "Checkout setup requires testkit_enabled=true for owned Git commands",
            pytrace=False,
        )
    agent_dir = settings.for_config(pytestconfig).agent_worktree_dir
    if agent_dir is None:
        pytest.skip(
            "the linked-worktree layout needs [tool.fleet-testkit] agent_worktree_dir"
        )

    layouts = count()

    def build(
        *, submodule: bool = False, separate_git_dir: bool = False
    ) -> CheckoutLayout:
        projects = (tmp_path / f"layout-{next(layouts)}" / "projects").resolve()
        projects.mkdir(parents=True)
        repo = projects / "repo"
        other = projects / "other"
        worktree = repo / agent_dir
        _init(other)
        if separate_git_dir:
            _git(
                projects,
                "clone",
                "-q",
                "--separate-git-dir",
                projects / "repo.git",
                other,
                repo,
            )
        else:
            _init(repo)
        if submodule:
            _git(
                repo,
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "add",
                "-q",
                other,
                "submodule",
            )
            _git(repo, "commit", "-q", "--amend", "--no-edit")
        _git(repo, "worktree", "add", "-q", "--detach", worktree, "HEAD")
        if submodule:
            _git(
                worktree,
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "update",
                "--init",
                "-q",
            )
        return CheckoutLayout(projects, repo, worktree, other)

    return build


@pytest.fixture(params=["main", "linked"])
def dual_checkout(request, checkout_layout):
    """Run the requesting test once in each checkout context."""
    layout = checkout_layout()
    cwd = layout.repo if request.param == "main" else layout.worktree
    return CheckoutContext(layout, cwd)


def _normalized(result, cwd: Path):
    if isinstance(result, CompletedProcess):
        return (
            result.returncode,
            _normalized(result.stdout, cwd),
            _normalized(result.stderr, cwd),
        )
    if isinstance(result, (str, PurePath)):
        return re.sub(rf"{re.escape(str(cwd))}(?![\w.-])", "<CHECKOUT>", str(result))
    return result


@pytest.fixture
def assert_context_invariant(checkout_layout):
    """Compare a callable result or command exit status and output from both checkouts."""

    def compare(fn_or_argv, *, layout: CheckoutLayout | None = None) -> None:
        layout = checkout_layout() if layout is None else layout
        results = []
        for cwd in (layout.repo, layout.worktree):
            context = CheckoutContext(layout, cwd)
            result = (
                context.call(fn_or_argv)
                if callable(fn_or_argv)
                else context.run(fn_or_argv)
            )
            results.append(_normalized(result, cwd))
        main, linked = results
        if main != linked:
            raise AssertionError(
                f"Checkout results differ: main={main!r}, linked={linked!r}"
            )

    return compare
