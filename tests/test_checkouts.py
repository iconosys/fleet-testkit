from pathlib import Path

import pytest

from fleet_testkit import settings, spawn


def current_checkout() -> Path:
    cdup = spawn.run(
        ["git", "rev-parse", "--show-cdup"], cwd=Path.cwd(), check=True, timeout=60
    )
    return (Path.cwd() / cdup.stdout.strip()).resolve()


def main_checkout() -> Path:
    listing = spawn.run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=Path.cwd(),
        check=True,
        timeout=60,
    )
    return Path(listing.stdout.splitlines()[0].removeprefix("worktree "))


def test_dual_checkout_runs_from_the_named_git_checkout(dual_checkout, request):
    layout = dual_checkout.layout
    name = request.node.callspec.id
    expected = {
        "main": layout.projects / "repo",
        "linked": layout.projects
        / "repo"
        / settings.for_config(request.config).agent_worktree_dir,
    }[name]
    assert dual_checkout.cwd == expected
    before = Path.cwd()
    assert dual_checkout.call(Path.cwd) == expected
    assert Path.cwd() == before
    top = dual_checkout.run(["git", "rev-parse", "--show-toplevel"], check=True)
    assert Path(top.stdout.strip()) == expected
    assert (expected / ".git").is_file() == (name == "linked")
    assert layout.other == layout.projects / "other"
    assert (layout.other / ".git").is_dir()


def test_invariant_normalizes_only_the_invoking_checkout(
    assert_context_invariant, checkout_layout
):
    layout = checkout_layout()
    assert_context_invariant(current_checkout, layout=layout)
    with pytest.raises(AssertionError, match="main.*linked|linked.*main") as exc:
        assert_context_invariant(main_checkout, layout=layout)
    assert str(layout.repo) in str(exc.value)
    assert "<CHECKOUT>" in str(exc.value)


def test_layout_can_add_a_real_submodule_and_separate_git_dir(
    checkout_layout, managed_run
):
    layout = checkout_layout(submodule=True, separate_git_dir=True)
    for checkout in (layout.repo, layout.worktree):
        submodule = checkout / "submodule"
        top = managed_run(
            ["git", "rev-parse", "--show-toplevel"], cwd=submodule, check=True
        )
        assert Path(top.stdout.strip()) == submodule
        common = managed_run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=checkout,
            check=True,
        )
        assert Path(common.stdout.strip()) == layout.projects / "repo.git"
