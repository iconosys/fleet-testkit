import os
import shlex
import shutil

import pytest

AGENT_WORKTREE_TABLE = '[tool.fleet-testkit]\nagent_worktree_dir = "linked/wt"\n'


def test_disabled_testkit_registers_fixtures_and_fails_checkout_setup(nested):
    nested.ini(testkit_enabled="false")
    nested.write("test_checkout.py", "def test_checkout(dual_checkout):\n    pass\n")
    listed = nested.run("--fixtures")
    assert listed.returncode == 0, listed.output
    for name in ("checkout_layout", "dual_checkout", "assert_context_invariant"):
        assert f"{name} --" in listed.stdout
    executed = nested.run()
    assert executed.returncode == 1, executed.output
    assert executed.stdout.count("ERROR at setup of test_checkout[") == 2
    assert "requires testkit_enabled=true" in executed.stdout
    assert "skipped" not in executed.stdout


def test_blind_venv_lookup_diverges(assert_context_invariant, checkout_layout):
    layout = checkout_layout()
    venv = layout.repo / ".venv"
    venv.mkdir()
    command = [
        "sh",
        "-ec",
        'venv="$(git rev-parse --show-toplevel)/.venv"; '
        'if test -d "$venv"; then printf "%s\\n" "$venv"; '
        'else printf "%s\\n" "ambient venv"; fi',
    ]
    with pytest.raises(AssertionError, match="ambient venv") as exc:
        assert_context_invariant(command, layout=layout)
    assert "<CHECKOUT>/.venv" in str(exc.value)


def test_git_failure_in_worktree_creation_is_reported_by_fixture(nested):
    real_git = shlex.quote(shutil.which("git"))
    fake_git = nested.write(
        "git",
        "#!/bin/sh\n"
        'if [ "$1" = worktree ] && [ "$2" = add ]; then\n'
        f"    exec {real_git} worktree add --detach /dev/null/wt HEAD\n"
        "fi\n"
        f'exec {real_git} "$@"\n',
    )
    fake_git.chmod(0o755)
    nested.write("pyproject.toml", AGENT_WORKTREE_TABLE)
    nested.write("test_checkout.py", "def test_checkout(dual_checkout):\n    pass\n")
    result = nested.run(env=nested.env(PATH=f"{fake_git.parent}:{os.environ['PATH']}"))
    assert result.returncode == 1, result.output
    assert "ERROR at setup of test_checkout[linked]" in result.stdout
    assert "fatal:" in result.stdout
    assert "/dev/null/wt" in result.stdout
    assert "skipped" not in result.stdout


def test_given_no_agent_worktree_dir_when_a_test_asks_for_a_checkout_then_it_is_skipped_naming_the_key(
    nested,
):
    nested.write("test_checkout.py", "def test_checkout(dual_checkout):\n    pass\n")
    result = nested.run("-rs")
    assert result.returncode == 0, result.output
    assert "2 skipped" in result.stdout, result.output
    assert "agent_worktree_dir" in result.stdout, result.output


def test_given_an_agent_worktree_dir_when_the_layout_is_built_then_the_worktree_is_there(
    nested,
):
    nested.write("pyproject.toml", AGENT_WORKTREE_TABLE)
    nested.write(
        "test_checkout.py",
        "def test_checkout(checkout_layout):\n"
        "    layout = checkout_layout()\n"
        "    assert layout.worktree == layout.repo / 'linked' / 'wt'\n"
        "    assert (layout.worktree / '.git').is_file()\n",
    )
    result = nested.run()
    assert result.returncode == 0, result.output
    assert "1 passed" in result.stdout, result.output
