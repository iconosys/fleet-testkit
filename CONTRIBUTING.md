# Contributing

Thanks for your interest. fleet-testkit has one maintainer, so small, focused changes
with a test are the easiest to review.

## Before you start

Open an issue first for anything larger than a bug fix, so we can agree on the
approach before you write it. For a security problem, follow [SECURITY.md](SECURITY.md)
instead of opening an issue.

## Set up

You need [uv](https://docs.astral.sh/uv/) and git.

```sh
uv sync --group dev
```

## Check your change

Run the same checks CI runs:

```sh
uv run --group dev ruff check .
uv run --group dev ruff format --check .
uv run --group dev python tests/_repository_check.py
uv run --group dev pytest
scripts/verify_dist.sh
```

Many tests start a nested pytest run and kill it on purpose, so the suite takes a few
minutes. It cleans up every process it starts.

## Tests

- Test the behaviour a user relies on, through a fixture, `fleet_testkit.spawn` or a
  nested pytest run.
- Name a test `test_given_<state>_when_<action>_then_<result>`.
- A bug fix comes with a test that fails before the fix.
- A guard comes with a negative control that shows it failing when it is switched off.
- The lint baseline `.fleet-testkit-baseline.txt` only shrinks; fix a new finding
  instead of adding a line.

## Pull requests

- Keep one change per pull request, and describe what it changes and how you
  checked it.
- Add a line under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for any change
  a user would notice.
- The private-content scan (`tests/test_private_content.py`) must pass: no personal
  home paths, private tracker ids or internal references in any file.

By contributing you agree that your contribution is licensed under the
[Apache License 2.0](LICENSE).
