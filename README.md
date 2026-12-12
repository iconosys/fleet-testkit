# fleet-testkit

A pytest plugin that makes a test unable to leak a process it started, including
when the run is killed, times out, or a parallel worker dies. It also gives every
test a scratch home, keeps each run's temp tree under one managed root, and lints
test files for the smells that make suites slow, flaky or blind.

## Status

Alpha. The 0.x API may change between minor versions. The pytest fixtures, the
`fleet_testkit.spawn` functions, the `[tool.fleet-testkit]` keys and the two console
scripts are the parts meant to stay.

## Supported environments

- Linux and macOS. Process supervision needs POSIX process groups and Unix sockets.
- Python 3.11 or newer, with pytest 7 or newer.
- `pytest-xdist` is optional; the supervisor holds one lease per worker when it is used.

Windows can import the plugin and run tests that start no managed process; the
supervisor itself does not run there.

## Install

```sh
uv add --dev fleet-testkit
```

or `pip install fleet-testkit` into the environment that runs your tests. The plugin
registers itself through pytest's entry points.

## First task

Start a process from a test and let the kit own it:

```python
def test_uses_a_service(managed_spawn):
    handle = managed_spawn(["sh", "-c", "sleep 30"])
    assert handle.pid > 0
    handle.reap()
```

Run `pytest`. The supervisor, a separate process, is the payload's real parent, so the
`sleep` dies with its process group even when the worker dies or the run is killed. A test
that forgets the `reap()` still leaks nothing: teardown reaps the group and fails the test.
`examples/basic-project/` is a complete project that does this.


## Why

Measured on a development Mac, twice: 30 orphaned shell processes, then 80
from a single test with the oldest 24+ hours old, plus 40 more inside three
*deleted* worktrees at five days old. Every one had `ppid=1` — already reparented
to init, so a descendant-walk from the pytest worker could never have found them.

The defect is always the same shape: cleanup in a `try/finally` that signals a
bare pid. `finally` does not run under `SIGKILL`, a thread-method timeout, or a
dead xdist worker; and a bare-pid signal leaves a Bash payload's `sleep`
grandchildren running.

## How

| Layer | What it covers | Survives owner death? |
|---|---|---|
| `supervisor` | is the payload's real parent; learns of owner death from a closed socket | **yes** |
| `plugin` teardown + sweeper | every ordinary path; attribution and the loud failure | no |
| `policy` audit hook | stops an unowned process being created at all | n/a |
| `lint` (rules TK000 to TK018) | rejects the raw call and the other measured test smells at authoring time, at collection and at every stage that calls the CLI | n/a |

The supervisor runs in its own session, outside every pytest failure domain. The
lease is an open Unix socket, not a heartbeat: when the controller or a worker is
`SIGKILL`ed, the kernel closes the descriptor and the supervisor acts with no
cooperation from the dead process.

Spawn ordering is the point. The client has **no** process-creation primitive —
it asks the supervisor, which creates the session and registers the group before
the caller is told anything. "Spawn locally, then tell the supervisor" would
leave a window in which a kill produces an unowned process.

## Two rules that are not negotiable

**Reap first, then fail loudly.** The safety action is unconditional; the result
is conditional. Silent reaping turns a defect into an invisible garbage
collector, and failing before cleanup leaves the host contaminated.

**Never a pattern-wide kill.** `pkill -f` matches other people's processes — a
developer's real server, another suite's fixture. The project this kit came from shipped such
a sweep once and it killed the developer's own live Codex session. Ownership is
proved by a registered process-group id, and a test asserts no `pkill`/`killall`/
`pgrep` exists anywhere in this package.

## Usage

```python
def test_uses_a_service(managed_spawn):
    handle = managed_spawn(["bash", "-c", "my-server"])
    ...
    # teardown reaps the group automatically; nothing to remember


def test_runs_a_command():
    from fleet_testkit import spawn

    result = spawn.run(["bash", "-c", "echo hi"], timeout=10)
```

Unlike `subprocess.run(timeout=...)`, which kills only its direct child, a
timeout here reaps the whole group.

A fixed `timeout` cannot tell a slow host from a hang. For a payload whose run
time scales with host load, such as a shell script that starts many short
commands, pass `stall_timeout` as well and keep `timeout` as a generous ceiling:

```python
spawn.run(["bash", "script.sh"], timeout=900, stall_timeout=120)
```

The group is then reaped, with `spawn.ManagedStall` (a `ManagedTimeout`), only
once it goes `stall_timeout` seconds without starting a new process or writing
new output. Where the process table cannot be read, only output counts.

On macOS a managed spawn refuses a binary inside an installed app (one directly
under `/Applications`, `/System/Applications` or `~/Applications`) with
`spawn.InstalledAppLaunchRefused`. Every such launch, headless or not, leaves a
tile in the Dock's recent applications when it quits. A test that
needs the real app skips unless `spawn.installed_app_launch_allowed()`, and a run
that must reach it sets `FLEET_TESTKIT_ALLOW_INSTALLED_APP_LAUNCH=1`. A bundle a
test builds in its own scratch tree is not refused.

## Every test gets a scratch home

The autouse `scratch_home` fixture points `HOME` (and `USERPROFILE` on Windows) at
a fresh directory for each test, and returns it. A test that reads `~/.config`
therefore sees an empty home on a developer's machine and on a runner whose
`HOME` is `/nonexistent` alike, and a child process inherits the same scratch
home. A test that wants a home of its own still sets `HOME` itself. A value a
module computes from `Path.home()` at import time is taken before any fixture
runs, so it still names the inherited home. A guard that must name the real home
to protect it imports `fleet_testkit.fixtures.INHERITED_HOME`, the home the run
started with, rather than calling `Path.home()`.

The home follows pytest's `tmp_path_retention_policy` the way `tmp_path` does:
under `failed`, a test whose setup and call passed has its home removed at
teardown, so a red run keeps only the failing tests' homes instead of one per
test. Under `all` (pytest's default) every home stays until the run root goes.

A test whose subject is the installed host itself keeps the inherited home by
carrying a marker the `testkit_real_home_markers` ini option names:

```toml
[tool.pytest.ini_options]
testkit_real_home_markers = ["real_home"]
```

`isolated_home`, the fix TK009 names, is the opt-in widening: a fresh home with
`XDG_CONFIG_HOME`, `XDG_CACHE_HOME`, `XDG_DATA_HOME`, `XDG_STATE_HOME` and
`XDG_RUNTIME_DIR` moved under it. It is not autouse because a suite may pin an
XDG directory on purpose.

```python
def test_reads_config(isolated_home):
    (isolated_home / ".config" / "app").mkdir()
```

## Dead run roots are swept across session temp dirs

Each controller run publishes its scratch under `<temp dir>/<managed_family>/run-<token>`
and, at configure time, removes the run roots whose owner record proves the run dead, keeping
the newest `testkit_scratch_retention_runs` (default 3) across every family it sweeps for diagnosis. A run sweeps its own temp
dir. Where each session gets its own `TMPDIR`, name that directory's prefix so a run also sweeps
the families of the other sessions' temp dirs and of the bare temp dir beside them; each root is
still judged by its own owner record, so a live run's root is never touched:

```toml
[tool.pytest.ini_options]
testkit_scratch_session_prefixes = ["ci-session-"]
```

## Configuration

A setting only the pytest plugin reads is a pytest ini key (the `testkit_*` keys in
`[tool.pytest.ini_options]` or `pytest.ini`). A setting anything else reads (the supervisor,
the lint and acknowledge CLIs, the temp-root allocator) lives in the `[tool.fleet-testkit]`
table of the consumer's `pyproject.toml`. The table takes the distribution's hyphenated name;
the import name `fleet_testkit` is not a table name, and `[tool.fleet_testkit]` is refused
with a message naming the right one. An unknown key or a value of the wrong type stops the
session at configure time, naming the key, before any test runs.

```toml
[tool.fleet-testkit]
managed_family = "fleet-testkit-runs"        # default; the run-root directory name
baseline_file = ".fleet-testkit-baseline.txt" # default; relative to the table's directory
session_id_env = "MY_SESSION_VARIABLE"       # default none: no session recorded
agent_worktree_dir = ".worktrees/linked"     # default none: checkout_layout tests skip
worktree_sweeper_argv = ["{python}", "tools/sweep_worktrees.py"]  # default none: no sweep

[tool.fleet-testkit.lint]
doc_consumers_file = "doc-consumers.toml"        # default none: no [[doc_consumers]] rows

[tool.fleet-testkit.hooks]
supervisor_protect = "my_package.scope:protect"
supervisor_protect_when_env = "MY_BATCH_VARIABLE"
```

The table is found from pytest's rootdir by walking up to the repository top: the first
directory whose `pyproject.toml` carries it wins, else the first holding the default baseline
file, else the rootdir. A package-scoped run inside a larger repository therefore uses that
repository's table and baseline.

`agent_worktree_dir` is where the `checkout_layout`, `dual_checkout` and
`assert_context_invariant` fixtures put the linked worktree of their scratch repository,
relative to that repository's root. A test that asks for one of them skips when it is unset.

`worktree_sweeper_argv` names the consumer's own fixture-worktree sweeper. When a run ends, for
any reason including `SIGKILL`, the supervisor runs it from the table's directory with
`--repo <rootdir>` and one `--temp-root <dir>` per scratch root appended; an element that is
exactly `{python}` becomes the interpreter running the tests. The sweeper prints one JSON object
(`repo`, `temp_roots`, `candidates`, `swept`, `pruned`, `live`, `unknown`, `git_prune` and a
`details` list of `{outcome, worktree, why}`) and exits 0. Every outcome, including a sweeper
that cannot be launched or exits non-zero, becomes one `worktree_sweep` ledger record; nothing
it does can raise into the supervisor's exit.

`supervisor_protect` names a `module:function` the supervisor calls with the value of
`supervisor_protect_when_env`, before it binds its socket, when that variable is set. The plugin
passes both on the supervisor's argv; the supervisor never reads `pyproject.toml`, and with no
hook configured it imports nothing outside this package, the standard library and its declared
dependencies. A hook that cannot be imported or is not callable makes the supervisor exit
non-zero naming the hook string, so the run stops before any test.

## Enforcement

```toml
[tool.pytest.ini_options]
addopts = "-p fleet_testkit"
required_plugins = ["fleet-testkit>=0.6"]
testkit_spawn_policy = "warn"   # -> "enforce" once raw call sites are converted
testkit_lint = "enforce"        # off | warn | enforce (default off)
```

Use `-p fleet_testkit` — the entry-point **name**, not the module path. pytest
resolves `-p` through entry points first, so this registers under the same name
autoload would use and cannot double-register.

`required_plugins` makes a missing or too-old package a startup error before
initial conftests, and explicit `-p` survives `PYTEST_DISABLE_PLUGIN_AUTOLOAD`.

## Failure reports carry no secret values

pytest's long traceback prints each frame's arguments, so a test that hands its
environment to `fleet_testkit.run` prints that environment when the call fails.
The plugin scrubs every test report before a reporter, the JUnit writer or an
xdist worker reads it (`report_redaction.py`). The value of an
upper-case variable whose name contains `KEY`, `TOKEN`, `SECRET`, `PASSWORD`,
`PASSWD`, `CREDENTIAL`, `AUTH` or `COOKIE` becomes `[redacted]` when it sits in
`os.environ` or in a mapping a failing frame holds. The name and the failure stay
readable. Lower-case keys are a test's own data and are left alone.

## Test-authoring lint

`fleet_testkit.lint` holds one rule registry; every enforcement point calls it, so they cannot
disagree.

| Rule | Fires on | Fix it names |
|---|---|---|
| TK000 | `# fleet-testkit: allow` with no reason | write the reason |
| TK001 | `time.sleep` in a test or fixture | a deadline-bounded poll, a fake clock, or `@pytest.mark.slow(reason=...)` |
| TK002 | an interpreter subprocess running a repo script, `-c` or `-m` | import the script and call it in process |
| TK003 | a nested pytest run in a subprocess | `pytester` |
| TK004 | a helper or fixture that runs `git init` | `checkout_layout` or a shared repository fixture |
| TK005 | a helper that scrubs `GIT_*` variables | the root scrub or `checkout_layout` |
| TK006 | a test with no check of any kind | an assertion on the behaviour |
| TK007 | a read of a repo `.md` file that does not drive and assert a `[[doc_consumers]]` entry point | a pre-commit doc validator, cog, or the registered consumer |
| TK008 | a file read, walk, subprocess or script load at module level | a module- or session-scoped fixture |
| TK009 | a home-directory read with no home redirect in the module | `isolated_home` |
| TK010 | raw process creation (logic in `astgate.py`) | `managed_spawn`, `managed_run`, `fleet_testkit.spawn` |
| TK011 | an absence-named test reaching ambient state (logic in `astgate.py`) | `monkeypatch.setenv` or `env=` |
| TK012 | a repo enumeration asserted per result | a pre-commit hook plus one negative-control test |
| TK013 | more than `case_cap` cases for one function without `@pytest.mark.exhaustive` | one case per partition |
| TK014 | a string's absence asserted across the tree or more than five files | a content-lint hook with an `expires` date |
| TK015 | a module constant asserted equal to a tree-derived set | a generator script with a `--check` mode |
| TK016 | per-file `REPO_ROOT = Path(__file__)...`, `sys.path.insert`, `spec_from_file_location` | a shared `repo_root` fixture and script loader |
| TK017 | a test that calls only builtins, takes no fixture and asserts literals | a subject, or deletion |
| TK018 | an elapsed wall-clock assertion, or a literal timeout below `min_literal_timeout_s` | a deadline-bounded poll with the configured deadline |

A reviewed line carries `# fleet-testkit: allow <reason>`. Settings live in the repo's
`pyproject.toml`:

```toml
[tool.fleet-testkit.lint]
case_cap = 50
min_literal_timeout_s = 5
```

TK007's consumers are `[[doc_consumers]]` rows in the file `doc_consumers_file` names (`doc` glob,
`entry_point = "path.py:function"` or `"module:function"`, `kind = "in-repo" | "external"`,
`program` for an external consumer). A row whose doc matches no file, or whose entry point does
not resolve by AST to a module-level function, fails every lint run with exit 2.

**The ratchet.** The baseline file (`baseline_file`, beside the table) holds one sorted
`<path>\t<rule>\t<fingerprint>\t<occurrence>` line per known violation. The fingerprint hashes
the rule, the enclosing function and the violating source text, so edits elsewhere never move it;
the occurrence index makes a second identical violation a new line. The file is seeded once and
only ever pruned.

```sh
fleet-testkit-lint [PATH ...]                       # exit 1 on a violation outside the baseline
fleet-testkit-lint --baseline-ref <ref> [PATH ...]  # judge against another tree's baseline
fleet-testkit-lint --report                          # per-rule counts and the ruff TID251 handoff
fleet-testkit-lint baseline prune [PATH ...]         # drop lines whose violation is gone
fleet-testkit-lint baseline compare --against <ref>  # exit 1 on any line absent from <ref>'s
fleet-testkit-lint check-config                      # resolve every [[doc_consumers]] row
```

**At collection.** At `testkit_lint = "enforce"` a collected file with a violation outside the
baseline, or one the linter cannot evaluate, fails collection naming the file, line and rule, and
a function that collects more than `case_cap` cases without `exhaustive` fails the same way. The
check runs whatever `testkit_enabled` says. Results are cached per file under
`$FLEET_TESTKIT_LINT_CACHE` (default `$XDG_CACHE_HOME/fleet-testkit/lint`), keyed on the file's
path and content, the linter version, the rule-set digest, the mode and the file's baseline
lines. Under xdist each worker first lints its own share of the files, so a cold cache costs
the tree's lint time divided by the worker count.
`--testkit-lint-cases-out FILE` records every over-cap function, for seeding.

## Proving the guards can fail

Every guard ships a negative control that must be observed failing; see
`tests/test_supervisor_fault_injection.py`. The disable switches are refused
unless `FLEET_TESTKIT_NEGATIVE_CONTROL=1` is also set, so the mechanism built to
prove the guard works cannot become the mechanism used to turn it off — a test
asserts exactly that.

## Development

You need [uv](https://docs.astral.sh/uv/).

```sh
uv sync --group dev
uv run --group dev ruff check .
uv run --group dev pytest
scripts/verify_dist.sh
```

The suite runs from the package directory alone. Its lint baseline is the package-local
`.fleet-testkit-baseline.txt`, which only ever shrinks. `scripts/verify_dist.sh` builds the
sdist and wheel, installs the wheel into a fresh venv with no extras and no dev group, and runs
the suite and the example project against the installed copy. See
[CONTRIBUTING.md](CONTRIBUTING.md).

`required_plugins` names the distribution, and pytest counts it present when either of
its two entry points (`fleet_testkit`, `fleet_testkit_temproot`) loaded. So that
`-p no:fleet_testkit` cannot quietly drop the process guard, the temp-root plugin
refuses at configure time with a usage error when the main plugin is blocked while
`required_plugins` requires `fleet-testkit`. A run that blocks it on purpose clears the
requirement with `-o required_plugins=` (the temp-root plugin stays loaded) or blocks
both entry points with `-p no:fleet_testkit -p no:fleet_testkit_temproot`.

## Not yet built

- An `audit` CLI and repository discovery.
- Linux cgroup-v2 hardening.
- Cross-run reconciliation of orphans left by a *supervisor* death. The ledger
  records the identity needed for it (`pgid`, leader pid, `start_token`,
  `boot_id`), and incidents are surfaced, but nothing re-signals them yet.

## License

Apache-2.0. See [LICENSE](LICENSE).
