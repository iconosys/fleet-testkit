# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-12-12

### Added

- First public release: the external lifetime supervisor, managed spawn through
  `fleet_testkit.spawn` and the `managed_spawn` / `managed_run` fixtures, the spawn
  policy audit hook, per-test scratch homes, managed run roots, the residue sweep,
  and the test-authoring lint (rules TK000 to TK018) with its ratcheting baseline.
- The `fleet-testkit-supervisor` and `fleet-testkit-lint` console scripts.
- Settings in the consumer's `[tool.fleet-testkit]` table: `managed_family`,
  `baseline_file`, `session_id_env`, `agent_worktree_dir`, `worktree_sweeper_argv`,
  the `lint` subtable and the `hooks` subtable (`supervisor_protect`,
  `supervisor_protect_when_env`).

### Changed (from the 0.5.0 development builds)

- The supervisor process starts as `python -m fleet_testkit.supervisor_main`, which now
  holds its `main` and the protect-hook loader (`resolve_hook`, formerly in
  `fleet_testkit.settings`). Importing `fleet_testkit` in-process no longer reaches a load
  of a module named by configuration. The `fleet-testkit-supervisor` script points there.

### Fixed (from the 0.5.0 development builds)

- Teardown no longer reports a forced reap for a group whose only remaining member is a
  child that already exited and was adopted by the supervisor. The supervisor now collects
  adopted zombies before it decides whether a group was still alive; before, such a zombie
  read as a live member until the next periodic collection, so a clean test failed with
  "reaped 1 leaked process group(s)" when the supervisor was slow to tick under load.
