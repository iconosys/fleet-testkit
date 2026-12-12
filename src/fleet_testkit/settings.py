"""The consumer's ``[tool.fleet-testkit]`` table: read, validated, defaulted.

A setting only the pytest plugin reads is a pytest ini key; a setting anything else reads
(the supervisor, the lint and acknowledge CLIs, the temp-root allocator) lives here. The
supervisor never reads this file: the plugin passes it what it needs on its argv.

The table is found from a start directory by walking up to the repository top: the first
directory whose ``pyproject.toml`` carries the table wins, else the first holding the
default baseline file, else the start itself. A package-scoped run inside a larger
repository therefore uses that repository's table and baseline.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

TABLE = "fleet-testkit"
DEFAULT_MANAGED_FAMILY = "fleet-testkit-runs"
DEFAULT_BASELINE_FILE = ".fleet-testkit-baseline.txt"

_TOP_KEYS = {
    "managed_family": str,
    "baseline_file": str,
    "session_id_env": str,
    "agent_worktree_dir": str,
    "worktree_sweeper_argv": list,
    "lint": dict,
    "hooks": dict,
}
_LINT_KEYS = {
    "case_cap": (int,),
    "min_literal_timeout_s": (int, float),
    "budget_s": (int, float),
    "doc_consumers_file": (str,),
}
_HOOK_KEYS = {"supervisor_protect": (str,), "supervisor_protect_when_env": (str,)}
_CONFIG_ATTR = "_fleet_testkit_settings"


class SettingsError(ValueError):
    """The table is malformed; the message names the offending key."""


@dataclass(frozen=True)
class Settings:
    root: Path
    managed_family: str = DEFAULT_MANAGED_FAMILY
    baseline_file: str = DEFAULT_BASELINE_FILE
    session_id_env: str | None = None
    agent_worktree_dir: str | None = None
    worktree_sweeper_argv: tuple[str, ...] | None = None
    supervisor_protect: str | None = None
    supervisor_protect_when_env: str | None = None
    lint: Mapping[str, object] = field(default_factory=dict)

    @property
    def baseline_path(self) -> Path:
        return self.root / self.baseline_file

    def supervisor_args(self) -> dict[str, str | None]:
        return {
            "protect_hook": self.supervisor_protect,
            "protect_when_env": self.supervisor_protect_when_env,
        }


def _read(pyproject: Path) -> dict:
    try:
        with pyproject.open("rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SettingsError(f"cannot read {pyproject}: {exc}") from exc


def _has_table(directory: Path) -> bool:
    pyproject = directory / "pyproject.toml"
    if not pyproject.is_file():
        return False
    tool = _read(pyproject).get("tool", {})
    return TABLE in tool or TABLE.replace("-", "_") in tool


def root_for(start: Path | str) -> Path:
    """The directory whose table and baseline govern a run started at ``start``."""
    start = Path(start).resolve()
    candidates = []
    for candidate in (start, *start.parents):
        candidates.append(candidate)
        if (candidate / ".git").exists():
            break
    for candidate in candidates:
        if _has_table(candidate):
            return candidate
    for candidate in candidates:
        if (candidate / DEFAULT_BASELINE_FILE).is_file():
            return candidate
    return start


def _check(table: Mapping, keys: Mapping, where: str) -> None:
    for key, value in table.items():
        if key not in keys:
            raise SettingsError(
                f"[{where}] has an unknown key {key!r}; known keys: {', '.join(keys)}"
            )
        expected = keys[key] if isinstance(keys[key], tuple) else (keys[key],)
        if isinstance(value, bool) or not isinstance(value, expected):
            names = " or ".join(kind.__name__ for kind in expected)
            raise SettingsError(
                f"[{where}] key {key!r} must be {names}, not {type(value).__name__}"
            )


def _check_hook(spec: str, key: str) -> None:
    module, _, function = spec.partition(":")
    if not module or not function:
        raise SettingsError(
            f"[tool.{TABLE}.hooks] key {key!r} must be 'module:function', not {spec!r}"
        )


def load(root: Path | str) -> Settings:
    """The validated table in ``root/pyproject.toml``, or the defaults when it has none."""
    root = Path(root).resolve()
    tool = _read(root / "pyproject.toml").get("tool", {})
    if TABLE not in tool and TABLE.replace("-", "_") in tool:
        raise SettingsError(
            f"{root / 'pyproject.toml'} has [tool.{TABLE.replace('-', '_')}]; "
            f"the table is named [tool.{TABLE}]"
        )
    table = tool.get(TABLE, {})
    _check(table, _TOP_KEYS, f"tool.{TABLE}")
    lint = table.get("lint", {})
    _check(lint, _LINT_KEYS, f"tool.{TABLE}.lint")
    hooks = table.get("hooks", {})
    _check(hooks, _HOOK_KEYS, f"tool.{TABLE}.hooks")
    protect = hooks.get("supervisor_protect")
    when = hooks.get("supervisor_protect_when_env")
    if protect is not None:
        _check_hook(protect, "supervisor_protect")
    if (protect is None) != (when is None):
        missing = (
            "supervisor_protect_when_env" if when is None else "supervisor_protect"
        )
        raise SettingsError(
            f"[tool.{TABLE}.hooks] sets one of supervisor_protect and "
            f"supervisor_protect_when_env without the other; add {missing!r}"
        )
    sweeper = table.get("worktree_sweeper_argv")
    if sweeper is not None and (
        not sweeper or not all(isinstance(item, str) and item for item in sweeper)
    ):
        raise SettingsError(
            f"[tool.{TABLE}] key 'worktree_sweeper_argv' must be a non-empty list of "
            f"non-empty strings, not {sweeper!r}"
        )
    agent_dir = table.get("agent_worktree_dir")
    if agent_dir is not None:
        relative = Path(agent_dir)
        if not agent_dir or relative.is_absolute() or ".." in relative.parts:
            raise SettingsError(
                f"[tool.{TABLE}] key 'agent_worktree_dir' must be a path relative to the "
                f"repository root, not {agent_dir!r}"
            )
    for key in ("managed_family", "baseline_file"):
        if key in table and not table[key]:
            raise SettingsError(f"[tool.{TABLE}] key {key!r} must not be empty")
    family = table.get("managed_family", DEFAULT_MANAGED_FAMILY)
    if "/" in family or "\\" in family or family in (".", ".."):
        raise SettingsError(
            f"[tool.{TABLE}] key 'managed_family' must be one directory name, not {family!r}"
        )
    return Settings(
        root=root,
        managed_family=family,
        baseline_file=table.get("baseline_file", DEFAULT_BASELINE_FILE),
        session_id_env=table.get("session_id_env") or None,
        agent_worktree_dir=agent_dir,
        worktree_sweeper_argv=tuple(sweeper) if sweeper is not None else None,
        supervisor_protect=protect,
        supervisor_protect_when_env=when,
        lint=dict(lint),
    )


def for_path(start: Path | str) -> Settings:
    return load(root_for(start))


def for_config(config) -> Settings:
    """The settings of a pytest run, read once per config from its rootdir."""
    cached = getattr(config, _CONFIG_ATTR, None)
    if isinstance(cached, Settings):
        return cached
    rootpath = getattr(config, "rootpath", None)
    loaded = for_path(rootpath) if rootpath is not None else Settings(Path.cwd())
    try:
        setattr(config, _CONFIG_ATTR, loaded)
    except AttributeError:
        pass
    return loaded
