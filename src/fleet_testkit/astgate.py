"""Static rejection of raw process-creation calls under test paths.

The two rules here are registered in :mod:`fleet_testkit.lint` as TK010 (raw process
creation) and TK011 (an absence-named test reaching ambient state); run them through
``fleet-testkit-lint``, which owns allow comments, the baseline and every enforcement point.

Structural adoption, not proof. The audit hook is what actually holds at
runtime; this rule is what stops the raw call being written in the first place,
and it resolves import aliases so `from subprocess import run as go` is not a
loophole.

It is honest about its limit: a measured case is the standing proof that authoring-time
pattern matching cannot establish a runtime property, because the offending call
there sat inside the very test written to prove the property held.

SECOND RULE: a test that asserts an ABSENCE — "no profiles
installed", "the key is missing" — but never isolates the machine state it
claims is absent. `test_given_no_agents_dir_when_write_capable_type_then_still_blocks`
pointed only `cwd` at an empty tmp dir; the guard's user-scope lookup fell back
to the developer's real `~/.claude/agents` — a symlink farm into this working
tree — so the assertion was a reading of whatever `engineer.md` said, not a
test of the no-profiles branch. It passed for the bug's entire life and
inverted the moment the branch it names became reachable.

The general shape: `subprocess.run(...)` invoked with no `env=` at all inherits
the CALLING process's environment implicitly, so any ambient variable
(`HOME`, `CLAUDE_CONFIG_DIR`, ...) the exercised program consults leaks straight
through — the test's own `tmp_path` isolates the filesystem argument it passed
explicitly and nothing else. Scoped to test functions whose name asserts an
absence (`no_`, `missing_`, `absent_`, `not_present`) because that is the exact
name shape that inverted here, and unscoped absence-agnostic scanning trips on
~half the suite (26/51 files touch `os.environ` for reasons that have nothing
to do with this bug, as a false-positive measurement showed).
A `monkeypatch.setenv`/`delenv` call anywhere in the test is accepted as
override evidence (it edits the real environment `subprocess.run` inherits when
`env=` is omitted); an explicit `env=` keyword on the call is accepted outright.

This rule is a proxy, not proof: it fires on "no env isolation was attempted",
not on "the exercised program actually reads $HOME" — that second fact is a
property of the callee's source, invisible from the test file's own AST.
Expect real false positives from scripts that never touch ambient state at
all; that is why the same `# fleet-testkit: allow` escape hatch as the
process-creation rule applies here too.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

# module -> attribute names that create a process.
BANNED_ATTRIBUTES: dict[str, frozenset[str]] = {
    "subprocess": frozenset(
        {
            "Popen",
            "run",
            "call",
            "check_call",
            "check_output",
            "getoutput",
            "getstatusoutput",
        }
    ),
    "os": frozenset(
        {
            "system",
            "popen",
            "fork",
            "forkpty",
            "spawnl",
            "spawnle",
            "spawnlp",
            "spawnlpe",
            "spawnv",
            "spawnve",
            "spawnvp",
            "spawnvpe",
            "posix_spawn",
            "posix_spawnp",
            "execl",
            "execle",
            "execlp",
            "execlpe",
            "execv",
            "execve",
            "execvp",
            "execvpe",
        }
    ),
    "multiprocessing": frozenset({"Process", "Pool"}),
    "pty": frozenset({"spawn", "fork"}),
    "asyncio": frozenset({"create_subprocess_exec", "create_subprocess_shell"}),
}

ALLOW_COMMENT = "fleet-testkit: allow"


@dataclass(frozen=True)
class Violation:
    path: Path
    line: int
    col: int
    symbol: str

    def render(self) -> str:
        return (
            f"{self.path}:{self.line}:{self.col}: raw process creation `{self.symbol}` "
            "in a test path — use fleet_testkit.spawn"
        )


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: Path, allow_lines: set[int]) -> None:
        self.path = path
        self.allow_lines = allow_lines
        self.violations: list[Violation] = []
        # alias -> module   e.g. {"sp": "subprocess"}
        self.module_aliases: dict[str, str] = {}
        # alias -> "module.attr"  e.g. {"go": "subprocess.run"}
        self.symbol_aliases: dict[str, str] = {}

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in BANNED_ATTRIBUTES:
                self.module_aliases[alias.asname or alias.name] = root
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = (node.module or "").split(".")[0]
        banned = BANNED_ATTRIBUTES.get(module)
        if banned:
            for alias in node.names:
                if alias.name in banned:
                    self.symbol_aliases[alias.asname or alias.name] = (
                        f"{module}.{alias.name}"
                    )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        symbol = self._resolve(node.func)
        if symbol is not None and node.lineno not in self.allow_lines:
            self.violations.append(
                Violation(self.path, node.lineno, node.col_offset, symbol)
            )
        self.generic_visit(node)

    def _resolve(self, func: ast.expr) -> str | None:
        if isinstance(func, ast.Name):
            return self.symbol_aliases.get(func.id)
        if isinstance(func, ast.Attribute):
            base = func.value
            # subprocess.Popen(...) and sp.Popen(...)
            if isinstance(base, ast.Name):
                module = self.module_aliases.get(base.id)
                if module and func.attr in BANNED_ATTRIBUTES[module]:
                    return f"{module}.{func.attr}"
            # multiprocessing.context.Process / asyncio.subprocess.* shapes
            root = _dotted_root(func)
            if (
                root
                and root in BANNED_ATTRIBUTES
                and func.attr in BANNED_ATTRIBUTES[root]
            ):
                return f"{root}.{func.attr}"
        return None


def _dotted_root(node: ast.Attribute) -> str | None:
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        current = current.value
    if isinstance(current, ast.Name):
        return current.id
    return None


def _allow_lines(source: str) -> set[int]:
    """Lines carrying an explicit, greppable allow comment.

    An allowance is a declaration on the call site, not a global switch — the
    point is that every exception is enumerable by `grep`.
    """
    return {
        number
        for number, line in enumerate(source.splitlines(), start=1)
        if ALLOW_COMMENT in line
    }


# --- Rule 2: ambient host state reached by an absence-named test ---

# The exact name shape that inverted: "no profiles installed", "the key is
# missing", "not present". Deliberately narrow — see the module docstring's
# false-positive measurement for why an absence-agnostic scan is unshippable.
ABSENCE_NAME = re.compile(r"(?:^|_)(no|missing|absent)(?:_|$)|not_present")

# subprocess functions that accept an `env=` keyword. getoutput/getstatusoutput
# are excluded: they always shell out via os.popen and never take one, so
# their absence is not a signal of anything.
ENV_AWARE_SUBPROCESS_FUNCS = frozenset(
    {"run", "Popen", "call", "check_call", "check_output"}
)

HOME_ENV_KEYS = frozenset({"HOME", "USERPROFILE"})


@dataclass(frozen=True)
class AmbientViolation:
    path: Path
    line: int
    col: int
    test_name: str
    detail: str

    def render(self) -> str:
        return (
            f"{self.path}:{self.line}:{self.col}: `{self.test_name}` asserts an "
            f"absence but reaches ambient host state via {self.detail} — pin it "
            "with an explicit `env=`/fixture override or `monkeypatch.setenv`, "
            "or mark a reviewed line exempt with `# fleet-testkit: allow`"
        )


def _dotted_chain(node: ast.expr) -> str | None:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return ".".join(reversed(parts))
    return None


def _subprocess_aliases(tree: ast.Module) -> tuple[dict[str, str], dict[str, str]]:
    """Import aliases scoped to `subprocess`, independent of `_Visitor`'s.

    Kept separate on purpose: this rule and the process-creation rule are
    different controls answering different questions, and coupling their
    alias resolution would make a future edit to one silently change the
    other's behaviour.
    """
    module_aliases: dict[str, str] = {}
    symbol_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "subprocess":
                    module_aliases[alias.asname or alias.name] = "subprocess"
        elif (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] == "subprocess"
        ):
            for alias in node.names:
                if alias.name in ENV_AWARE_SUBPROCESS_FUNCS:
                    symbol_aliases[alias.asname or alias.name] = alias.name
    return module_aliases, symbol_aliases


def _is_subprocess_call(
    node: ast.Call, module_aliases: dict[str, str], symbol_aliases: dict[str, str]
) -> bool:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in symbol_aliases
    if isinstance(func, ast.Attribute):
        base = func.value
        if isinstance(base, ast.Name) and module_aliases.get(base.id) == "subprocess":
            return func.attr in ENV_AWARE_SUBPROCESS_FUNCS
    return False


def _has_env_kwarg(node: ast.Call) -> bool:
    return any(kw.arg == "env" for kw in node.keywords)


def _env_unaware_helpers(
    tree: ast.Module, module_aliases: dict[str, str], symbol_aliases: dict[str, str]
) -> set[str]:
    """Module-level functions that drive a subprocess with no `env=` at all.

    Such a helper can never isolate a caller from the ambient environment,
    regardless of what the caller passes it — this is the exact shape of
    `_guard()` before its fix.
    """
    unaware: set[str] = set()
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and _is_subprocess_call(sub, module_aliases, symbol_aliases)
                and not _has_env_kwarg(sub)
            ):
                unaware.add(node.name)
    return unaware


def _has_monkeypatch_override(func_node: ast.AST) -> bool:
    """`monkeypatch.setenv`/`delenv` anywhere in the test is accepted evidence.

    It edits the real `os.environ` that a `subprocess.run(...)` call with no
    `env=` inherits implicitly — so, unlike a bare hardcoded literal, it is a
    genuine isolation mechanism, not just a hint that one might exist.
    """
    for sub in ast.walk(func_node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr in {"setenv", "delenv"}
        ):
            return True
    return False


def _ambient_call_symbol(node: ast.Call) -> str | None:
    dotted = _dotted_chain(node.func)
    if dotted in {"os.path.expanduser", "pathlib.Path.home", "Path.home"}:
        return dotted
    if dotted in {"os.environ.get", "os.getenv"} and node.args:
        key = node.args[0]
        if isinstance(key, ast.Constant) and key.value in HOME_ENV_KEYS:
            return dotted
    return None


def _ambient_literal(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return value == "~" or value.startswith(("~/", "/Users/", "/home/"))


def _direct_ambient_reads(node: ast.AST) -> list[tuple[int, int, str]]:
    """Ambient reads written directly in the test body — no helper indirection."""
    hits: list[tuple[int, int, str]] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            symbol = _ambient_call_symbol(sub)
            if symbol:
                hits.append((sub.lineno, sub.col_offset, symbol))
            for arg in (*sub.args, *(kw.value for kw in sub.keywords)):
                if isinstance(arg, ast.Constant) and _ambient_literal(arg.value):
                    hits.append(
                        (sub.lineno, sub.col_offset, f"the literal {arg.value!r}")
                    )
        elif isinstance(sub, ast.Subscript):
            dotted = _dotted_chain(sub.value)
            if dotted == "os.environ":
                key = sub.slice
                if isinstance(key, ast.Constant) and key.value in HOME_ENV_KEYS:
                    hits.append((sub.lineno, sub.col_offset, 'os.environ["HOME"]'))
    return hits


def _unisolated_subprocess_calls(
    node: ast.AST,
    module_aliases: dict[str, str],
    symbol_aliases: dict[str, str],
    unaware_helpers: set[str],
) -> list[tuple[int, int, str]]:
    """Subprocess exposure with no `env=` override — written directly in the
    test body, or one hop through a same-file helper that never isolates it."""
    hits: list[tuple[int, int, str]] = []
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        if _is_subprocess_call(
            sub, module_aliases, symbol_aliases
        ) and not _has_env_kwarg(sub):
            hits.append(
                (sub.lineno, sub.col_offset, "a subprocess call with no `env=`")
            )
        elif isinstance(sub.func, ast.Name) and sub.func.id in unaware_helpers:
            hits.append(
                (sub.lineno, sub.col_offset, f"`{sub.func.id}()` (no `env=` override)")
            )
    return hits


def check_ambient_state(
    tree: ast.Module, path: Path, allow_lines: set[int]
) -> list[AmbientViolation]:
    module_aliases, symbol_aliases = _subprocess_aliases(tree)
    unaware_helpers = _env_unaware_helpers(tree, module_aliases, symbol_aliases)
    violations: list[AmbientViolation] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("test_") or not ABSENCE_NAME.search(node.name):
            continue
        if _has_monkeypatch_override(node):
            continue
        hits = _direct_ambient_reads(node) + _unisolated_subprocess_calls(
            node, module_aliases, symbol_aliases, unaware_helpers
        )
        for line, col, detail in hits:
            if line in allow_lines:
                continue
            violations.append(AmbientViolation(path, line, col, node.name, detail))
    return violations


def check_source(source: str, path: Path) -> list[Violation | AmbientViolation]:
    tree = ast.parse(source, filename=str(path))
    allow_lines = _allow_lines(source)
    visitor = _Visitor(path, allow_lines)
    visitor.visit(tree)
    violations: list[Violation | AmbientViolation] = list(visitor.violations)
    violations.extend(check_ambient_state(tree, path, allow_lines))
    return violations


def check_path(path: Path) -> list[Violation | AmbientViolation]:
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"fleet_testkit.astgate: cannot read {path}: {exc}") from exc
    return check_source(source, path)
