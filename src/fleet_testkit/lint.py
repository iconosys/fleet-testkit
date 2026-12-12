"""The test-authoring linter: one rule registry every enforcement point calls.

Each rule names the kit fixture, hook or generator that replaces the pattern it fires on. A
line carrying ``# fleet-testkit: allow <reason>`` is exempt from every rule reported on it; an
allow comment with no reason is itself reported (TK000) and exempts nothing.

Existing violations live in the ratchet baseline (:mod:`fleet_testkit.baseline`), keyed on a
fingerprint of the rule, the enclosing function's qualname and the violating source text, so
an edit elsewhere in the file never moves an entry. The checks are static: the linter parses
test files and the production modules a ``[[doc_consumers]]`` row names, and imports neither.

CLI (``fleet-testkit-lint`` / ``python -m fleet_testkit.lint``)::

    fleet-testkit-lint [--root R] [--baseline F | --baseline-ref REF | --no-baseline]
                       [--report] [PATH ...]
    fleet-testkit-lint baseline seed [--root R] [--cases FILE] [PATH ...]
    fleet-testkit-lint baseline prune [--root R] [PATH ...]
    fleet-testkit-lint baseline compare [--root R] --against REF
    fleet-testkit-lint check-config [--root R]

Exit status: 0 clean, 1 violations outside the baseline, 2 an evaluation error (an
unreadable or unparseable file, a bad baseline, a bad config row).
"""

from __future__ import annotations

import argparse
import ast
import builtins
import fnmatch
import functools
import hashlib
import io
import re
import sys
import time
import tokenize
import tomllib
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version as _distribution_version
from pathlib import Path

from . import astgate
from . import baseline as baseline_mod
from . import settings as settings_mod

RULESET_VERSION = 1
LINTER_VERSION = f"{_distribution_version('fleet-testkit')}+rules{RULESET_VERSION}"

ALLOW_MARKER = re.compile(r"#\s*fleet-testkit:\s*allow\b(?P<rest>.*)$")
TEST_FILE = re.compile(r"^(test_.*|.*_test|conftest)\.py$")
SKIP_DIRS = frozenset({"__pycache__", ".git", ".venv", "node_modules", ".tox"})


class LintEvaluationError(Exception):
    """The linter could not evaluate an input; every caller treats this as a refusal."""


@dataclass(frozen=True)
class Rule:
    """One kit rule.

    ``tid251`` lists the dotted call names the rule bans outright; once its baseline
    reaches zero the ban moves to ruff TID251 and the rule retires. It is empty
    for a rule that is not a plain call ban.
    """

    id: str
    summary: str
    fix: str
    tid251: tuple[str, ...] = ()


RULES: dict[str, Rule] = {
    rule.id: rule
    for rule in (
        Rule("TK000", "allow comment with no reason", "write the reason after `allow`"),
        Rule(
            "TK001",
            "time.sleep in a test or fixture",
            "poll with a deadline-bounded helper or inject a fake clock, or mark the test "
            "`@pytest.mark.slow(reason=...)`",
            tid251=("time.sleep",),
        ),
        Rule(
            "TK002",
            "subprocess runs a repo script, `-c` or `-m` through an interpreter",
            "import the script and call it in process; "
            "allow with a reason when the process boundary is the subject",
        ),
        Rule(
            "TK003", "nested pytest run in a subprocess", "use the `pytester` fixture"
        ),
        Rule(
            "TK004",
            "helper or fixture builds a git repository with git commands",
            "use the kit's `checkout_layout` fixture or a shared repository fixture",
        ),
        Rule(
            "TK005",
            "helper scrubs GIT_* variables",
            "drop it: the root scrub and the kit's `checkout_layout` already clear GIT_*",
        ),
        Rule(
            "TK006",
            "test has no check of any kind",
            "assert on the behaviour under test",
        ),
        Rule(
            "TK007",
            "test reads a repo Markdown file without driving its registered consumer",
            "validate the doc with a pre-commit hook, generate the fact with cog, or drive "
            "the entry point a `[[doc_consumers]]` row declares "
            "and assert what it returns",
        ),
        Rule(
            "TK008",
            "file read, walk, subprocess or script load at module level",
            "move it into a module- or session-scoped fixture",
        ),
        Rule(
            "TK009",
            "reads the real home directory with no home redirect",
            "use the kit's `isolated_home` fixture",
        ),
        Rule(
            "TK010",
            "raw process creation in a test path",
            "use the `managed_spawn` / `managed_run` fixtures or fleet_testkit.spawn",
            tid251=tuple(
                f"{module}.{name}"
                for module, names in sorted(astgate.BANNED_ATTRIBUTES.items())
                for name in sorted(names)
            ),
        ),
        Rule(
            "TK011",
            "absence-named test reaches ambient host state with no isolation",
            "pin the state with `monkeypatch.setenv` or an explicit `env=`",
        ),
        Rule(
            "TK012",
            "test enumerates the repo and asserts over each result",
            "move the check to a pre-commit hook over changed files, with one "
            "negative-control test of the hook",
        ),
        Rule(
            "TK013",
            "test function's case count is over the cap without `exhaustive`",
            "declare one case per partition with `pytest.mark.parametrize` and move the full "
            "cross under `@pytest.mark.exhaustive`",
        ),
        Rule(
            "TK014",
            "test asserts a string is absent across the tree or many files",
            "move it to a content-lint hook with an `expires` date in its config",
        ),
        Rule(
            "TK015",
            "test asserts a module constant equals a set computed from the tree",
            "generate the constant with a generator script and check it with its `--check` mode",
        ),
        Rule(
            "TK016",
            "per-file repo-root, sys.path or script-loading boilerplate",
            "use a shared `repo_root` fixture and a shared script loader",
        ),
        Rule(
            "TK017",
            "test calls only builtins, takes no fixture and asserts only on literals",
            "give the test a subject, or delete it",
        ),
        Rule(
            "TK018",
            "test asserts on elapsed wall-clock time or passes a tight literal timeout",
            "poll with a deadline-bounded helper and a deadline of at least 5 s",
        ),
    )
}


@dataclass(frozen=True)
class DocConsumer:
    index: int
    doc: str
    entry_point: str
    kind: str
    program: str
    function: ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class Settings:
    root: Path
    case_cap: int = 50
    min_literal_timeout_s: float = 5
    budget_s: float = 30.0
    doc_consumers: tuple[DocConsumer, ...] = ()
    digest: str = ""

    def consumers_for(self, doc: str) -> list[DocConsumer]:
        return [
            row
            for row in self.doc_consumers
            if fnmatch.fnmatchcase(doc, row.doc) or doc == row.doc
        ]


def _read_toml(path: Path) -> dict:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise LintEvaluationError(f"cannot read {path}: {exc}") from exc


def _pythonpath(root: Path, pyproject: dict) -> list[Path]:
    configured = pyproject.get("tool", {}).get("pytest", {}).get("ini_options", {})
    entries = configured.get("pythonpath", [])
    if isinstance(entries, str):
        entries = entries.split()
    return [root, root / "src", *(root / entry for entry in entries)]


def _resolve_entry_point(
    root: Path, search: Sequence[Path], label: str, entry_point: str
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    module, sep, function = entry_point.partition(":")
    if not sep or not module or not function:
        raise LintEvaluationError(
            f"{label}: entry_point must be `module:function` or `path.py:function`"
        )
    if module.endswith(".py"):
        candidates = [root / module]
    else:
        relative = Path(*module.split("."))
        candidates = [
            candidate
            for base in search
            for candidate in (
                base / relative.with_suffix(".py"),
                base / relative / "__init__.py",
            )
        ]
    module_file = next((path for path in candidates if path.is_file()), None)
    if module_file is None:
        raise LintEvaluationError(f"{label}: module {module} does not exist in {root}")
    try:
        tree = ast.parse(
            module_file.read_text(encoding="utf-8"), filename=str(module_file)
        )
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        raise LintEvaluationError(
            f"{label}: cannot parse {module_file}: {exc}"
        ) from exc
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == function
        ):
            return node
    raise LintEvaluationError(
        f"{label}: {entry_point} names no module-level function in {module_file.relative_to(root)}"
    )


def load_settings(root: Path) -> Settings:
    """Read the lint settings and every ``[[doc_consumers]]`` row; a bad row fails closed."""
    root = root.resolve()
    pyproject = _read_toml(root / "pyproject.toml")
    try:
        table = settings_mod.load(root).lint
    except settings_mod.SettingsError as exc:
        raise LintEvaluationError(str(exc)) from exc
    consumers_name = table.get("doc_consumers_file")
    consumers_file = root / consumers_name if consumers_name else None
    rows = _read_toml(consumers_file).get("doc_consumers", []) if consumers_file else []
    search = _pythonpath(root, pyproject)
    consumers = []
    for index, row in enumerate(rows, start=1):
        label = f"{consumers_file.relative_to(root)} [[doc_consumers]] row {index}"
        if not isinstance(row, dict):
            raise LintEvaluationError(f"{label} is not a table")
        doc, entry_point = row.get("doc"), row.get("entry_point")
        kind, program = row.get("kind", "in-repo"), row.get("program", "")
        if not isinstance(doc, str) or not isinstance(entry_point, str):
            raise LintEvaluationError(
                f"{label} needs string `doc` and `entry_point` keys"
            )
        if kind not in ("in-repo", "external"):
            raise LintEvaluationError(f"{label}: kind must be `in-repo` or `external`")
        if kind == "external" and not program:
            raise LintEvaluationError(
                f"{label}: an external consumer names its `program`"
            )
        if not any(root.glob(doc)):
            raise LintEvaluationError(
                f"{label} is stale: {doc} matches no file in the tree"
            )
        function = _resolve_entry_point(
            root, search, f"{label} ({entry_point})", entry_point
        )
        consumers.append(DocConsumer(index, doc, entry_point, kind, program, function))
    try:
        case_cap = int(table.get("case_cap", 50))
        floor = float(table.get("min_literal_timeout_s", 5))
        budget = float(table.get("budget_s", 30.0))
    except (TypeError, ValueError) as exc:
        raise LintEvaluationError(
            f"[tool.fleet-testkit.lint] has a non-numeric value: {exc}"
        ) from exc
    digest = hashlib.sha256(
        repr(
            (
                RULESET_VERSION,
                sorted(RULES),
                case_cap,
                floor,
                [
                    (row.doc, row.entry_point, row.kind, ast.dump(row.function))
                    for row in consumers
                ],
            )
        ).encode()
    ).hexdigest()
    return Settings(root, case_cap, floor, budget, tuple(consumers), digest)


def _number_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    col: int
    qualname: str
    text: str
    detail: str = ""
    occurrence: int = 1

    @property
    def fingerprint(self) -> str:
        payload = "\0".join((self.rule, self.qualname, self.text)).encode()
        return hashlib.sha256(payload).hexdigest()[:16]

    @property
    def baseline_line(self) -> str:
        return f"{self.path}\t{self.rule}\t{self.fingerprint}\t{self.occurrence}"

    def render(self) -> str:
        rule = RULES[self.rule]
        detail = f" ({self.detail})" if self.detail else ""
        return f"{self.path}:{self.line}:{self.col}: {self.rule} {rule.summary}{detail}. Fix: {rule.fix}"


@dataclass(frozen=True)
class Hit:
    """A rule match; ``whole_function`` fingerprints on the enclosing function alone, so a
    body edit never moves the entry."""

    rule: str
    node: ast.AST
    detail: str = ""
    whole_function: bool = False


def _dotted(node: ast.expr) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _terminal(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _number(node: ast.AST | None) -> float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    return None


def _names(node: ast.AST) -> set[str]:
    return {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}


@dataclass
class Function:
    node: ast.FunctionDef | ast.AsyncFunctionDef
    qualname: str
    cls: ast.ClassDef | None
    is_test: bool
    is_fixture: bool
    bindings: dict[str, ast.expr] | None = None
    asserts: list[ast.Assert] | None = None
    walked: list[ast.AST] | None = None
    body_walked: list[ast.AST] | None = None

    @property
    def nodes(self) -> list[ast.AST]:
        """``ast.walk`` of the def, computed once."""
        if self.walked is None:
            self.walked = list(ast.walk(self.node))
        return self.walked

    @property
    def body_nodes(self) -> list[ast.AST]:
        """``ast.walk`` of the body statements only, computed once."""
        if self.body_walked is None:
            self.body_walked = [
                sub for stmt in self.node.body for sub in ast.walk(stmt)
            ]
        return self.body_walked

    @property
    def params(self) -> list[str]:
        args = self.node.args
        names = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
        return [name for name in names if name not in ("self", "cls")]


@dataclass
class FileModel:
    path: Path
    relpath: str
    source: str
    tree: ast.Module
    settings: Settings
    lines: list[str] = field(default_factory=list)
    owner: dict[int, str] = field(default_factory=dict)
    parent: dict[int, ast.AST] = field(default_factory=dict)
    functions: list[Function] = field(default_factory=list)
    by_qualname: dict[str, Function] = field(default_factory=dict)
    calls: list[ast.Call] = field(default_factory=list)
    def_qualname: dict[int, str] = field(default_factory=dict)
    all_nodes: list[ast.AST] = field(default_factory=list)
    module_aliases: dict[str, str] = field(default_factory=dict)
    symbol_aliases: dict[str, str] = field(default_factory=dict)
    module_env: dict[str, ast.expr] = field(default_factory=dict)

    @classmethod
    def build(
        cls, path: Path, relpath: str, source: str, settings: Settings
    ) -> FileModel:
        tree = ast.parse(source, filename=relpath)
        model = cls(path, relpath, source, tree, settings, source.splitlines())
        model._visit(tree, "<module>", "", None)
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name):
                    model.module_env[target.id] = node.value
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.value
            ):
                model.module_env[node.target.id] = node.value
        return model

    def _visit(
        self, node: ast.AST, owner: str, prefix: str, cls: ast.ClassDef | None
    ) -> None:
        """Record parents, owners, calls and imports; a def's body is owned by the def."""
        for child in ast.iter_child_nodes(node):
            self._enter(child, node, owner)
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{child.name}"
                at_test_scope = (cls is None and prefix == "") or (
                    cls is not None
                    and prefix.endswith(f"{cls.name}.")
                    and cls.name.startswith("Test")
                )
                function = Function(
                    child,
                    name,
                    cls,
                    is_test=child.name.startswith("test") and at_test_scope,
                    is_fixture=any(self._is_fixture(d) for d in child.decorator_list),
                )
                self.functions.append(function)
                self.by_qualname[name] = function
                self.def_qualname[id(child)] = name
                scoped = [*child.decorator_list, *child.args.defaults]
                scoped += [d for d in child.args.kw_defaults if d is not None]
                for expr in scoped:
                    self._enter(expr, child, owner)
                    self._visit(expr, owner, prefix, cls)
                for stmt in child.body:
                    self._enter(stmt, child, name)
                    self._visit(stmt, name, f"{name}.", None)
            elif isinstance(child, ast.ClassDef):
                self._visit(child, owner, f"{prefix}{child.name}.", child)
            else:
                self._visit(child, owner, prefix, cls)

    def _enter(self, child: ast.AST, parent: ast.AST, owner: str) -> None:
        self.parent[id(child)] = parent
        self.owner[id(child)] = owner
        self.all_nodes.append(child)
        self._record(child)

    def _record(self, node: ast.AST) -> None:
        if isinstance(node, ast.Call):
            self.calls.append(node)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    self.module_aliases[alias.asname] = alias.name
                else:
                    root = alias.name.split(".")[0]
                    self.module_aliases[root] = root
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                self.symbol_aliases[alias.asname or alias.name] = (
                    f"{node.module}.{alias.name}"
                )

    def _is_fixture(self, decorator: ast.expr) -> bool:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        return _terminal(target) == "fixture"

    def resolve(self, func: ast.expr) -> str | None:
        dotted = _dotted(func)
        if dotted is None:
            return None
        head, _, rest = dotted.partition(".")
        if head in self.symbol_aliases:
            base = self.symbol_aliases[head]
        elif head in self.module_aliases:
            base = self.module_aliases[head]
        else:
            return dotted
        return f"{base}.{rest}" if rest else base

    def owner_of(self, node: ast.AST) -> str:
        return self.owner.get(id(node), "<module>")

    def enclosing_function(self, node: ast.AST) -> Function | None:
        return self.by_qualname.get(self.owner_of(node))

    def segment(self, node: ast.AST) -> str:
        start, end = node.lineno - 1, getattr(node, "end_lineno", node.lineno) - 1
        if start == end:
            text = self.lines[start][node.col_offset : node.end_col_offset]
        else:
            text = "\n".join(
                [
                    self.lines[start][node.col_offset :],
                    *self.lines[start + 1 : end],
                    self.lines[end][: node.end_col_offset],
                ]
            )
        return " ".join(text.split())

    @functools.cached_property
    def reading_helpers(self) -> frozenset[str]:
        """Same-file non-test functions that read a file."""
        return frozenset(
            f.node.name for f in self.functions if not f.is_test and _reads_files(f)
        )

    @functools.cached_property
    def enumeration_helpers(self) -> frozenset[str]:
        """Same-file non-test functions that enumerate a tree their caller did not pass in."""
        return frozenset(
            f.node.name
            for f in self.functions
            if not f.is_test
            and any(
                _is_enumeration(self, sub, set(f.params))
                for sub in f.nodes
                if isinstance(sub, ast.Call)
            )
        )

    @functools.cached_property
    def module_enum_names(self) -> frozenset[str]:
        return frozenset(
            _closure_of_enumerations(
                self,
                list(self.module_env.items()),
                set(self.enumeration_helpers),
                set(),
            )
        )

    @functools.cached_property
    def positions(self) -> dict[tuple[int, int], ast.AST]:
        found: dict[tuple[int, int], ast.AST] = {}
        for node in self.all_nodes:
            key = (getattr(node, "lineno", -1), getattr(node, "col_offset", -1))
            if isinstance(node, ast.Call) or key not in found:
                found[key] = node
        return found

    def function_calls(self, function: Function) -> Iterator[ast.Call]:
        for node in function.nodes:
            if isinstance(node, ast.Call):
                yield node

    def function_body_nodes(self, function: Function) -> list[ast.AST]:
        return function.body_nodes


_TEST_FRAMEWORK_CHECKS = frozenset({"raises", "warns", "fail", "deprecated_call"})
_INTERPRETER = re.compile(r"^(?:.*/)?(?:python(?:\d+(?:\.\d+)?)?|pypy\d*)(?:\.exe)?$")
_SPAWN_TERMINALS = frozenset(
    {
        "run",
        "Popen",
        "popen",
        "call",
        "check_call",
        "check_output",
        "create_subprocess_exec",
        "managed_run",
        "managed_spawn",
    }
)
_ENUM_ATTRS = frozenset(
    {"rglob", "glob", "iterdir", "walk", "listdir", "scandir", "iglob"}
)
_ENUM_CALLS = frozenset(
    {"os.walk", "os.listdir", "os.scandir", "glob.glob", "glob.iglob"}
)
_TMP_NAMES = frozenset(
    {"tmp_path", "tmpdir", "tmp_path_factory", "pytester", "testdir"}
)
_CLOCKS = frozenset(
    {
        "time.monotonic",
        "time.perf_counter",
        "time.time",
        "time.monotonic_ns",
        "time.perf_counter_ns",
        "time.time_ns",
    }
)
_TIMEOUT_KEYWORDS = frozenset(
    {
        "timeout",
        "timeout_s",
        "timeout_sec",
        "timeout_seconds",
        "deadline",
        "deadline_s",
        "wait_timeout",
    }
)
_BUILTIN_NAMES = frozenset(dir(builtins))
_READ_ATTRS = frozenset({"read_text", "read_bytes", "open"})


def _argv(call: ast.Call) -> ast.expr | None:
    if call.args:
        return call.args[0]
    for keyword in call.keywords:
        if keyword.arg == "args":
            return keyword.value
    return None


def _argv_words(model: FileModel, argv: ast.expr) -> list[str | None] | None:
    """The argv as a list of words, ``None`` for a non-literal element; ``None`` if unknown."""
    if isinstance(argv, (ast.List, ast.Tuple)):
        words: list[str | None] = []
        for element in argv.elts:
            if isinstance(element, ast.Starred):
                words.append(None)
                continue
            text = _const_str(element)
            if text is None and _is_sys_executable(model, element):
                text = "python"
            words.append(text)
        return words
    text = _const_str(argv)
    if text is not None:
        return text.split()
    return None


def _is_sys_executable(model: FileModel, node: ast.expr) -> bool:
    if isinstance(node, ast.Call) and _terminal(node.func) == "str" and node.args:
        node = node.args[0]
    if (
        model.resolve(node) == "sys.executable"
        if isinstance(node, (ast.Name, ast.Attribute))
        else False
    ):
        return True
    if isinstance(node, ast.Name) and node.id in model.module_env:
        bound = model.module_env[node.id]
        return (
            isinstance(bound, (ast.Attribute, ast.Name))
            and model.resolve(bound) == "sys.executable"
        )
    return False


def _is_interpreter(word: str | None) -> bool:
    return word is not None and bool(_INTERPRETER.match(word))


def _is_git_call(model: FileModel, call: ast.Call, subcommands: frozenset[str]) -> bool:
    terminal = _terminal(call.func) or ""
    if terminal in _SPAWN_TERMINALS:
        argv = _argv(call)
        words = _argv_words(model, argv) if argv is not None else None
        if words and words[0] == "git":
            return any(word in subcommands for word in words[1:])
        return False
    if "git" in terminal.lower():
        return any(_const_str(arg) in subcommands for arg in call.args)
    return False


def _is_tmpish(node: ast.AST, tmp_names: set[str]) -> bool:
    return bool(_names(node) & tmp_names)


def _local_bindings(function: Function) -> dict[str, ast.expr]:
    if function.bindings is None:
        function.bindings = _compute_bindings(function)
    return function.bindings


def _compute_bindings(function: Function) -> dict[str, ast.expr]:
    bound: dict[str, ast.expr] = {}
    for node in function.nodes:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            bound[node.targets[0].id] = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value
        ):
            bound[node.target.id] = node.value
        elif isinstance(node, ast.NamedExpr):
            bound[node.target.id] = node.value
    return bound


def _tmp_names(function: Function, bound: dict[str, ast.expr]) -> set[str]:
    tmp = set(_TMP_NAMES & set(function.params))
    tmp |= set(function.params) - {"repo_root"}
    changed = True
    while changed:
        changed = False
        for name, value in bound.items():
            if name not in tmp and _names(value) & tmp:
                tmp.add(name)
                changed = True
    return tmp


def _markers(
    model: FileModel, decorators: Iterable[ast.expr]
) -> Iterator[tuple[str, ast.expr]]:
    for decorator in decorators:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        dotted = model.resolve(target) or ""
        if dotted.startswith("pytest.mark.") or dotted.startswith("_pytest.mark."):
            yield dotted.rsplit(".", 1)[-1], decorator


def _module_pytestmark(model: FileModel) -> list[ast.expr]:
    value = model.module_env.get("pytestmark")
    if value is None:
        return []
    return list(value.elts) if isinstance(value, (ast.List, ast.Tuple)) else [value]


def _all_markers(model: FileModel, function: Function) -> list[tuple[str, ast.expr]]:
    decorators = list(function.node.decorator_list)
    if function.cls is not None:
        decorators += function.cls.decorator_list
        for stmt in function.cls.body:
            if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets
            ):
                value = stmt.value
                decorators += (
                    list(value.elts)
                    if isinstance(value, (ast.List, ast.Tuple))
                    else [value]
                )
    decorators += _module_pytestmark(model)
    return list(_markers(model, decorators))


def _has_reason(marker: ast.expr) -> bool:
    if not isinstance(marker, ast.Call):
        return False
    if any(_const_str(arg) for arg in marker.args):
        return True
    return any(kw.arg == "reason" and _const_str(kw.value) for kw in marker.keywords)


def _assert_nodes(function: Function) -> list[ast.Assert]:
    if function.asserts is None:
        function.asserts = [
            node for node in function.nodes if isinstance(node, ast.Assert)
        ]
    return function.asserts


def _checking_functions(model: FileModel) -> set[str]:
    """Same-file functions that check something, directly or through another such function."""
    direct: set[str] = set()
    calls: dict[str, set[str]] = {}
    for function in model.functions:
        callees = set()
        for node in function.nodes:
            if isinstance(node, ast.Assert):
                direct.add(function.node.name)
            elif isinstance(node, ast.Call):
                terminal = _terminal(node.func) or ""
                if terminal in _TEST_FRAMEWORK_CHECKS or "assert" in terminal.lower():
                    direct.add(function.node.name)
                callees.add(terminal)
        calls[function.node.name] = callees
    checking = set(direct)
    changed = True
    while changed:
        changed = False
        for name, callees in calls.items():
            if name not in checking and callees & checking:
                checking.add(name)
                changed = True
    return checking


Check = Callable[[FileModel], Iterable[Hit]]
CHECKS: list[Check] = []


def check(fn: Check) -> Check:
    CHECKS.append(fn)
    return fn


@check
def _tk001_sleep(model: FileModel) -> Iterator[Hit]:
    for call in model.calls:
        if model.resolve(call.func) != "time.sleep":
            continue
        function = model.enclosing_function(call)
        if function is not None and any(
            name == "slow" and _has_reason(marker)
            for name, marker in _all_markers(model, function)
        ):
            continue
        yield Hit("TK001", call)


@check
def _tk002_tk003_interpreter(model: FileModel) -> Iterator[Hit]:
    for call in model.calls:
        if (_terminal(call.func) or "") not in _SPAWN_TERMINALS:
            continue
        argv = _argv(call)
        words = _argv_words(model, argv) if argv is not None else None
        if not words:
            continue
        head = words[0]
        rest = words[1:]
        if (
            head in ("pytest", "py.test")
            or (
                _is_interpreter(head)
                and "-m" in rest
                and rest[rest.index("-m") + 1 : rest.index("-m") + 2] == ["pytest"]
            )
            or (head == "uv" and "pytest" in rest)
        ):
            yield Hit("TK003", call)
            continue
        if head == "uv" and rest[:1] == ["run"]:
            yield Hit("TK002", call)
        elif _is_interpreter(head) and any(
            word in ("-c", "-m") or word is None or (word.endswith(".py"))
            for word in rest
        ):
            yield Hit("TK002", call)


@check
def _tk004_git_init(model: FileModel) -> Iterator[Hit]:
    reported: set[str] = set()
    for call in model.calls:
        function = model.enclosing_function(call)
        if function is None or function.is_test or function.qualname in reported:
            continue
        if _is_git_call(model, call, frozenset({"init"})):
            reported.add(function.qualname)
            yield Hit("TK004", call)


@check
def _tk005_git_scrub(model: FileModel) -> Iterator[Hit]:
    reported: set[str] = set()
    for call in model.calls:
        function = model.enclosing_function(call)
        if function is None or function.is_test or function.qualname in reported:
            continue
        terminal = _terminal(call.func)
        if terminal in ("startswith", "pop", "delenv") and any(
            (_const_str(arg) or "").startswith("GIT_") for arg in call.args
        ):
            reported.add(function.qualname)
            yield Hit("TK005", call)


@check
def _tk006_no_check(model: FileModel) -> Iterator[Hit]:
    checking = _checking_functions(model)
    for function in model.functions:
        if function.is_test and function.node.name not in checking:
            yield Hit("TK006", function.node, whole_function=True)


def _path_text(
    model: FileModel, node: ast.AST, env: dict[str, ast.expr], depth: int = 0
) -> str | None:
    """The repo-relative path an expression builds from string constants, or ``None``."""
    if depth > 8:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return _path_text(model, env[node.id], env, depth + 1)
        if node.id in model.module_env and node.id not in env:
            return _path_text(model, model.module_env[node.id], {}, depth + 1)
        return ""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _path_text(model, node.left, env, depth + 1)
        right = _path_text(model, node.right, env, depth + 1)
        if left is None or right is None:
            return None
        return "/".join(part for part in (left, right) if part)
    if isinstance(node, ast.Call):
        terminal = _terminal(node.func)
        if terminal in ("Path", "PurePath", "join", "joinpath"):
            parts = [_path_text(model, arg, env, depth + 1) for arg in node.args]
            if isinstance(node.func, ast.Attribute) and terminal == "joinpath":
                parts.insert(0, _path_text(model, node.func.value, env, depth + 1))
            if any(part is None for part in parts):
                return None
            return "/".join(part for part in parts if part)
        if terminal in ("resolve", "absolute") and isinstance(node.func, ast.Attribute):
            return _path_text(model, node.func.value, env, depth + 1)
        return "" if terminal in ("cwd", "getcwd") else None
    if isinstance(node, ast.Attribute) and node.attr in ("parent", "parents"):
        return ""
    if isinstance(node, ast.Subscript):
        return _path_text(model, node.value, env, depth + 1)
    return None


def _md_path(
    model: FileModel, node: ast.AST, env: dict[str, ast.expr], tmp: set[str]
) -> str | None:
    if _is_tmpish(node, tmp):
        return None
    if isinstance(node, ast.Name) and node.id in env and _is_tmpish(env[node.id], tmp):
        return None
    text = _path_text(model, node, env)
    if not text or not text.lower().endswith(".md"):
        return None
    if "fixtures/" in text or text.startswith("fixtures"):
        return None
    return text.lstrip("./") if text.startswith("./") else text


def _reads_files(function: Function) -> bool:
    for node in function.nodes:
        if isinstance(node, ast.Call):
            terminal = _terminal(node.func)
            if terminal in _READ_ATTRS or (
                isinstance(node.func, ast.Name) and node.func.id == "open"
            ):
                return True
    return False


def _doc_reads(
    model: FileModel, function: Function | None, nodes: Iterable[ast.AST], env, tmp
) -> Iterator[tuple[ast.Call, str]]:
    reading_helpers = model.reading_helpers
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        terminal = _terminal(func)
        target: ast.AST | None = None
        if isinstance(func, ast.Attribute) and terminal in _READ_ATTRS:
            target = func.value
        elif (isinstance(func, ast.Name) and func.id == "open") or model.resolve(
            func
        ) in ("io.open", "codecs.open"):
            target = node.args[0] if node.args else None
        elif isinstance(func, ast.Name) and func.id in reading_helpers:
            for arg in node.args:
                doc = _md_path(model, arg, env, tmp)
                if doc:
                    yield node, doc
            continue
        if target is None:
            continue
        doc = _md_path(model, target, env, tmp)
        if doc:
            yield node, doc


def _consumer_defect(
    row: DocConsumer, position: int | None, keyword: str | None
) -> str | None:
    function = row.function
    params = [a.arg for a in (*function.args.posonlyargs, *function.args.args)]
    param = (
        keyword
        if keyword
        else (
            params[position]
            if position is not None and position < len(params)
            else None
        )
    )
    body = [
        stmt
        for stmt in function.body
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
    ]
    if (
        len(body) == 1
        and isinstance(body[0], ast.Return)
        and isinstance(body[0].value, ast.Name)
        and body[0].value.id == param
    ):
        return f"the registered consumer {row.entry_point} returns its argument"
    if body and all(
        (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and (
                (_dotted(stmt.value.func) or "").startswith(
                    ("logging.", "logger.", "log.")
                )
                or _terminal(stmt.value.func) == "print"
            )
        )
        or (
            isinstance(stmt, ast.Return)
            and (
                stmt.value is None
                or (isinstance(stmt.value, ast.Constant) and stmt.value.value is None)
            )
        )
        for stmt in body
    ):
        return f"the registered consumer {row.entry_point} only logs"
    if len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None:
        dotted = {
            (_dotted(node.func) or "")
            for node in ast.walk(body[0].value)
            if isinstance(node, ast.Call)
        }
        if any(name.startswith("hashlib.") for name in dotted):
            return f"the registered consumer {row.entry_point} only hashes"
    used = {
        node.id
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    }
    if param is None or param not in used:
        return (
            f"the registered consumer {row.entry_point} ignores its document argument"
        )
    return None


def _asserted(model: FileModel, function: Function, call: ast.Call) -> bool:
    node: ast.AST | None = call
    while node is not None and node is not function.node:
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            return any(targets & _names(a.test) for a in _assert_nodes(function))
        node = model.parent.get(id(node))
    return False


def _consumer_verdict(
    model: FileModel, function: Function, doc: str, doc_names: set[str], read: ast.Call
) -> str | None:
    """``None`` when a registered consumer of ``doc`` is driven and asserted, else why not."""
    rows = model.settings.consumers_for(doc)
    if not rows:
        return f"no [[doc_consumers]] row declares a consumer for {doc}"
    reasons = []
    for row in rows:
        name = row.function.name
        for call in model.function_calls(function):
            if _terminal(call.func) != name:
                continue
            position = keyword = None
            for index, arg in enumerate(call.args):
                if arg is read or _names(arg) & doc_names or read in ast.walk(arg):
                    position = index
            for kw in call.keywords:
                if kw.value is read or _names(kw.value) & doc_names:
                    keyword = kw.arg
            if position is None and keyword is None:
                reasons.append(f"the call to {row.entry_point} does not pass {doc}")
                continue
            defect = _consumer_defect(row, position, keyword)
            if defect:
                reasons.append(defect)
                continue
            if not _asserted(model, function, call):
                reasons.append(f"the result of {row.entry_point} is never asserted")
                continue
            return None
    return (
        reasons[0]
        if reasons
        else f"{doc} is read but its consumer {rows[0].entry_point} is never called"
    )


@check
def _tk007_doc_reads(model: FileModel) -> Iterator[Hit]:
    for function in model.functions:
        if not (function.is_test or function.is_fixture):
            continue
        env = _local_bindings(function)
        tmp = _tmp_names(function, env)
        for read, doc in _doc_reads(
            model, function, model.function_body_nodes(function), env, tmp
        ):
            doc_names = {
                name
                for name, value in env.items()
                if read in ast.walk(value) or _md_path(model, value, env, tmp) == doc
            }
            verdict = _consumer_verdict(model, function, doc, doc_names, read)
            if verdict:
                yield Hit("TK007", read, detail=verdict)
    module_nodes = [
        node
        for stmt in model.tree.body
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for node in ast.walk(stmt)
    ]
    for read, doc in _doc_reads(model, None, module_nodes, {}, set()):
        yield Hit(
            "TK007",
            read,
            detail=f"{doc} is read at module level, where no consumer is driven",
        )


_MODULE_IO_ATTRS = frozenset(
    {
        "read_text",
        "read_bytes",
        "rglob",
        "glob",
        "iterdir",
        "exec_module",
        "load_module",
        "open",
    }
)
_MODULE_IO_CALLS = frozenset(
    {
        "open",
        "os.walk",
        "os.listdir",
        "os.scandir",
        "glob.glob",
        "glob.iglob",
        "importlib.util.spec_from_file_location",
        "importlib.util.module_from_spec",
        "runpy.run_path",
        "json.load",
        "tomllib.load",
    }
)


def _module_level_nodes(model: FileModel) -> Iterator[ast.AST]:
    def visit(stmts: Iterable[ast.stmt]) -> Iterator[ast.AST]:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for decorator in stmt.decorator_list:
                    yield from ast.walk(decorator)
                for default in (*stmt.args.defaults, *stmt.args.kw_defaults):
                    if default is not None:
                        yield from ast.walk(default)
            elif isinstance(stmt, ast.ClassDef):
                for decorator in stmt.decorator_list:
                    yield from ast.walk(decorator)
                yield from visit(stmt.body)
            elif isinstance(stmt, ast.If) and _is_main_guard(stmt):
                continue
            else:
                yield from ast.walk(stmt)

    yield from visit(model.tree.body)


def _is_main_guard(stmt: ast.If) -> bool:
    test = stmt.test
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
    )


@check
def _tk008_module_level_io(model: FileModel) -> Iterator[Hit]:
    for node in _module_level_nodes(model):
        if not isinstance(node, ast.Call):
            continue
        dotted = model.resolve(node.func) or ""
        terminal = _terminal(node.func)
        spawn = (
            dotted.split(".")[0] == "subprocess"
            and terminal in astgate.BANNED_ATTRIBUTES["subprocess"]
        )
        if (
            dotted in _MODULE_IO_CALLS
            or spawn
            or (
                isinstance(node.func, ast.Attribute)
                and terminal in _MODULE_IO_ATTRS
                and dotted not in ("os.path.join",)
            )
        ):
            yield Hit("TK008", node)


def _home_read(model: FileModel, node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        dotted = model.resolve(node.func) or ""
        terminal = _terminal(node.func)
        if (
            dotted in ("pathlib.Path.home", "Path.home", "os.path.expanduser")
            or terminal == "expanduser"
        ):
            return True
        if (
            dotted in ("os.environ.get", "os.getenv")
            and _const_str(node.args[0] if node.args else None) in astgate.HOME_ENV_KEYS
        ):
            return True
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        return (
            _dotted(node.value) == "os.environ"
            and _const_str(node.slice) in astgate.HOME_ENV_KEYS
        )
    return False


def _redirects_home(model: FileModel) -> bool:
    for node in model.all_nodes:
        if (
            isinstance(node, ast.Call)
            and _terminal(node.func) == "setenv"
            and _const_str(node.args[0] if node.args else None) in astgate.HOME_ENV_KEYS
        ):
            return True
        if isinstance(node, ast.Dict) and any(
            _const_str(key) in astgate.HOME_ENV_KEYS for key in node.keys
        ):
            return True
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Store)
            and _const_str(node.slice) in astgate.HOME_ENV_KEYS
        ):
            return True
        if isinstance(node, ast.Name) and node.id == "isolated_home":
            return True
        if isinstance(node, ast.arg) and node.arg == "isolated_home":
            return True
    return False


@check
def _tk009_home(model: FileModel) -> Iterator[Hit]:
    hits = [node for node in model.all_nodes if _home_read(model, node)]
    if hits and not _redirects_home(model):
        for node in hits:
            yield Hit("TK009", node)


def _node_at(model: FileModel, line: int, col: int) -> ast.AST:
    node = model.positions.get((line, col))
    if node is not None:
        return node
    raise LintEvaluationError(
        f"{model.relpath}:{line}:{col}: astgate reported a position with no node"
    )


@check
def _tk010_raw_spawn(model: FileModel) -> Iterator[Hit]:
    visitor = astgate._Visitor(model.path, set())
    visitor.visit(model.tree)
    for violation in visitor.violations:
        yield Hit(
            "TK010",
            _node_at(model, violation.line, violation.col),
            detail=violation.symbol,
        )


@check
def _tk011_ambient(model: FileModel) -> Iterator[Hit]:
    for violation in astgate.check_ambient_state(model.tree, model.path, set()):
        yield Hit(
            "TK011",
            _node_at(model, violation.line, violation.col),
            detail=violation.detail,
        )


def _is_enumeration(model: FileModel, node: ast.AST, tmp: set[str]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    dotted = model.resolve(node.func) or ""
    terminal = _terminal(node.func)
    if dotted in _ENUM_CALLS:
        receiver: ast.AST | None = node.args[0] if node.args else None
    elif (
        isinstance(node.func, ast.Attribute)
        and terminal in _ENUM_ATTRS
        and not dotted.startswith(("os.", "glob."))
    ):
        receiver = node.func.value
    elif _is_git_call(model, node, frozenset({"ls-files", "ls-tree", "grep"})):
        cwd = next((kw.value for kw in node.keywords if kw.arg == "cwd"), None)
        return cwd is None or not _is_tmpish(cwd, tmp)
    else:
        return False
    if receiver is not None and _is_tmpish(receiver, tmp):
        return False
    texts = [_const_str(arg) or "" for arg in node.args]
    if receiver is not None:
        texts.append(_path_text(model, receiver, {}) or "")
    return not any("fixture" in text or "testdata" in text for text in texts)


def _enumerates(
    model: FileModel, node: ast.AST, enum_names: set[str], tmp: set[str]
) -> bool:
    for sub in ast.walk(node):
        if _is_enumeration(model, sub, tmp):
            return True
        if isinstance(sub, ast.Name) and sub.id in enum_names:
            return True
    return False


def _closure_of_enumerations(
    model: FileModel,
    sources: list[tuple[str, ast.expr]],
    names: set[str],
    tmp: set[str],
) -> set[str]:
    changed = True
    while changed:
        changed = False
        for name, value in sources:
            if name not in names and _enumerates(model, value, names, tmp):
                names.add(name)
                changed = True
    return names


def _enum_names(
    model: FileModel,
    function: Function | None,
    bound: dict[str, ast.expr],
    tmp: set[str],
) -> set[str]:
    names = set(model.module_enum_names) | set(model.enumeration_helpers)
    return _closure_of_enumerations(model, list(bound.items()), names, tmp)


def _is_constant_name(node: ast.AST) -> bool:
    terminal = (
        node.attr
        if isinstance(node, ast.Attribute)
        else node.id
        if isinstance(node, ast.Name)
        else ""
    )
    return (
        len(terminal) > 1 and terminal.isupper() and any(c.isalpha() for c in terminal)
    )


def _absence_assert(assert_node: ast.Assert, string_probe: bool) -> bool:
    test = assert_node.test
    if isinstance(test, ast.Compare) and any(
        isinstance(op, ast.NotIn) for op in test.ops
    ):
        return _const_str(test.left) is not None or isinstance(test.left, ast.Name)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return string_probe
    if isinstance(test, ast.Compare) and any(
        isinstance(c, (ast.List, ast.Tuple, ast.Set)) and not getattr(c, "elts", None)
        for c in test.comparators
    ):
        return string_probe
    return False


def _string_probe(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Compare) and any(
            isinstance(op, (ast.In, ast.NotIn)) for op in sub.ops
        ):
            if _const_str(sub.left) is not None:
                return True
        if isinstance(sub, ast.Call) and _terminal(sub.func) in (
            "search",
            "findall",
            "match",
            "fullmatch",
        ):
            return True
    return False


def _classify_tree_assert(
    model: FileModel,
    asserts: list[ast.Assert],
    scope: ast.AST,
    enum_names: set[str],
    tmp: set[str],
) -> str:
    for node in asserts:
        test = node.test
        if isinstance(test, ast.Compare) and any(
            isinstance(op, (ast.Eq, ast.NotEq)) for op in test.ops
        ):
            sides = [test.left, *test.comparators]
            if any(_enumerates(model, side, enum_names, tmp) for side in sides) and any(
                any(_is_constant_name(sub) for sub in ast.walk(side)) for side in sides
            ):
                return "TK015"
    probe = _string_probe(scope)
    if any(_absence_assert(node, probe) for node in asserts) and probe:
        return "TK014"
    return "TK012"


def _loop_asserts(
    model: FileModel, function: Function, loop: ast.For | ast.AsyncFor
) -> list[ast.Assert]:
    inside = [node for node in ast.walk(loop) if isinstance(node, ast.Assert)]
    if inside:
        return inside
    appended = {
        _dotted(node.func.value)
        for node in ast.walk(loop)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("append", "add", "extend")
    }
    appended.discard(None)
    return [a for a in _assert_nodes(function) if _names(a.test) & appended]


def _parametrize_values(model: FileModel, marker: ast.expr) -> ast.expr | None:
    if not isinstance(marker, ast.Call):
        return None
    if len(marker.args) >= 2:
        return marker.args[1]
    return next((kw.value for kw in marker.keywords if kw.arg == "argvalues"), None)


@check
def _tk012_tree_enumeration(model: FileModel) -> Iterator[Hit]:
    for function in model.functions:
        if not function.is_test:
            continue
        bound = _local_bindings(function)
        tmp = _tmp_names(function, bound)
        enum_names = _enum_names(model, function, bound, tmp)
        asserts = _assert_nodes(function)
        reported: set[int] = set()
        for node in model.function_body_nodes(function):
            if isinstance(node, (ast.For, ast.AsyncFor)) and _enumerates(
                model, node.iter, enum_names, tmp
            ):
                loop_asserts = _loop_asserts(model, function, node)
                if loop_asserts:
                    reported.add(node.lineno)
                    yield Hit(
                        _classify_tree_assert(
                            model, loop_asserts, node, enum_names, tmp
                        ),
                        node,
                    )
            elif isinstance(
                node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
            ):
                if node.lineno in reported or not any(
                    _enumerates(model, gen.iter, enum_names, tmp)
                    for gen in node.generators
                ):
                    continue
                related = [a for a in asserts if node in ast.walk(a.test)]
                site: ast.AST = node
                if not related:
                    holder = model.parent.get(id(node))
                    while holder is not None and not isinstance(holder, ast.stmt):
                        holder = model.parent.get(id(holder))
                    if isinstance(holder, ast.Assign):
                        targets = {
                            t.id for t in holder.targets if isinstance(t, ast.Name)
                        }
                        related = [a for a in asserts if _names(a.test) & targets]
                        site = related[0] if related else node
                if related:
                    reported.add(node.lineno)
                    yield Hit(
                        _classify_tree_assert(model, related, node, enum_names, tmp),
                        site,
                    )
        for name, marker in _markers(model, function.node.decorator_list):
            values = (
                _parametrize_values(model, marker) if name == "parametrize" else None
            )
            if values is None or not asserts:
                continue
            if _enumerates(model, values, enum_names, set()):
                yield Hit(
                    _classify_tree_assert(
                        model, asserts, function.node, enum_names, tmp
                    ),
                    marker,
                )
            elif (
                _literal_paths(values) > 5
                and _string_probe(function.node)
                and any(_absence_assert(a, True) for a in asserts)
            ):
                yield Hit("TK014", marker)


def _literal_paths(values: ast.expr) -> int:
    if not isinstance(values, (ast.List, ast.Tuple)):
        return 0
    count = 0
    for element in values.elts:
        text = _const_str(element)
        if isinstance(element, ast.Call) and _terminal(element.func) in (
            "Path",
            "PurePath",
        ):
            count += 1
        elif isinstance(element, ast.BinOp) and isinstance(element.op, ast.Div):
            count += 1
        elif text is not None and ("/" in text or re.search(r"\.\w{1,5}$", text)):
            count += 1
    return count


def _static_len(model: FileModel, values: ast.expr | None) -> int | None:
    if values is None:
        return None
    if isinstance(values, ast.Name) and values.id in model.module_env:
        values = model.module_env[values.id]
    if isinstance(values, (ast.List, ast.Tuple, ast.Set)):
        if any(isinstance(element, ast.Starred) for element in values.elts):
            return None
        return len(values.elts)
    if isinstance(values, ast.Call) and _terminal(values.func) == "range":
        numbers = [_number(arg) for arg in values.args]
        if numbers and all(n is not None for n in numbers):
            return len(range(*(int(n) for n in numbers)))  # type: ignore[arg-type]
    return None


def static_case_count(model: FileModel, function: Function) -> int | None:
    """The product of the function's literal parametrize sizes; ``None`` when one is unknown."""
    product = 1
    for name, marker in _all_markers(model, function):
        if name != "parametrize":
            continue
        size = _static_len(model, _parametrize_values(model, marker))
        if size is None:
            return None
        product *= size
    return product


def is_exhaustive(model: FileModel, function: Function) -> bool:
    return any(name == "exhaustive" for name, _ in _all_markers(model, function))


@check
def _tk013_case_count(model: FileModel) -> Iterator[Hit]:
    cap = model.settings.case_cap
    for function in model.functions:
        if not function.is_test or is_exhaustive(model, function):
            continue
        count = static_case_count(model, function)
        if count is not None and count > cap:
            yield Hit(
                "TK013",
                function.node,
                detail=f"{count} cases, cap {cap}",
                whole_function=True,
            )


@check
def _tk016_boilerplate(model: FileModel) -> Iterator[Hit]:
    for stmt in model.tree.body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            value = stmt.value
            if (
                value is not None
                and "__file__" in _names(value)
                and any(
                    isinstance(t, ast.Name)
                    and re.search(r"ROOT|REPO", t.id, re.IGNORECASE)
                    for t in targets
                )
            ):
                yield Hit("TK016", stmt)
    for call in model.calls:
        dotted = model.resolve(call.func) or ""
        if (
            dotted == "sys.path.insert"
            or _terminal(call.func) == "spec_from_file_location"
        ):
            yield Hit("TK016", call)


def _literal_only(node: ast.AST, literal_names: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if not (isinstance(sub.func, ast.Name) and sub.func.id in _BUILTIN_NAMES):
                return False
        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            if sub.id not in literal_names and sub.id not in _BUILTIN_NAMES:
                return False
        elif isinstance(
            sub, (ast.Lambda, ast.Await, ast.Yield, ast.YieldFrom, ast.comprehension)
        ):
            return False
    return True


@check
def _tk017_literal_tautology(model: FileModel) -> Iterator[Hit]:
    shadowed = (
        set(model.module_env)
        | set(model.symbol_aliases)
        | set(model.module_aliases)
        | {f.node.name for f in model.functions}
    )
    for function in model.functions:
        if not function.is_test or function.params or function.node.decorator_list:
            continue
        asserts = _assert_nodes(function)
        if not asserts:
            continue
        literal_names: set[str] = set()
        clean = True
        for stmt in function.node.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            if isinstance(stmt, ast.Assign) and all(
                isinstance(t, ast.Name) for t in stmt.targets
            ):
                if not _literal_only(stmt.value, literal_names):
                    clean = False
                    break
                literal_names |= {t.id for t in stmt.targets}  # type: ignore[union-attr]
            elif isinstance(stmt, ast.Assert):
                if not _literal_only(stmt, literal_names):
                    clean = False
                    break
            else:
                clean = False
                break
        if clean and not (_names(function.node) & shadowed - literal_names):
            yield Hit("TK017", function.node, whole_function=True)


@check
def _tk018_wall_clock(model: FileModel) -> Iterator[Hit]:
    floor = model.settings.min_literal_timeout_s
    detail = f"configured floor [tool.fleet-testkit.lint] min_literal_timeout_s = {_number_text(floor)}"
    for call in model.calls:
        for keyword in call.keywords:
            value = _number(keyword.value)
            if keyword.arg in _TIMEOUT_KEYWORDS and value is not None and value < floor:
                yield Hit(
                    "TK018", call, detail=f"timeout {_number_text(value)} s; {detail}"
                )
        if (
            isinstance(call.func, ast.Attribute)
            and call.func.attr in ("wait", "join")
            and len(call.args) == 1
        ):
            value = _number(call.args[0])
            if value is not None and value < floor:
                yield Hit(
                    "TK018", call, detail=f"timeout {_number_text(value)} s; {detail}"
                )
    for function in model.functions:
        bound = _local_bindings(function)
        clock_names = {
            name
            for name, value in bound.items()
            if isinstance(value, ast.Call) and model.resolve(value.func) in _CLOCKS
        }

        def clocky(node: ast.AST) -> bool:
            return any(
                (isinstance(sub, ast.Call) and model.resolve(sub.func) in _CLOCKS)
                or (isinstance(sub, ast.Name) and sub.id in clock_names)
                for sub in ast.walk(node)
            )

        elapsed = {
            name
            for name, value in bound.items()
            if any(
                isinstance(sub, ast.BinOp)
                and isinstance(sub.op, ast.Sub)
                and clocky(sub)
                for sub in ast.walk(value)
            )
        }
        for node in _assert_nodes(function):
            if any(
                (
                    isinstance(sub, ast.BinOp)
                    and isinstance(sub.op, ast.Sub)
                    and clocky(sub)
                )
                or (isinstance(sub, ast.Name) and sub.id in elapsed)
                or (isinstance(sub, ast.Call) and model.resolve(sub.func) in _CLOCKS)
                for sub in ast.walk(node.test)
            ):
                yield Hit(
                    "TK018", node, detail=f"elapsed wall-clock assertion; {detail}"
                )


def _allow_comments(source: str) -> dict[int, str]:
    """Line number to reason for every ``# fleet-testkit: allow`` comment token."""
    if "fleet-testkit:" not in source:
        return {}
    found: dict[int, str] = {}
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, SyntaxError):
        return {}
    for token in tokens:
        if token.type != tokenize.COMMENT:
            continue
        match = ALLOW_MARKER.search(token.string)
        if match:
            rest = re.split(r"\s#", match.group("rest"), maxsplit=1)[0]
            found[token.start[0]] = rest.strip(" \t:-,—–")
    return found


def _span(hit: Hit) -> tuple[int, int]:
    node = hit.node
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        start = min([d.lineno for d in node.decorator_list] + [node.lineno])
        end = node.body[0].lineno - 1 if node.body else node.lineno
        return start, max(end, node.lineno)
    return node.lineno, getattr(node, "end_lineno", node.lineno) or node.lineno


def _relpath(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def lint_source(
    source: str, relpath: str, settings: Settings, path: Path | None = None
) -> list[Violation]:
    started = time.perf_counter()
    try:
        model = FileModel.build(
            path or settings.root / relpath, relpath, source, settings
        )
    except (SyntaxError, ValueError) as exc:
        raise LintEvaluationError(f"{relpath}: cannot parse: {exc}") from exc
    allows = _allow_comments(source)
    violations: list[Violation] = []
    for line, reason in sorted(allows.items()):
        if not reason:
            violations.append(
                Violation(
                    "TK000",
                    relpath,
                    line,
                    0,
                    model.owner_of(_line_node(model, line)),
                    "",
                )
            )
    for run in CHECKS:
        for hit in run(model):
            start, end = _span(hit)
            if any(allows.get(n) for n in range(start, end + 1)):
                continue
            node = hit.node
            qualname = model.def_qualname.get(id(node)) or model.owner_of(node)
            text = "" if hit.whole_function else model.segment(node)
            violations.append(
                Violation(
                    hit.rule,
                    relpath,
                    node.lineno,
                    node.col_offset,
                    qualname,
                    text,
                    hit.detail,
                )
            )
    if time.perf_counter() - started > settings.budget_s:
        raise LintEvaluationError(
            f"{relpath}: lint exceeded its {settings.budget_s} s budget ([tool.fleet-testkit.lint] budget_s)"
        )
    return _number_occurrences(violations)


def _line_node(model: FileModel, line: int) -> ast.AST:
    best: ast.AST = model.tree
    for node in model.all_nodes:
        if getattr(node, "lineno", None) == line:
            return node
        if getattr(node, "lineno", 0) <= line <= (getattr(node, "end_lineno", 0) or 0):
            best = node
    return best


def _number_occurrences(violations: list[Violation]) -> list[Violation]:
    seen: dict[tuple[str, str], int] = {}
    numbered = []
    unique = {(v.rule, v.line, v.col, v.detail): v for v in violations}
    for violation in sorted(unique.values(), key=lambda v: (v.line, v.col, v.rule)):
        key = (violation.rule, violation.fingerprint)
        seen[key] = seen.get(key, 0) + 1
        numbered.append(
            Violation(
                violation.rule,
                violation.path,
                violation.line,
                violation.col,
                violation.qualname,
                violation.text,
                violation.detail,
                seen[key],
            )
        )
    return numbered


def lint_file(path: Path, settings: Settings) -> list[Violation]:
    relpath = _relpath(settings.root, path)
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise LintEvaluationError(f"{relpath}: cannot read: {exc}") from exc
    return lint_source(source, relpath, settings, path)


def is_test_file(path: Path) -> bool:
    return bool(TEST_FILE.match(path.name))


def default_targets(root: Path) -> list[str]:
    pyproject = _read_toml(root / "pyproject.toml")
    testpaths = (
        pyproject.get("tool", {})
        .get("pytest", {})
        .get("ini_options", {})
        .get("testpaths")
    )
    return list(testpaths) if testpaths else ["tests"]


def iter_test_files(root: Path, targets: Sequence[str]) -> Iterator[Path]:
    for target in targets:
        path = (root / target) if not Path(target).is_absolute() else Path(target)
        if path.is_dir():
            for candidate in sorted(path.rglob("*.py")):
                if is_test_file(candidate) and not (
                    set(candidate.relative_to(path).parts[:-1]) & SKIP_DIRS
                ):
                    yield candidate
        elif path.suffix == ".py":
            yield path


def lint_paths(
    root: Path, targets: Sequence[str], settings: Settings | None = None
) -> list[Violation]:
    """Every violation in the test files under ``targets``, ignoring any baseline."""
    settings = settings or load_settings(root)
    violations: list[Violation] = []
    for path in iter_test_files(settings.root, targets):
        if not path.exists():
            continue
        violations.extend(lint_file(path, settings))
    return violations


def _err(message: str) -> None:
    print(message, file=sys.stderr)


def _base_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--root", default=".", help="repository root (default: cwd)")
    return parser


def _load_baseline(args: argparse.Namespace, root: Path) -> frozenset[str]:
    if args.no_baseline:
        return frozenset()
    name = settings_mod.load(root).baseline_file
    if args.baseline_ref:
        return baseline_mod.load_ref(root, args.baseline_ref, name)
    path = Path(args.baseline) if args.baseline else root / name
    return baseline_mod.load(path)


def _check_main(argv: Sequence[str]) -> int:
    parser = _base_parser("fleet-testkit-lint")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--baseline",
        help="baseline file (default: the table's baseline_file under the root)",
    )
    source.add_argument(
        "--baseline-ref", help="read the baseline committed at this git ref instead"
    )
    source.add_argument(
        "--no-baseline", action="store_true", help="report every violation"
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="print per-rule counts and the TID251 handoff",
    )
    parser.add_argument(
        "paths", nargs="*", help="test files or directories (default: testpaths)"
    )
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        settings = load_settings(root)
        known = _load_baseline(args, root)
        violations = lint_paths(root, args.paths or default_targets(root), settings)
    except (LintEvaluationError, baseline_mod.BaselineError) as exc:
        _err(f"fleet-testkit-lint: evaluation error: {exc}")
        return 2
    new = [v for v in violations if v.baseline_line not in known]
    for violation in new:
        _err(violation.render())
    if args.report:
        _print_report(violations, known)
    if new:
        _err(
            f"\n{len(new)} test-lint violation(s) outside the baseline. Fix each as its message "
            "says, or mark a reviewed line `# fleet-testkit: allow <reason>`. The baseline only "
            "shrinks: never add a line to it."
        )
        return 1
    return 0


def _print_report(violations: Sequence[Violation], known: frozenset[str]) -> None:
    current: dict[str, int] = {rule: 0 for rule in RULES}
    for violation in violations:
        current[violation.rule] += 1
    baselined: dict[str, int] = {rule: 0 for rule in RULES}
    for line in known:
        rule = baseline_mod.rule_of(line)
        baselined[rule] = baselined.get(rule, 0) + 1
    print(f"{'rule':<6} {'found':>7} {'baseline':>9}  summary")
    for rule_id, rule in RULES.items():
        print(
            f"{rule_id:<6} {current[rule_id]:>7} {baselined.get(rule_id, 0):>9}  {rule.summary}"
        )
    print(f"{'total':<6} {sum(current.values()):>7} {len(known):>9}")
    for rule_id, rule in RULES.items():
        if rule.tid251 and baselined.get(rule_id, 0) == 0 and current[rule_id] == 0:
            print(
                f"\n{rule_id} has reached zero: add this to [tool.ruff.lint.flake8-tidy-imports.banned-api]"
            )
            print(
                "(scope it to test paths with per-file-ignores) and retire the rule from fleet_testkit.lint:"
            )
            for name in rule.tid251:
                print(f'"{name}".msg = "{rule.fix}"')


def _baseline_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="fleet-testkit-lint baseline")
    sub = parser.add_subparsers(dest="command", required=True)
    seed = sub.add_parser("seed", help="write the first baseline from the current tree")
    seed.add_argument("--root", default=".")
    seed.add_argument(
        "--cases",
        help="collection-time lines from `pytest --collect-only --testkit-lint-cases-out`",
    )
    seed.add_argument("paths", nargs="*")
    prune = sub.add_parser(
        "prune", help="remove lines whose violation no longer exists"
    )
    prune.add_argument("--root", default=".")
    prune.add_argument("paths", nargs="*", help="limit the prune to these files")
    compare = sub.add_parser(
        "compare", help="fail on any line absent from another tree's baseline"
    )
    compare.add_argument("--root", default=".")
    compare.add_argument(
        "--against", required=True, help="git ref whose baseline is the reference"
    )
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        path = root / settings_mod.load(root).baseline_file
        if args.command == "seed":
            return _seed(root, path, args)
        if args.command == "prune":
            return _prune(root, path, args.paths)
        return _compare(root, path, args.against)
    except (
        LintEvaluationError,
        baseline_mod.BaselineError,
        settings_mod.SettingsError,
    ) as exc:
        _err(f"fleet-testkit-lint: evaluation error: {exc}")
        return 2


def _seed(root: Path, path: Path, args: argparse.Namespace) -> int:
    if path.exists():
        _err(
            f"{path} exists: the baseline is seeded once and then only shrinks (use `baseline prune`)."
        )
        return 2
    lines = {
        v.baseline_line for v in lint_paths(root, args.paths or default_targets(root))
    }
    if args.cases:
        lines |= baseline_mod.parse(
            Path(args.cases).read_text(encoding="utf-8"), args.cases
        )
    baseline_mod.write(path, lines)
    print(f"seeded {path} with {len(lines)} line(s)")
    return 0


def _still_over_cap(root: Path, line: str, settings: Settings) -> bool:
    """A collection-time TK013 line stays while its function exists and is not provably under the cap."""
    relpath = baseline_mod.path_of(line)
    file = root / relpath
    if not file.is_file():
        return False
    model = FileModel.build(file, relpath, file.read_text(encoding="utf-8"), settings)
    fingerprint = line.split("\t")[2]
    for function in model.functions:
        probe = Violation("TK013", relpath, 0, 0, function.qualname, "")
        if probe.fingerprint == fingerprint:
            if is_exhaustive(model, function):
                return False
            count = static_case_count(model, function)
            return count is None or count > settings.case_cap
    return False


def _prune(root: Path, path: Path, paths: Sequence[str]) -> int:
    known = baseline_mod.load(path)
    settings = load_settings(root)
    scope = {Path(p).as_posix() for p in paths}
    in_scope = [
        line for line in known if not scope or baseline_mod.path_of(line) in scope
    ]
    files = sorted({baseline_mod.path_of(line) for line in in_scope})
    live = {
        v.baseline_line
        for v in lint_paths(root, [f for f in files if (root / f).is_file()], settings)
    }
    keep = set(known) - set(in_scope)
    for line in in_scope:
        if line in live or (
            baseline_mod.rule_of(line) == "TK013"
            and _still_over_cap(root, line, settings)
        ):
            keep.add(line)
    assert keep <= known
    baseline_mod.write(path, keep)
    print(f"pruned {len(known) - len(keep)} line(s); {len(keep)} remain")
    return 0


def _compare(root: Path, path: Path, ref: str) -> int:
    current = baseline_mod.load(path)
    reference = baseline_mod.load_ref(root, ref, path.relative_to(root).as_posix())
    extra = baseline_mod.added(current, reference)
    for line in extra:
        _err(line)
    if extra:
        _err(
            f"\n{len(extra)} baseline line(s) absent from {ref}'s baseline. The baseline only "
            "shrinks: fix the violation instead of recording it."
        )
        return 1
    return 0


def _check_config_main(argv: Sequence[str]) -> int:
    args = _base_parser("fleet-testkit-lint check-config").parse_args(argv)
    try:
        settings = load_settings(Path(args.root))
    except LintEvaluationError as exc:
        _err(f"fleet-testkit-lint: evaluation error: {exc}")
        return 2
    print(f"{len(settings.doc_consumers)} [[doc_consumers]] row(s) resolve")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["baseline"]:
        return _baseline_main(argv[1:])
    if argv[:1] == ["check-config"]:
        return _check_config_main(argv[1:])
    if argv[:1] == ["check"]:
        argv = argv[1:]
    return _check_main(argv)


if __name__ == "__main__":
    sys.exit(main())
