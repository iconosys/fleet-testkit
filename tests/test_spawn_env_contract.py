"""The managed-spawn environment contract.

What a managed child inherits is a CONTRACT, not an accident of which process
happened to call ``fork``. Before the fix the child inherited the SUPERVISOR's
environment -- a snapshot taken when ``client.start_supervisor()`` forked it from
``pytest_configure``, before ``GuardPlugin.start()`` published
``FLEET_TESTKIT_SOCKET``/``FLEET_TESTKIT_RUN_ID`` and before any test body ran. A
variable a test set at runtime was therefore invisible to its own child, and the
child silently ran with the supervisor's value instead of failing.

Every test here is about the contract's OBSERVABLE end: what the child process
reads out of ``os.environ``. None of them inspects the spawn message, because the
message is an implementation detail of how the contract is delivered.
"""

from __future__ import annotations

import ast
import json
import os
import sys
import tracemalloc
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fleet_testkit import client, ledger, spawn
from fleet_testkit.client import ENV_RUN_ID, ENV_SOCKET
from fleet_testkit.ledger import cmd_digest
from fleet_testkit.protocol import SupervisorError

_ECHO = "import os; print(os.environ.get({name!r}, 'UNSET'))"

#: Keys a CPython child adds to its own environment whatever it was handed.
_INTERPRETER_ADDED = {"LC_CTYPE", "__CF_USER_TEXT_ENCODING"}


# ----------------------------------------------------------- the general contract


def test_given_a_variable_set_in_the_test_body_when_a_managed_child_echoes_it_then_the_child_sees_it(
    managed_run, monkeypatch
):
    """The general defect, in its smallest form.

    ``PATH`` is asserted in the SAME child deliberately. Without it, a child that
    printed ``UNSET`` would be indistinguishable from a child that got no
    environment at all; with it, the pre-fix failure is pinned as "a real
    environment, just not this process's".
    """
    monkeypatch.setenv("AIH_FNG9K_MARKER", "set-at-runtime")

    result = managed_run(
        [
            sys.executable,
            "-c",
            "import os; "
            "print(os.environ.get('AIH_FNG9K_MARKER', 'UNSET')); "
            "print(len(os.environ.get('PATH', '')))",
        ]
    )

    marker, path_len = result.stdout.split()[:2]
    assert int(path_len) > 0, (
        "the child received no PATH at all, so this test is not measuring the "
        f"environment contract any more\n{result.stdout}\n{result.stderr}"
    )
    assert marker == "set-at-runtime", (
        "a managed child did not see a variable its own test set one statement "
        f"earlier, while PATH was intact at {path_len} bytes -- a real "
        f"environment, just not this process's\n{result.stdout}\n{result.stderr}"
    )


def test_given_a_managed_child_then_it_sees_the_parents_socket_and_run_id(managed_run):
    """The two variables the incident exemption keys on.

    They are not special-cased anywhere in the fix; they arrive because the fix
    propagates the requester's whole environment. This test is the consumer-facing
    statement of that, and the reason the nested-run exemption now fires.
    """
    parent_socket = os.environ[ENV_SOCKET]
    parent_run_id = os.environ[ENV_RUN_ID]

    result = managed_run(
        [
            sys.executable,
            "-c",
            "import os; "
            f"print(os.environ.get({ENV_SOCKET!r}, 'UNSET')); "
            f"print(os.environ.get({ENV_RUN_ID!r}, 'UNSET'))",
        ]
    )

    child_socket, child_run_id = result.stdout.splitlines()[:2]
    assert child_socket == parent_socket, (
        "the managed child cannot see the enclosing run's supervisor socket, so "
        "the nested-pytest incident exemption can never fire for it"
        f"\n{result.stdout}\n{result.stderr}"
    )
    assert child_run_id == parent_run_id, (
        f"the managed child is attributed to no run\n{result.stdout}\n{result.stderr}"
    )


def test_given_an_explicit_env_then_the_child_sees_exactly_that_mapping(managed_run):
    """An explicit mapping is the child's ENTIRE environment.

    Nothing is injected. The suite's own ``NestedRunner`` depends on this
    -- it pops the socket on purpose so the child is a genuine top-level run -- so
    injecting the two fleet-testkit variables would make the incident refusal's own
    oracle tests unwritable.

    ``LC_CTYPE`` IS DISCOUNTED, and that is a measurement rather than a
    convenience. CPython's own PEP 538 C-locale coercion adds it to a child whose
    environment names no locale: measured 2026-10-04 on this host, a plain
    ``subprocess.run(env={"PATH": ..., "ONLY": "1"})`` with no fleet-testkit in the
    picture produced ``['LC_CTYPE', 'ONLY', 'PATH']``, and
    ``PYTHONCOERCECLOCALE=0`` produced ``['ONLY', 'PATH', 'PYTHONCOERCECLOCALE']``
    while the parent held no ``LC_CTYPE`` at all. So the plan doc's literal oracle
    ``['ONLY', 'PATH']`` is unreachable for ANY CPython child by any route, and
    asserting it would be a statement about the interpreter, not about this
    package. What this package owes the caller is the claim below: every key of the
    mapping arrives, nothing outside it arrives, and in particular neither
    fleet-testkit variable is smuggled in.

    ``__CF_USER_TEXT_ENCODING`` IS DISCOUNTED for the same reason. macOS CoreFoundation
    adds it to its own process: measured 2026-10-15 on macOS (uv CPython 3.14.7), the
    same plain ``subprocess.run`` printed ``['LC_CTYPE', 'ONLY', 'PATH',
    '__CF_USER_TEXT_ENCODING']`` for a CPython child, while ``/usr/bin/env`` given the
    identical mapping printed only ``PATH`` and ``ONLY``.
    """
    result = managed_run(
        [
            sys.executable,
            "-c",
            "import os; print(sorted(os.environ))",
        ],
        env={"PATH": os.environ["PATH"], "ONLY": "1"},
    )

    detail = f"\n{result.stdout}\n{result.stderr}"
    keys = set(ast.literal_eval(result.stdout.strip()))
    assert keys - _INTERPRETER_ADDED == {"ONLY", "PATH"}, (
        f"an explicit env was not passed verbatim{detail}"
    )
    assert ENV_SOCKET not in keys, (
        f"fleet-testkit injected its socket into an explicit env{detail}"
    )
    assert ENV_RUN_ID not in keys, (
        f"fleet-testkit injected its run id into an explicit env{detail}"
    )


def test_given_a_large_requester_environment_then_the_child_sees_it_whole(
    managed_run, monkeypatch
):
    """The spawn message's frame is not truncated.

    ``Conn`` frames newline-delimited JSON with a 64 KiB read chunk and loops to the
    newline, so a 70 KB variable crosses two chunks. That is the specific thing this
    bounds: the fix moves the whole environment over an AF_UNIX stream, and a silent
    truncation there would corrupt a child's configuration rather than fail it.
    """
    monkeypatch.setenv("AIH_FNG9K_BIG", "x" * 70000)

    result = managed_run(
        [
            sys.executable,
            "-c",
            "import os; print(len(os.environ.get('AIH_FNG9K_BIG', '')))",
        ]
    )

    assert result.stdout.strip() == "70000", (
        f"a 70 KB variable did not arrive whole\n{result.stdout}\n{result.stderr}"
    )


# ------------------------------------------------------------- the supervisor guard


def test_given_an_env_less_spawn_message_then_the_supervisor_refuses_it_before_any_intent_record():
    """The guard, and that it is reached BEFORE the side effects.

    The fix is not "the client now sends an environment"; it is "the supervisor can
    never again substitute its own". The absence of a ``spawn_intent`` record is what
    makes that a guard rather than a second code path: ``_op_spawn`` records the
    intent before the payload image is executed, so an intent record for this argv
    would prove the refusal happened downstream of the ledger write and therefore
    downstream of a reachable ``Popen``.

    The PRESENCE of exactly one ``spawn_refused`` record is the other half, and it
    is not decoration (Codex audit round 1, finding 3). ``_op_spawn``'s own comment
    promises that even a spawn killed mid-flight is "attributable rather than
    anonymous"; a refusal that returned before writing anything would have made a
    malformed request the one event in this supervisor's life that left no trace. So
    the refusal records, and the two assertions together say where in the sequence
    it sits: after the attribution, before the intent.
    """
    enclosing = client.require_current()
    argv = [sys.executable, "-c", f"print({uuid.uuid4().hex!r})"]
    raw = client.LeaseClient(enclosing.sock_path, role="worker")
    try:
        with pytest.raises(SupervisorError) as caught:
            raw.spawn(argv, env=None)
    finally:
        raw.close(orderly=True)

    message = str(caught.value)
    assert "environment" in message, message
    assert "spawn.popen" in message, message
    assert "dict(os.environ)" in message, message

    _assert_ledger_is_readable()
    digest = cmd_digest(argv)
    intents = [
        record
        for record in _run_records("spawn_intent")
        if record.get("cmd_digest") == digest
    ]
    assert not intents, (
        "the refusal left a spawn_intent record, so it is downstream of the "
        f"ledger write and a Popen was reachable: {intents}"
    )

    refusals = [
        record
        for record in _run_records("spawn_refused")
        if record.get("cmd_digest") == digest
    ]
    assert len(refusals) == 1, (
        "a refused spawn is the one event this supervisor leaves no trace of, "
        "while _op_spawn promises a killed one stays attributable: expected "
        f"exactly one spawn_refused record for this argv, found {refusals}"
    )
    assert refusals[0].get("reason") == "no_environment", refusals[0]
    assert refusals[0].get("lease_id"), refusals[0]


def test_given_an_explicit_env_with_a_non_str_value_then_spawn_raises_type_error_before_contacting_the_supervisor():
    """``subprocess`` parity for a mapping JSON would coerce.

    The wire layer is ``json.dumps(..., default=str)`` (``protocol.py``), so an
    integer value would have reached the child as the STRING ``"1"`` and the caller
    would never learn that "passed verbatim" was false for it (Codex audit round 1,
    finding 2). ``subprocess.Popen`` raises for the same mapping, and a library that
    advertises ``subprocess`` semantics owes the same refusal rather than a quiet
    best-effort coercion.

    The oracle for "before contacting the supervisor" is the ledger, not a mock: a
    message that reached ``_op_spawn`` would have left either a ``spawn_intent`` or
    -- now that the guard records -- a ``spawn_refused`` record for this argv, so
    the absence of BOTH is what places the check on the client side. Mocking the
    connection would have asserted against our own double instead.
    """
    argv = [sys.executable, "-c", f"print({uuid.uuid4().hex!r})"]

    with pytest.raises(TypeError) as caught:
        spawn.popen(argv, env={"PATH": os.environ["PATH"], "AIH_FNG9K_N": 1})

    message = str(caught.value)
    assert "AIH_FNG9K_N" in message, (
        f"the refusal does not name the offending key, so a caller with a 200-key "
        f"mapping cannot act on it: {message}"
    )

    _assert_ledger_is_readable()
    digest = cmd_digest(argv)
    leaked = [
        record
        for kind in ("spawn_intent", "spawn_refused")
        for record in _run_records(kind)
        if record.get("cmd_digest") == digest
    ]
    assert not leaked, (
        "a message for this argv reached the supervisor, so the type check is not "
        f"upstream of the wire where JSON would have coerced the value: {leaked}"
    )


def test_given_an_explicit_env_with_a_non_str_key_then_spawn_raises_type_error_naming_it():
    """The key half.

    ``subprocess.Popen`` rejects a non-``str`` key as well as a non-``str`` value,
    and ``json.dumps`` is MORE permissive about keys than about values -- it coerces
    an ``int`` key to ``"1"`` without even needing ``default=str``. So the key path
    is the one that would have failed the most silently.
    """
    argv = [sys.executable, "-c", f"print({uuid.uuid4().hex!r})"]

    with pytest.raises(TypeError) as caught:
        spawn.popen(argv, env={"PATH": os.environ["PATH"], 7: "seven"})

    assert "7" in str(caught.value), str(caught.value)


# RESOLVED AT IMPORT, AND THAT IS THE WHOLE POINT. `conftest.isolated_state_dir` is
# an autouse FUNCTION-scoped fixture that repoints FLEET_TESTKIT_STATE_DIR at a
# per-test tmp dir, so `ledger.ledger_dir()` called from inside a test body resolves
# to an empty directory -- while this session's supervisor, forked at
# `pytest_configure` before any fixture ran, keeps writing to the dir in force then.
# Collection happens after configure and before that fixture, so this captures the
# supervisor's ledger dir. Measured 2026-10-04: read from inside the test body, the
# supervisor's `spawn_refused` record was invisible and an ABSENCE assertion over the
# same read passed vacuously -- which is what the first pass's spawn_intent check was
# doing. Hence `_assert_ledger_is_readable` below: an absence claim needs a positive
# control proving the read reaches the file the claim is about.
_SESSION_LEDGER_DIR = ledger.ledger_dir()


@pytest.mark.parametrize("spawn_suffix", [".spawns.ndjson", ".spawns.kept.ndjson"])
def test_ledger_assertions_use_bounded_memory(tmp_path, monkeypatch, spawn_suffix):
    """A long enclosing run must not be materialized just to check one command."""
    run_id = "bounded-history"
    monkeypatch.setenv(ENV_RUN_ID, run_id)
    monkeypatch.setattr(sys.modules[__name__], "_SESSION_LEDGER_DIR", tmp_path)
    book = ledger.Ledger(run_id, tmp_path)
    unrelated = (
        json.dumps(
            {"kind": "spawn", "cmd_digest": "unrelated", "nodeid": "test_history"}
        )
        + "\n"
    )
    refused = {"kind": "spawn_refused", "cmd_digest": "target"}
    intent = {"kind": "spawn_intent", "cmd_digest": "target"}
    book.path.write_text(unrelated * 10000 + json.dumps(refused) + "\n")
    book.path.with_suffix(spawn_suffix).write_text(
        unrelated * 10000 + json.dumps(intent) + "\n"
    )

    tracemalloc.start()
    try:
        refusals = list(_run_records("spawn_refused"))
        intents = list(_run_records("spawn_intent"))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert refusals == [refused]
    assert intents == [intent]
    assert peak < 1024 * 1024, f"ledger assertions retained {peak} bytes of history"


def test_ledger_positive_control_rejects_an_empty_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "_SESSION_LEDGER_DIR", tmp_path)
    with pytest.raises(AssertionError, match="no lease_open record"):
        _assert_ledger_is_readable()


def _file_records(path: Path, fallback: Path | None = None) -> Iterator[dict]:
    """Stream the enclosing run's history instead of retaining the whole suite."""
    try:
        handle = path.open(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        if fallback is not None:
            yield from _file_records(fallback)
        return
    with handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _run_records(kind: str) -> Iterator[dict]:
    """Every record of the given kind in this run's own ledger."""
    book = ledger.Ledger(os.environ[ENV_RUN_ID], _SESSION_LEDGER_DIR)
    for records in (
        _file_records(book.path),
        _file_records(book.spawn_path, book.path.with_suffix(".spawns.kept.ndjson")),
    ):
        for record in records:
            if record.get("kind") == kind:
                yield record


def _assert_ledger_is_readable() -> None:
    """Positive control: prove the read above reaches the supervisor's own ledger.

    Without this, every "no record of kind X exists" assertion in this file is also
    satisfied by reading the wrong path, an unwritten file, or a mistyped run id --
    and it would report the guard as sound in exactly the case where it is not.
    ``lease_open`` is written by ``_op_hello`` for every lease, so this run has at
    least one before any test body runs.
    """
    assert next(_run_records("lease_open"), None), (
        "this run's ledger holds no lease_open record, so the ledger read itself is "
        f"not reaching the supervisor's file ({_SESSION_LEDGER_DIR}) and no absence "
        "assertion below means anything"
    )


# --------------------------------------- the reachability control (3 layers)

_MIDDLE_CONFTEST = """
import os
from pathlib import Path

from fleet_testkit import ledger


def pytest_collection_finish(session):
    # AFTER this run's own configure-time incident check passed on a clean ledger,
    # and BEFORE any test body spawns the inner run. Planting at import time would
    # red THIS run instead of the one under test.
    ledger.Ledger({planted_run_id!r}, Path(os.environ["FLEET_TESTKIT_STATE_DIR"]) / "ledger").append(
        "incident",
        incident_id="fng9k-reachability",
        detected_by="scratch_residue_sweep",
        groups=[{{"pgid": 4242, "nodeid": "tests/test_x.py::t"}}],
        acknowledged=False,
    )
"""

_MIDDLE_TEST = """
import sys

from fleet_testkit import spawn

INNER = {inner!r}


def test_inner_pytest_is_exempt_from_this_runs_incident():
    result = spawn.run(
        [
            sys.executable, "-m", "pytest", "-p", "fleet_testkit", "-q",
            "-p", "no:cacheprovider", "--rootdir", INNER, INNER,
        ]
    )
    detail = (
        "INNER returncode=%r\\n--- INNER STDOUT ---\\n%s\\n--- INNER STDERR ---\\n%s"
        % (result.returncode, result.stdout, result.stderr)
    )
    assert result.returncode == 0, detail
    assert "1 passed" in result.stdout, detail
"""

_MIDDLE_IDENTITY_TEST = """
import os
import sys

from fleet_testkit import client, spawn
from fleet_testkit.client import ENV_RUN_ID

INNER = {inner!r}


def test_inner_pytest_starts_its_own_supervisor():
    result = spawn.run(
        [
            sys.executable, "-m", "pytest", "-p", "fleet_testkit", "-q", "-s",
            "-p", "no:cacheprovider", "--rootdir", INNER, INNER,
        ]
    )
    detail = (
        "INNER returncode=%r\\n--- INNER STDOUT ---\\n%s\\n--- INNER STDERR ---\\n%s"
        % (result.returncode, result.stdout, result.stderr)
    )
    assert result.returncode == 0, detail

    reported = dict(
        line.split("=", 1)
        for line in result.stdout.splitlines()
        if line.startswith("INNER_")
    )
    assert reported, detail
    assert reported["INNER_RUN_ID"] != os.environ[ENV_RUN_ID], (
        "the inner run reused the middle run's run id\\n" + detail
    )
    assert reported["INNER_SUPERVISOR_PID"] != str(
        client.current().supervisor_pid
    ), ("the inner pytest joined the middle run's supervisor\\n" + detail)
"""


def _write_inner(nested, body: str) -> str:
    """A sibling top-level suite with its own pytest.ini and no conftest."""
    inner = nested.root.parent / "inner"
    inner.mkdir(parents=True, exist_ok=True)
    (inner / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (inner / "test_inner.py").write_text(body, encoding="utf-8")
    return str(inner)


def test_given_an_open_incident_planted_mid_run_when_a_test_spawns_a_nested_pytest_then_the_nested_run_is_exempt(
    nested,
):
    """The reachability control, on the MANAGED path.

    Three layers, because a two-layer version cannot have a deterministic red arm:
    the pre-fix inner reads the ledger the SUPERVISOR's environment points at, and
    the supervisor's environment carries whatever ``FLEET_TESTKIT_STATE_DIR`` the
    outer process was LAUNCHED with -- so an incident the outer test planted in a
    dir it set at runtime would be invisible to it, and it would judge itself
    against the HOST ledger instead (peers' state, and planting there would red
    peers' runs). The MIDDLE run is launched with its private state dir in its
    environment from the start, so its supervisor and its managed children agree
    on which ledger is authoritative whichever arm we are on.

    The assertion prints the inner run's own output, so the red arm identifies the
    REFUSING PROCESS rather than leaving an exit code to be interpreted.
    """
    planted_run_id = f"fng9k-planted-{uuid.uuid4().hex[:8]}"
    inner = _write_inner(nested, "def test_noop():\n    pass\n")
    nested.ini(testkit_spawn_policy="warn")
    nested.write("conftest.py", _MIDDLE_CONFTEST.format(planted_run_id=planted_run_id))
    nested.write("test_middle.py", _MIDDLE_TEST.format(inner=inner))

    result = nested.run()

    assert result.returncode == 0, (
        "a pytest spawned by a test as an INSTRUMENT was judged against its "
        "parent's own open incident, so any test that runs a child pytest reds on "
        f"an unrelated run's residue\n{result.output}"
    )
    assert "1 passed" in result.output, (
        f"the middle run did not report the inner run passing\n{result.output}"
    )


def test_given_an_inherited_socket_when_a_nested_pytest_starts_then_it_starts_its_own_supervisor(
    nested,
):
    """A PIN. Green on BOTH arms, deliberately; it is not a regression test.

    WHAT THIS OBSERVES IS SUPERVISOR INDEPENDENCE, AND NOTHING ELSE: the inner run's
    run id differs from the middle's and the inner's supervisor pid differs from the
    middle's. It does NOT observe the incident exemption, and the first wording of
    this docstring claimed it did (Codex audit round 1, finding 6). It cannot: this
    shape plants no incident, so the exemption is never consulted on either arm and
    a run that was wrongly refused here would look identical to one correctly
    exempted. The exemption is observed by the reachability control
    (``test_given_an_open_incident_planted_mid_run_...``), which plants one and
    whose red arm is the refusal itself.

    One carrier variable, two predicates. An inherited
    ``FLEET_TESTKIT_SOCKET`` evidences an enclosing run and earns the incident
    exemption; ``config.workerinput`` -- which only pytest-xdist's execnet worker
    sets -- decides worker-hood. So a nested NON-xdist pytest is not a worker: it
    takes ``GuardPlugin.start()``'s ``else`` branch, starts its own supervisor, and
    overwrites the inherited socket with its own. THAT half is what is pinned here.

    This passes pre-fix too, because the middle's own launch environment already
    carries no socket and the inner's identity differs either way. It exists so
    nobody can later collapse the two predicates into one bit without a failing
    test, which is exactly what the rejected two-variable option would have required.
    """
    inner = _write_inner(
        nested,
        "import os\n"
        "\n"
        "from fleet_testkit import client\n"
        "from fleet_testkit.client import ENV_RUN_ID\n"
        "\n"
        "\n"
        "def test_reports_its_identity():\n"
        "    print('INNER_RUN_ID=' + os.environ[ENV_RUN_ID])\n"
        "    print('INNER_SUPERVISOR_PID=' + str(client.current().supervisor_pid))\n",
    )
    nested.ini(testkit_spawn_policy="warn")
    nested.write("test_middle.py", _MIDDLE_IDENTITY_TEST.format(inner=inner))

    result = nested.run()

    assert result.returncode == 0, (
        f"a nested non-xdist pytest did not start its own run\n{result.output}"
    )


def test_given_the_spawn_docstrings_then_they_state_the_environment_contract():
    """The contract is stated where a caller reads it, not only in a plan.

    Behavioural in the sense that matters for a library: ``env=None`` has no
    discoverable meaning unless the docstring says which process's environment it
    is, and the preceding tests show that the two possible answers are not
    equivalent.

    The two residues are asserted on ``run`` specifically because they are the ones
    no test can close (Codex audit round 1, findings 1 and 2). ``os.putenv`` writes
    the C ``environ`` and not the Python mapping, so a value set that way does not
    arrive and no portable code can make it; and the ``str``-to-``str`` requirement
    is the shape of the refusal the coercion test pins, which a caller should learn from the
    docstring rather than from a ``TypeError``.
    """
    for doc in (spawn.run.__doc__, spawn.popen.__doc__):
        assert doc is not None
        assert "env=None" in doc, doc
        assert "call time" in doc, doc
        assert "{**os.environ" in doc, doc

    run_doc = spawn.run.__doc__
    assert "os.putenv" in run_doc, (
        "the one residue of resolving the default from os.environ is undocumented, "
        f"so the next reader rediscovers it the hard way: {run_doc}"
    )
    assert "str" in run_doc and "-to-" in run_doc, run_doc


def test_spawn_refusal_stays_in_main_while_success_is_paired_in_spawn_log():
    """The refusal is durable without pretending a fork was attempted."""
    enclosing = client.require_current()
    argv = [sys.executable, "-c", f"# {uuid.uuid4().hex}\npass"]
    raw = client.LeaseClient(enclosing.sock_path, role="worker")
    try:
        with pytest.raises(SupervisorError):
            raw.spawn(argv, env=None)
        spawn.run(argv, check=True)
    finally:
        raw.close(orderly=True)

    book = ledger.Ledger(os.environ[ENV_RUN_ID], _SESSION_LEDGER_DIR)
    digest = cmd_digest(argv)
    main = [row for row in _file_records(book.path) if row.get("cmd_digest") == digest]
    rows = [
        row for row in _file_records(book.spawn_path) if row.get("cmd_digest") == digest
    ]
    assert [row["kind"] for row in main] == ["spawn_refused"]
    assert [row["kind"] for row in rows] == ["spawn_intent", "spawn"]
    assert rows[0]["intent_id"] == rows[1]["intent_id"]
