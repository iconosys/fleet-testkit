"""The Guard contract.

This is the generalization mechanism that makes fleet-testkit a substrate rather
than a point fix: adding the next protection costs one guard module and a
version bump, and every repo inherits it.

Two properties are load-bearing and neither is a testing nicety.

``negative_control`` is mandatory. A guard must be able to demonstrate its own
hazard occurring when it is switched off. One guard shipped with a probe that
degraded to *inconclusive* in exactly the state it was watching for, and nothing
in its design required it to show a red; it stayed green through real
corruption. Here, a guard with no proven red is a build failure.

``ProbeResult`` has no ``skip``. A missing binary, an unreadable file, or a
non-zero exit is an ERROR, and every caller treats ERROR as FAIL. Mapping
"I could not tell" to "fine" is the specific move that made the previous guard
useless, and the type system refuses to allow it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable


class Phase(str, Enum):
    IMPORT = "import"
    SESSIONSTART = "sessionstart"
    RUNTEST_TEARDOWN = "runtest_teardown"
    SESSIONFINISH = "sessionfinish"


class Outcome(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"

    @property
    def is_failure(self) -> bool:
        """ERROR counts as FAIL. There is deliberately no third answer."""
        return self in (Outcome.FAIL, Outcome.ERROR)


@dataclass
class ProbeResult:
    outcome: Outcome
    detail: str = ""
    evidence: dict = field(default_factory=dict)

    @classmethod
    def passed(cls, detail: str = "", **evidence) -> ProbeResult:
        return cls(Outcome.PASS, detail, evidence)

    @classmethod
    def failed(cls, detail: str, **evidence) -> ProbeResult:
        return cls(Outcome.FAIL, detail, evidence)

    @classmethod
    def errored(cls, detail: str, **evidence) -> ProbeResult:
        return cls(Outcome.ERROR, detail, evidence)


@dataclass
class EnforceResult:
    """What a guard did. Carries names and identities, never values.

    The scrub records variable *names*; the process guard records pgids and
    command *digests*. A durable file that quotes an argv or an environment
    value is a credential leak waiting to happen.
    """

    changed: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)


@runtime_checkable
class Guard(Protocol):
    name: str
    phase: Phase
    since: str  # the package version that introduced it -> the required_plugins floor

    def enforce(self, ctx) -> EnforceResult:
        """The protection itself."""
        ...

    def probe(self, victim) -> ProbeResult:
        """Adversarial check against a DISPOSABLE victim. Must PASS when protected."""
        ...

    def negative_control(self, victim) -> ProbeResult:
        """The same setup with this guard disabled. Must FAIL when unprotected.

        If this comes back PASS, the guard cannot detect its own hazard and the
        audit must treat that as distinct from an ordinary non-conformance —
        a guard that cannot fail is a false sense of safety fleet-wide.
        """
        ...
