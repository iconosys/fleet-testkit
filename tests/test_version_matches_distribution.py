"""`fleet_testkit.__version__` must not be able to drift from the distribution.

The module attribute said `0.1.0` while the installed distribution said `0.2.0`. Nothing
breaks on that directly -- pytest's `required_plugins` floor resolves the DISTRIBUTION
version, so the gate is correct and the suite runs. The hazard is diagnostic: a session
hitting `Missing required plugins: fleet-testkit>=0.2` reaches for `fleet_testkit.__version__`
to check whether the floor is satisfied, reads `0.1.0`, and concludes the pin is unmet when it
is met. That is a false negative pointing at a healthy pin, and it sends the next session
hunting a dependency problem that does not exist.
"""

from __future__ import annotations

import ast
from importlib.metadata import version
from pathlib import Path

import fleet_testkit

DIST = "fleet-testkit"
INIT = Path(fleet_testkit.__file__)


def test_version_attribute_equals_the_installed_distribution() -> None:
    """The contract itself, asserted against the real metadata boundary.

    No mocking here: `importlib.metadata` reading the actually-installed distribution is
    exactly the boundary the defect lives on, and a fake would assert only that two
    constants were set equal in the test.
    """
    assert fleet_testkit.__version__ == version(DIST)


def test_version_is_derived_rather_than_a_hardcoded_literal() -> None:
    """The negative constraint, and the reason this file has two tests.

    The test above passes the moment someone edits the literal to match -- which leaves the
    two values free to diverge again on the very next release bump, i.e. it green-lights the
    defect's own mechanism. This arm pins the *cannot diverge* half by requiring that
    `__version__` is not assigned a string constant at all.
    """
    tree = ast.parse(INIT.read_text(encoding="utf-8"))

    literal_assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__version__"
            for target in node.targets
        )
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]

    assert not literal_assignments, (
        f"{INIT} assigns __version__ a hardcoded string "
        f"(line {literal_assignments[0].lineno if literal_assignments else '?'}); "
        "derive it from importlib.metadata.version(__name__) so it cannot drift from the "
        "distribution."
    )
