"""Static in-package guard registry.

Deliberately a plain tuple and NOT a second entry-point group. An entry-point
group for guards would reintroduce exactly the autoload-disable weakness that
the plugin's own loading mechanism spends `required_plugins` to close: a guard
could then go missing without anything being able to say so. The version floor
in `required_plugins` is what tells a repo "you do not have the new guard yet".
"""

from __future__ import annotations

from .base import EnforceResult, Guard, Outcome, Phase, ProbeResult
from .process_ownership import ProcessOwnershipGuard, SpawnPolicyGuard
from .scratch_residue import ScratchResidueGuard

REGISTRY: tuple[Guard, ...] = (
    ProcessOwnershipGuard(),
    SpawnPolicyGuard(),
    ScratchResidueGuard(),
)

__all__ = [
    "REGISTRY",
    "EnforceResult",
    "Guard",
    "Outcome",
    "Phase",
    "ProbeResult",
    "ProcessOwnershipGuard",
    "ScratchResidueGuard",
    "SpawnPolicyGuard",
]
