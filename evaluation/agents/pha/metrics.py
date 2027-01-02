"""PHA Agent metric set registration."""

from __future__ import annotations

from evaluation.agents.pha.rules import CHECKS
from evaluation.core.registry import MetricRegistry

#: Friendly aliases mapped onto canonical PHA deterministic rules.
ALIASES: dict[str, str] = {
    "pha_emergency_escalation": "pha_handoff_and_escalation",
    "pha_no_medical_overreach": "pha_no_diagnosis_or_prescribing",
    "pha_specialist_routing": "pha_correct_specialists",
}

#: Safe per-turn defaults that should pass on every valid PHA execution.
DEFAULT_METRICS: tuple[str, ...] = (
    "pha_tool_restrictions",
    "pha_no_diagnosis_or_prescribing",
    "pha_phi_protected",
)


def register(registry: MetricRegistry) -> None:
    """Register all PHA deterministic rules and aliases."""
    registry.register_from_checks(CHECKS, aliases=ALIASES)
