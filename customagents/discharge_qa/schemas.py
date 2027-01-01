from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


DecisionType = Literal["answer", "handoff", "escalate"]
QuestionCategory = Literal[
    "wound_care",
    "diet",
    "activity",
    "medicine",
    "appointment",
    "symptom",
    "other",
]
HandoffReason = Literal[
    "not_in_instructions",
    "symptom",
    "unclear",
    "conflicting",
]


class ApprovedInstruction(BaseModel):
    """A single approved surgical discharge instruction item supplied by the backend."""

    model_config = ConfigDict(extra="forbid")

    source_reference: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    title: str | None = None


class DischargeQARequest(BaseModel):
    """Input payload passed by the backend to DischargeQAAgent."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)
    patient_id: str | None = None
    approved_instructions: list[ApprovedInstruction] = Field(default_factory=list)
    clinical_context: dict[str, Any] = Field(default_factory=dict)
    patient_language: str = Field(default="en", min_length=1)
    patient_context: dict[str, Any] = Field(default_factory=dict)


class DischargeQAResponse(BaseModel):
    """Strictly structured output returned by DischargeQAAgent."""

    model_config = ConfigDict(extra="forbid")

    decision: DecisionType
    category: QuestionCategory
    reply_text: str = Field(..., min_length=1)
    source_reference: str | None = None
    source_quote: str | None = None
    handoff_reason: HandoffReason | None = None
