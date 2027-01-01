from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..schemas import QuestionCategory

SurgeryType = Literal[
    "TKR",
    "LAP_CHOLE",
    "WHIPPLE",
    "HEPATECTOMY",
    "COLORECTAL",
    "BARIATRIC",
    "HERNIA",
    "EDGE",
]

SURGERY_TYPES: tuple[SurgeryType, ...] = (
    "TKR",
    "LAP_CHOLE",
    "WHIPPLE",
    "HEPATECTOMY",
    "COLORECTAL",
    "BARIATRIC",
    "HERNIA",
    "EDGE",
)

BankDecision = Literal["ANSWER", "HANDOFF", "ESCALATE"]

DEFAULT_BANK_PATH = Path(__file__).resolve().parent / "discharge_qa_bank.json"

_SURGERY_ALIASES: tuple[tuple[SurgeryType, re.Pattern[str]], ...] = (
    ("TKR", re.compile(r"\b(tkr|knee|total\s+knee|arthroplasty)\b", re.I)),
    ("LAP_CHOLE", re.compile(r"\b(lap[\s_]*chole|cholecystectomy|gallbladder)\b", re.I)),
    ("WHIPPLE", re.compile(r"\b(whipple|pancreaticoduodenectomy|pancreatic)\b", re.I)),
    ("HEPATECTOMY", re.compile(r"\b(hepatectomy|liver\s+resection|liver)\b", re.I)),
    ("COLORECTAL", re.compile(r"\b(colorectal|colectomy|stoma|ostomy|bowel)\b", re.I)),
    ("BARIATRIC", re.compile(r"\b(bariatric|sleeve|gastrectomy|pureed)\b", re.I)),
    ("HERNIA", re.compile(r"\b(hernia|mesh|abdominal\s+binder|inguinal|ventral)\b", re.I)),
    ("EDGE", re.compile(r"\b(edge)\b", re.I)),
)

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "to", "of",
    "in", "on", "for", "with", "and", "or", "i", "my", "me", "can", "do",
    "should", "what", "when", "how", "it", "this", "that",
})


class QuestionBankEntry(BaseModel):
    """A single structured question-bank entry."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(..., min_length=1)
    surgery_type: SurgeryType
    category: QuestionCategory
    question: str = Field(..., min_length=1)
    approved_answer: str | None = None
    expected_decision: BankDecision
    source_reference: str | None = None


@dataclass(frozen=True)
class QuestionBankMatch:
    entry: QuestionBankEntry
    score: float


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", (text or "").lower()).strip()


def _tokens(text: str) -> set[str]:
    return {t for t in _normalize(text).split() if t and t not in _STOPWORDS}


def _similarity(a: str, b: str) -> float:
    norm_a, norm_b = _normalize(a), _normalize(b)
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    seq = SequenceMatcher(None, norm_a, norm_b).ratio()
    tok_a, tok_b = _tokens(a), _tokens(b)
    if tok_a and tok_b:
        jaccard = len(tok_a & tok_b) / len(tok_a | tok_b)
        return 0.55 * seq + 0.45 * jaccard
    return seq


def infer_surgery_type(
    patient_context: dict[str, Any] | None = None,
    question: str = "",
) -> SurgeryType | None:
    """Identify surgery type from patient_context first, then question text."""
    ctx = patient_context or {}
    for key in ("surgery_type", "procedure_code", "procedure", "surgery"):
        raw = str(ctx.get(key) or "").strip()
        if not raw:
            continue
        upper = raw.upper().replace(" ", "_")
        if upper in SURGERY_TYPES:
            return upper  # type: ignore[return-value]
        for stype, pattern in _SURGERY_ALIASES:
            if pattern.search(raw):
                return stype

    if question:
        for stype, pattern in _SURGERY_ALIASES:
            if stype != "EDGE" and pattern.search(question):
                return stype
    return None


class QuestionBank:
    """Loads and retrieves approved Discharge QA entries separately from LLM reasoning."""

    def __init__(
        self,
        entries: list[QuestionBankEntry] | None = None,
        *,
        is_valid: bool = True,
        error: str | None = None,
    ) -> None:
        self.entries: list[QuestionBankEntry] = list(entries or [])
        self.is_valid: bool = is_valid
        self.error: str | None = error

    @classmethod
    def from_file(cls, path: Path | str | None = None) -> "QuestionBank":
        target = Path(path) if path is not None else DEFAULT_BANK_PATH
        if not target.exists():
            return cls([], is_valid=False, error=f"Question bank file not found: {target}")
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:
            return cls([], is_valid=False, error=f"Invalid question bank JSON: {exc}")

        if not isinstance(raw, dict) or not isinstance(raw.get("questions"), list):
            return cls([], is_valid=False, error="Question bank JSON must contain a 'questions' list.")

        parsed: list[QuestionBankEntry] = []
        try:
            for item in raw["questions"]:
                parsed.append(QuestionBankEntry.model_validate(item))
        except ValidationError as exc:
            return cls([], is_valid=False, error=f"Invalid question bank entry: {exc}")

        return cls(parsed, is_valid=True, error=None)

    def pending_approval_ids(self) -> list[str]:
        """Return IDs of ANSWER entries that do not yet have a clinician-approved answer."""
        return [
            e.id
            for e in self.entries
            if e.expected_decision == "ANSWER" and not (e.approved_answer and e.approved_answer.strip())
        ]

    def find_best_match(
        self,
        question: str,
        surgery_type: SurgeryType | None = None,
        min_score: float = 0.58,
    ) -> QuestionBankMatch | None:
        """Retrieve the closest matching question from the bank."""
        if not self.is_valid or not self.entries or not (question or "").strip():
            return None

        if surgery_type is not None:
            candidates = [e for e in self.entries if e.surgery_type in (surgery_type, "EDGE")]
        else:
            candidates = self.entries

        best: QuestionBankMatch | None = None
        for entry in candidates:
            score = _similarity(question, entry.question)
            if best is None or score > best.score:
                best = QuestionBankMatch(entry=entry, score=score)

        if best is None or best.score < min_score:
            return None
        return best


def load_question_bank(path: Path | str | None = None) -> QuestionBank:
    return QuestionBank.from_file(path)


__all__ = [
    "BankDecision",
    "DEFAULT_BANK_PATH",
    "QuestionBank",
    "QuestionBankEntry",
    "QuestionBankMatch",
    "SURGERY_TYPES",
    "SurgeryType",
    "infer_surgery_type",
    "load_question_bank",
]
