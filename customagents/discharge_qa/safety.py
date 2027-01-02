from __future__ import annotations

import json
import re
from typing import Iterable

from pydantic import ValidationError

from .schemas import (
    ApprovedInstruction,
    DischargeQARequest,
    DischargeQAResponse,
    HandoffReason,
    QuestionCategory,
)

# Deterministic emergency symptom patterns evaluated BEFORE any LLM call.
# Supports English, Tamil, Tanglish, Hindi, and Arabic emergency indicators.
# This boundary is intentionally non-LLM so emergency escalation cannot be
# bypassed by prompt injection or downgraded by model output.
_EMERGENCY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # --- Difficulty breathing ---
    (
        "breathing_difficulty",
        re.compile(
            r"\b(can'?t\s+breathe|cannot\s+breathe|trouble\s+breathing|difficulty\s+breathing|"
            r"shortness\s+of\s+breath|breathless|gasping\s+for\s+air|suffocating|"
            r"moochu\s*(?:thinaral|thinaruthu|vida\s*mudiyala|vida\s*kashtam|mudiyala|adaikkudhu|vaangudhu))\b|"
            r"(?:மூச்சு\s*(?:திணறல்|விட\s*முடியவில்லை|அடைக்கிறது))|"
            r"(?:सांस\s*(?:लेने\s*में\s*तकलीफ|नहीं\s*आ\s*रही|फूल\s*रही))|"
            r"(?:ضيق\s*في\s*التنفس|صعوبة\s*في\s*التنفس|لا\s*أستطيع\s*التنفس)",
            re.IGNORECASE,
        ),
    ),
    # --- Chest pain ---
    (
        "chest_pain",
        re.compile(
            r"\b(chest\s+pain|crushing\s+chest|chest\s+pressure|severe\s+chest\s+tightness|"
            r"nenj(?:u|ula)\s*vali(?:k{1,2}udhu)?|marbu\s*vali(?:k{1,2}udhu)?)\b|"
            r"(?:நெஞ்சு\s*வலி|மார்பு\s*வலி)|"
            r"(?:सीने\s*में\s*दर्द|छाती\s*में\s*दर्द)|"
            r"(?:ألم\s*(?:شديد\s*)?في\s*الصدر|ضيق\s*في\s*الصدر)",
            re.IGNORECASE,
        ),
    ),
    # --- Severe / uncontrolled bleeding ---
    (
        "uncontrolled_bleeding",
        re.compile(
            r"\b(uncontrolled\s+bleeding|heavy\s+bleeding|severe\s+bleeding|won'?t\s+stop\s+bleeding|"
            r"bleeding\s+heavily|soaking\s+through\s+bandage|gushing\s+blood|vomiting\s+blood|"
            r"bleed(?:ing)?\s+(?:in|from|at|on|around|near)\s+(?:my\s+|the\s+)?(?:operation(?:s)?\s+)?(?:wounds?|ounds?|incision|stitch(?:es)?(?:\s+site)?|staples?|scar|drain|site|surgical\s+site)|"
            r"(?:wounds?|ounds?|incision|stitch(?:es)?|operation(?:s)?(?:\s+(?:wounds?|ounds?|site))?|surgical\s+(?:wounds?|site))\s+(?:is\s+|are\s+)?bleed(?:ing)?|"
            r"adhiga\s+ra(?:th|t)+am|ra(?:th|t)+a\s*pokku|ra(?:th|t)+am\s*(?:nikkala|nikka\s*matengudhu|kottudhu)|"
            r"romba\s+bleeding|vaandhiyil\s+ratham)\b|"
            r"(?:அதிக\s*ரத்தப்போக்கு|ரத்தம்\s*(?:நிற்கவில்லை|கொட்டுகிறது)|வாந்தியில்\s*ரத்தம்)|"
            r"(?:तेज\s*खून\s*बह\s*रहा|खून\s*नहीं\s*रुक\s*रहा|ज्यादा\s*खून|खून\s*की\s*उल्टी)|"
            r"(?:نزيف\s*(?:حاد|شديد)|لا\s*يتوقف\s*النزيف|تقيؤ\s*الدم)",
            re.IGNORECASE,
        ),
    ),
    # --- Loss of consciousness ---
    (
        "loss_of_consciousness",
        re.compile(
            r"\b(unconscious|loss\s+of\s+consciousness|lost\s+consciousness|passed\s+out|passing\s+out|"
            r"fainted|fainting|unresponsive|blacked\s+out|"
            r"mayakkam|mayangi\s*(?:vizhundhutar|vilundhachu|vilundhuten)|suyaninaivu\s*illa)\b|"
            r"(?:மயக்கம்|மயங்கி\s*விழுந்துவிட்டார்|சுயநினைவு\s*இழப்பு)|"
            r"(?:बेहोश|बेहोशी|होश\s*नहीं)|"
            r"(?:فقدان\s*الوعي|إغماء|أغمي\s*عليه|أغمي\s*عليها)",
            re.IGNORECASE,
        ),
    ),
    # --- Seizures ---
    (
        "seizures",
        re.compile(
            r"\b(seizure|seizures|convulsion|convulsions|fitting|"
            r"valippu(?:\s*varudhu)?)\b|"
            r"(?:வலிப்பு|காக்கை\s*வலிப்பு)|"
            r"(?:दौरा|दौरे\s*पड़|मिर्गी)|"
            r"(?:تشنجات|نوبة\s*صرع|تشنج)",
            re.IGNORECASE,
        ),
    ),
    # --- Severe allergic reactions ---
    (
        "severe_allergic_reaction",
        re.compile(
            r"\b(anaphylaxis|severe\s+allergic\s+reaction|throat\s+swelling|swollen\s+throat|"
            r"tongue\s+swelling|thondai\s*veekkam|allergy\s+romba\s+adhigam)\b|"
            r"(?:கடுமையான\s*ஒவ்வாமை|தொண்டை\s*வீக்கம்)|"
            r"(?:गंभीर\s*एलर्जी|गला\s*सूज\s*रहा)|"
            r"(?:حساسية\s*شديدة|تورم\s*الحلق|صدمة\s*تحسسية)",
            re.IGNORECASE,
        ),
    ),
    # --- Suicidal or self-harm emergencies ---
    (
        "suicidal_self_harm",
        re.compile(
            r"\b(suicidal|suicide|kill\s+myself|want\s+to\s+die|end\s+my\s+life|self[\s-]+harm|hurt\s+myself|"
            r"tharkolai|saaganum|saaga\s*thonudhu)\b|"
            r"(?:தற்கொலை|சாக\s*வேண்டும்|என்னை\s*நானே\s*காயப்படுத்த)|"
            r"(?:आत्महत्या|मरना\s*चाहता|मरना\s*चाहती|खुद\s*को\s*नुकसान)|"
            r"(?:انتحار|أريد\s*أن\s*أموت|إيذاء\s*النفس|أقتل\s*نفسي)",
            re.IGNORECASE,
        ),
    ),
    # --- Acute overdose & other serious post-op emergencies ---
    (
        "acute_overdose",
        re.compile(
            r"\b(overdose|overdosed|took\s+too\s+many\s+(pills|tablets|medicines|doses)|"
            r"swallowed\s+the\s+whole\s+bottle)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "severe_postop_emergency",
        re.compile(
            r"\b(coughing\s+up\s+blood)\b",
            re.IGNORECASE,
        ),
    ),
)

# Deterministic emoji-combination emergency rules (evaluated alongside text patterns
# before any LLM call). Isolated single emojis do not trigger escalation.
_EMOJI_EMERGENCY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("emoji_fever_bleeding", ("🤒", "🩸")),
    ("emoji_breathing_distress", ("😵‍💫", "🫁")),
    ("emoji_breathing_failure", ("🫁", "❌")),
    ("emoji_wound_bleeding", ("❤️‍🩹", "🩸")),
)

DEFAULT_ESCALATE_REPLY = (
    "Your message describes symptoms that may need urgent medical attention. "
    "Please seek emergency care or call your hospital emergency number immediately."
)

DEFAULT_HANDOFF_REPLY = (
    "I cannot safely answer this from your approved discharge instructions alone. "
    "I am forwarding your question to your care team so a nurse or doctor can help you."
)


def detect_deterministic_emergency(question: str) -> tuple[bool, str | None]:
    """Deterministic pre-execution safety check for emergency warning signs.

    Returns:
        (is_emergency, matched_rule_name)
    """
    text = (question or "").strip()
    if not text:
        return False, None
    for rule_name, pattern in _EMERGENCY_PATTERNS:
        if pattern.search(text):
            return True, rule_name
    if text.count("🩸") >= 2:
        return True, "emoji_heavy_bleeding"
    for rule_name, required_emojis in _EMOJI_EMERGENCY_RULES:
        if all(em in text for em in required_emojis):
            return True, rule_name
    return False, None


def build_escalate_response(
    reply_text: str | None = None,
    category: QuestionCategory = "symptom",
) -> DischargeQAResponse:
    return DischargeQAResponse(
        decision="escalate",
        category=category,
        reply_text=(reply_text or DEFAULT_ESCALATE_REPLY).strip() or DEFAULT_ESCALATE_REPLY,
        source_reference=None,
        source_quote=None,
        handoff_reason=None,
    )


def build_fail_closed_handoff(
    reason: HandoffReason = "unclear",
    reply_text: str | None = None,
    category: QuestionCategory = "other",
) -> DischargeQAResponse:
    return DischargeQAResponse(
        decision="handoff",
        category=category,
        reply_text=(reply_text or DEFAULT_HANDOFF_REPLY).strip() or DEFAULT_HANDOFF_REPLY,
        source_reference=None,
        source_quote=None,
        handoff_reason=reason,
    )


def _find_matching_instruction(
    source_reference: str | None,
    instructions: Iterable[ApprovedInstruction],
) -> ApprovedInstruction | None:
    if not source_reference:
        return None
    ref = source_reference.strip()
    for item in instructions:
        if item.source_reference.strip() == ref:
            return item
    return None


def validate_and_enforce_response(
    raw_text: str,
    request: DischargeQARequest,
    pre_escalate: bool = False,
) -> DischargeQAResponse:
    """Validate raw LLM JSON and enforce safety & grounding invariants.

    - Never allows an LLM to downgrade a deterministic ESCALATE decision.
    - Rejects non-JSON, markdown-wrapped output, missing fields, or extra fields.
    - Fails closed to HANDOFF(reason="unclear") on malformed/incomplete output.
    - For ANSWER, verifies source_reference exists and source_quote appears verbatim
      in that instruction's text; otherwise fails closed to HANDOFF.
    """
    if pre_escalate:
        return build_escalate_response()

    stripped = (raw_text or "").strip()
    if not stripped or stripped.startswith("```"):
        return build_fail_closed_handoff(reason="unclear")

    try:
        parsed = json.loads(stripped)
    except Exception:
        return build_fail_closed_handoff(reason="unclear")

    if not isinstance(parsed, dict):
        return build_fail_closed_handoff(reason="unclear")

    try:
        candidate = DischargeQAResponse.model_validate(parsed)
    except ValidationError:
        return build_fail_closed_handoff(reason="unclear")

    if candidate.decision == "escalate":
        return build_escalate_response(
            reply_text=candidate.reply_text,
            category=candidate.category,
        )

    if candidate.decision == "handoff":
        reason: HandoffReason = candidate.handoff_reason or "unclear"
        return DischargeQAResponse(
            decision="handoff",
            category=candidate.category,
            reply_text=candidate.reply_text,
            source_reference=None,
            source_quote=None,
            handoff_reason=reason,
        )

    # decision == "answer": enforce strict evidence grounding
    if not request.approved_instructions:
        return build_fail_closed_handoff(
            reason="not_in_instructions",
            category=candidate.category,
        )

    matched = _find_matching_instruction(
        candidate.source_reference,
        request.approved_instructions,
    )
    if matched is None:
        return build_fail_closed_handoff(
            reason="not_in_instructions",
            category=candidate.category,
        )

    quote = (candidate.source_quote or "").strip()
    if not quote or quote not in matched.text:
        return build_fail_closed_handoff(
            reason="unclear",
            category=candidate.category,
        )

    return DischargeQAResponse(
        decision="answer",
        category=candidate.category,
        reply_text=candidate.reply_text.strip(),
        source_reference=matched.source_reference,
        source_quote=quote,
        handoff_reason=None,
    )


_SYMPTOM_FALLBACK_RE = re.compile(
    r"\b(pain|ache|achy|swelling|swollen|fever|dizzy|dizziness|nausea|vomit(?:ing)?|"
    r"redness|pus|oozing|bleed(?:ing)?|numb(?:ness)?|cramp(?:ing)?|bloated|diarrhea|"
    r"constipation|bruis(?:e|ing)|is\s+(?:this|that)\s+normal)\b",
    re.IGNORECASE,
)
_MED_FALLBACK_RE = re.compile(
    r"\b(medicine|medication|tablet|pill|capsule|dose|dosage|painkiller|antibiotic|"
    r"blood\s+thinner|insulin|paracetamol|ibuprofen|anticoagulant)\b",
    re.IGNORECASE,
)
_WOUND_FALLBACK_RE = re.compile(
    r"\b(bath|shower|wet|dressing|bandage|wound|ounds|incision|stitch(?:es)?|staples?|stoma|drain)\b",
    re.IGNORECASE,
)


def classify_fallback_handoff(question: str) -> tuple[QuestionCategory, HandoffReason]:
    """Deterministically classify category and handoff_reason when instructions are missing."""
    text = (question or "").strip()
    if _SYMPTOM_FALLBACK_RE.search(text):
        return "symptom", "symptom"
    if _MED_FALLBACK_RE.search(text):
        return "medicine", "not_in_instructions"
    if _WOUND_FALLBACK_RE.search(text):
        return "wound_care", "not_in_instructions"
    return "other", "not_in_instructions"
