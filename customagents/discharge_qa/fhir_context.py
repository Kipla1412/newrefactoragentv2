from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from typing import Any

from services.medplum_client import ReadOnlyMedplumClient

from .question_bank import infer_surgery_type
from .schemas import ApprovedInstruction

_SHOWER_ALLOW_RE = re.compile(r"\b(may|can)\s+shower\b", re.I)
_KEEP_DRY_RE = re.compile(r"\bkeep\s+(the\s+)?(wound|dressing|incision|bandage)\s+dry\b", re.I)


@dataclass
class FhirDischargeContext:
    """Structured clinical context built from a patient's read-only Medplum bundle."""

    patient_found: bool
    patient_context: dict[str, Any] = field(default_factory=dict)
    clinical_context: dict[str, Any] = field(default_factory=dict)
    approved_instructions: list[ApprovedInstruction] = field(default_factory=list)
    has_active_flag: bool = False
    has_conflict: bool = False
    conflict_details: list[str] = field(default_factory=list)


def _is_approved_discharge_document(doc: dict[str, Any]) -> bool:
    """Filter DocumentReference by status and clinical approval."""
    if doc.get("status") != "current":
        return False

    doc_status = str(doc.get("docStatus") or "").strip().lower()
    if doc_status and doc_status not in ("final", "amended"):
        return False

    tags = (doc.get("meta") or {}).get("tag") or []
    for tag in tags:
        if isinstance(tag, dict):
            code = str(tag.get("code") or "").strip().lower()
            if code in ("draft", "unapproved", "pending-approval"):
                return False

    for ext in doc.get("extension") or []:
        if isinstance(ext, dict) and "approved" in str(ext.get("url") or "").lower():
            if ext.get("valueBoolean") is False:
                return False

    return True


def _decode_doc_text(doc: dict[str, Any]) -> str:
    for content in doc.get("content") or []:
        att = (content or {}).get("attachment") or {}
        raw_data = att.get("data")
        content_type = str(att.get("contentType") or "").strip().lower()
        if raw_data and isinstance(raw_data, str):
            try:
                decoded = base64.b64decode(raw_data, validate=True).decode("utf-8").strip()
                if decoded:
                    return decoded
            except Exception:
                if not content_type or content_type.startswith("text/"):
                    plain = raw_data.strip()
                    if plain:
                        return plain
        if att.get("title"):
            return str(att["title"]).strip()
    return str(doc.get("description") or "").strip()


def _detect_instruction_conflicts(instructions: list[ApprovedInstruction]) -> list[str]:
    if len(instructions) < 2:
        return []
    combined = [ins.text for ins in instructions]
    has_allow_shower = any(_SHOWER_ALLOW_RE.search(t) for t in combined)
    has_keep_dry = any(_KEEP_DRY_RE.search(t) for t in combined)
    if has_allow_shower and has_keep_dry:
        return ["Conflicting wound-care bathing guidance across approved documents."]
    return []


def _belongs_to_patient(resource: dict[str, Any], patient_id: str) -> bool:
    """Defense-in-depth: reject any resource explicitly linked to another patient."""
    expected_ref = f"Patient/{patient_id}"
    for key in ("subject", "patient"):
        ref_obj = resource.get(key)
        if isinstance(ref_obj, dict) and ref_obj.get("reference"):
            ref = str(ref_obj["reference"]).strip()
            if ref != expected_ref and not ref.endswith(f"/{patient_id}"):
                return False
    return True


def build_discharge_context_from_bundle(bundle: dict[str, Any]) -> FhirDischargeContext:
    """Convert a ReadOnlyMedplumClient clinical bundle into a sanitized Discharge QA context.

    Strips raw credentials/tokens and sensitive contact fields (phone/email/address).
    """
    patient = (bundle or {}).get("patient")
    if not isinstance(patient, dict) or not patient.get("id"):
        return FhirDischargeContext(patient_found=False)

    pid = str(patient["id"])
    resources = (bundle or {}).get("resources") or {}
    procedures = [r for r in (resources.get("Procedure") or []) if isinstance(r, dict) and _belongs_to_patient(r, pid)]
    episodes = [r for r in (resources.get("EpisodeOfCare") or []) if isinstance(r, dict) and _belongs_to_patient(r, pid)]
    flags = [r for r in (resources.get("Flag") or []) if isinstance(r, dict) and _belongs_to_patient(r, pid)]
    meds = [r for r in (resources.get("MedicationRequest") or []) if isinstance(r, dict) and _belongs_to_patient(r, pid)]
    docs = [r for r in (resources.get("DocumentReference") or []) if isinstance(r, dict) and _belongs_to_patient(r, pid)]
    observations = [r for r in (resources.get("Observation") or []) if isinstance(r, dict) and _belongs_to_patient(r, pid)]
    qrs = [r for r in (resources.get("QuestionnaireResponse") or []) if isinstance(r, dict) and _belongs_to_patient(r, pid)]
    risks = [r for r in (resources.get("RiskAssessment") or []) if isinstance(r, dict) and _belongs_to_patient(r, pid)]

    # 1. Patient & Procedure context (non-PII clinical metadata only)
    proc_name = ""
    proc_date = ""
    if procedures:
        latest_proc = procedures[0]
        code = latest_proc.get("code") or {}
        proc_name = str(
            code.get("text")
            or ((code.get("coding") or [{}])[0].get("display"))
            or ""
        ).strip()
        proc_date = str(
            latest_proc.get("performedDateTime")
            or (latest_proc.get("performedPeriod") or {}).get("start")
            or ""
        ).strip()

    episode_status = ""
    if episodes:
        episode_status = str(episodes[0].get("status") or "").strip()

    patient_context: dict[str, Any] = {
        "patient_id": str(patient["id"]),
    }
    if patient.get("gender"):
        patient_context["gender"] = str(patient["gender"])
    if proc_name:
        patient_context["procedure"] = proc_name
    if proc_date:
        patient_context["surgery_date"] = proc_date[:10]
    if episode_status:
        patient_context["episode_status"] = episode_status

    inferred_type = infer_surgery_type(patient_context)
    if inferred_type:
        patient_context["surgery_type"] = inferred_type

    # 2. Approved instructions from DocumentReference (filtered by patient, status, and approval)
    approved_instructions: list[ApprovedInstruction] = []
    for doc in docs:
        if not _is_approved_discharge_document(doc):
            continue
        doc_id = str(doc.get("id") or "").strip()
        text = _decode_doc_text(doc)
        if not doc_id or not text:
            continue
        title = str(
            (doc.get("type") or {}).get("text")
            or doc.get("description")
            or "Discharge Instruction"
        ).strip()
        approved_instructions.append(
            ApprovedInstruction(
                source_reference=f"DocumentReference/{doc_id}",
                title=title,
                text=text,
            )
        )

    # 3. Active Flags
    active_flags: list[str] = []
    for fl in flags:
        if isinstance(fl, dict) and fl.get("status") == "active":
            code = fl.get("code") or {}
            label = str(
                code.get("text")
                or ((code.get("coding") or [{}])[0].get("display"))
                or "Active clinical alert"
            ).strip()
            active_flags.append(label)

    # 4. Active MedicationRequests
    med_summaries: list[dict[str, str]] = []
    for mr in meds:
        if not isinstance(mr, dict) or mr.get("status") != "active":
            continue
        mc = mr.get("medicationCodeableConcept") or {}
        name = str(
            mc.get("text")
            or ((mc.get("coding") or [{}])[0].get("display"))
            or (mr.get("medicationReference") or {}).get("display")
            or "Medication"
        ).strip()
        dosage = "; ".join(
            str(d.get("text") or "").strip()
            for d in (mr.get("dosageInstruction") or [])
            if isinstance(d, dict) and d.get("text")
        )
        med_summaries.append({
            "source_reference": f"MedicationRequest/{mr.get('id', '')}",
            "name": name,
            "dosage": dosage,
        })

    # 5. Observations & RiskAssessments (summarized)
    obs_summaries: list[dict[str, Any]] = []
    for ob in observations[:5]:
        if not isinstance(ob, dict):
            continue
        code = ob.get("code") or {}
        name = str(
            code.get("text")
            or ((code.get("coding") or [{}])[0].get("display"))
            or "Observation"
        ).strip()
        vq = ob.get("valueQuantity") or {}
        obs_summaries.append({
            "name": name,
            "value": vq.get("value") if vq else ob.get("valueString"),
            "unit": vq.get("unit") or "",
        })

    risk_summaries: list[dict[str, Any]] = []
    for ra in risks[:3]:
        if not isinstance(ra, dict):
            continue
        preds = ra.get("prediction") or []
        if preds and isinstance(preds[0], dict):
            risk_summaries.append({
                "outcome": (preds[0].get("outcome") or {}).get("text"),
                "score": preds[0].get("probabilityDecimal"),
            })

    conflicts = _detect_instruction_conflicts(approved_instructions)

    clinical_context: dict[str, Any] = {
        "active_flags": active_flags,
        "medications": med_summaries,
        "recent_observations": obs_summaries,
        "checkin_count": len(qrs),
        "risk_assessments": risk_summaries,
    }

    return FhirDischargeContext(
        patient_found=True,
        patient_context=patient_context,
        clinical_context=clinical_context,
        approved_instructions=approved_instructions,
        has_active_flag=bool(active_flags),
        has_conflict=bool(conflicts),
        conflict_details=conflicts,
    )


async def retrieve_patient_discharge_context(
    medplum_client: ReadOnlyMedplumClient,
    patient_id: str,
) -> FhirDischargeContext:
    """Fetch a single patient's clinical bundle via ReadOnlyMedplumClient (GET-only)."""
    bundle = await medplum_client.get_patient_clinical_bundle(patient_id)
    return build_discharge_context_from_bundle(bundle)
