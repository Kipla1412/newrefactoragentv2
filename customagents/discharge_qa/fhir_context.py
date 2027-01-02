from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

from services.medplum_client import ReadOnlyMedplumClient

from .question_bank import infer_surgery_type
from .schemas import ApprovedInstruction

_SHOWER_ALLOW_RE = re.compile(r"\b(may|can)\s+shower\b", re.I)
_KEEP_DRY_RE = re.compile(r"\bkeep\s+(the\s+)?(wound|dressing|incision|bandage)\s+dry\b", re.I)

_EPISODE_EXT_BASE = "https://pattacare.com/fhir/StructureDefinition/"
_DISCHARGED_BY_EXT = f"{_EPISODE_EXT_BASE}discharged-by"
_DISCHARGE_DATE_EXT = f"{_EPISODE_EXT_BASE}discharge-date"
_DISCHARGE_NOTE_EXT = f"{_EPISODE_EXT_BASE}discharge-note"

_GENERIC_DOC_LABELS = frozenset({
    "dischargesummary",
    "discharge summary",
    "document",
    "sbar",
    "clinical note",
})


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


def _has_explicit_patient_instruction_approval(doc: dict[str, Any]) -> bool:
    """Return True only when a document carries explicit patient-discharge approval markers."""
    tags = (doc.get("meta") or {}).get("tag") or []
    tag_codes = {
        str(t.get("code") or "").strip().lower()
        for t in tags
        if isinstance(t, dict)
    }
    has_tag = "approved-patient-discharge-instructions" in tag_codes
    has_ext = any(
        isinstance(ext, dict)
        and "approved" in str(ext.get("url") or "").lower()
        and ext.get("valueBoolean") is True
        for ext in (doc.get("extension") or [])
    )
    return has_tag and has_ext


def _is_abdm_external_record(doc: dict[str, Any]) -> bool:
    """Identify ABDM HIU external records."""
    type_codings = (doc.get("type") or {}).get("coding") or []
    for coding in type_codings:
        if isinstance(coding, dict) and str(coding.get("code") or "").strip().lower() == "abdm-hiu-external-record":
            return True
    for ext in doc.get("extension") or []:
        if isinstance(ext, dict) and "abdm-hiu" in str(ext.get("url") or "").lower():
            return True
    return False


def _is_sbar_handover_note(doc: dict[str, Any]) -> bool:
    """Identify internal SBAR / clinical-note handover documents."""
    type_obj = doc.get("type") or {}
    type_text = str(type_obj.get("text") or "").strip().lower()
    if "sbar" in type_text or "clinical handover" in type_text:
        return True

    type_codes = {
        str(c.get("code") or "").strip().lower()
        for c in (type_obj.get("coding") or [])
        if isinstance(c, dict)
    }
    cat_codes: set[str] = set()
    for cat in doc.get("category") or []:
        if isinstance(cat, dict):
            for c in cat.get("coding") or []:
                if isinstance(c, dict) and c.get("code"):
                    cat_codes.add(str(c["code"]).strip().lower())

    if "11506-3" in type_codes and "clinical-note" in cat_codes and "discharge instruction" not in type_text:
        return True
    return False


def _is_approved_discharge_document(doc: dict[str, Any]) -> bool:
    """Filter DocumentReference by status, clinical approval, and document class."""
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

    if _is_abdm_external_record(doc) and not _has_explicit_patient_instruction_approval(doc):
        return False

    if _is_sbar_handover_note(doc) and not _has_explicit_patient_instruction_approval(doc):
        return False

    return True


def _decode_data_uri(url: str) -> str:
    """Decode text/plain data: URIs safely without network I/O."""
    if not url.lower().startswith("data:"):
        return ""
    header, sep, payload = url[5:].partition(",")
    if not sep:
        return ""
    header_lower = header.lower()
    media_type = header_lower.split(";")[0].strip()
    if media_type and not media_type.startswith("text/"):
        return ""
    if ";base64" in header_lower:
        try:
            return base64.b64decode(payload, validate=True).decode("utf-8").strip()
        except Exception:
            return ""
    return unquote(payload).strip()


def _decode_doc_text(
    doc: dict[str, Any],
    *,
    resolved_binaries: dict[str, str] | None = None,
) -> str:
    """Extract readable instruction text from DocumentReference attachments, description, or extensions."""
    fallback_title = ""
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

        att_url = str(att.get("url") or "").strip()
        if att_url:
            if att_url.lower().startswith("data:"):
                uri_text = _decode_data_uri(att_url)
                if uri_text:
                    return uri_text
            elif resolved_binaries and att_url in resolved_binaries:
                bin_text = str(resolved_binaries[att_url] or "").strip()
                if bin_text:
                    return bin_text

        title = str(att.get("title") or "").strip()
        if title and title.lower() not in _GENERIC_DOC_LABELS and not fallback_title:
            fallback_title = title

    description = str(doc.get("description") or "").strip()
    if description and description.lower() not in _GENERIC_DOC_LABELS:
        return description

    for ext in doc.get("extension") or []:
        if not isinstance(ext, dict):
            continue
        url_lower = str(ext.get("url") or "").lower()
        if "abdm-hiu" in url_lower:
            continue
        val_str = str(ext.get("valueString") or "").strip()
        if val_str and any(k in url_lower for k in ("instruction", "discharge", "note", "summary", "text")):
            return val_str

    return fallback_title


def _extract_verified_episode_discharge_note(
    episode: dict[str, Any],
    provenances: list[dict[str, Any]],
) -> ApprovedInstruction | None:
    """Extract EpisodeOfCare discharge note only when clinician approval & Provenance are verified."""
    ep_id = str(episode.get("id") or "").strip()
    if not ep_id or episode.get("status") != "finished":
        return None

    note_text = ""
    discharged_by_ref = ""
    discharge_date = ""
    for ext in episode.get("extension") or []:
        if not isinstance(ext, dict):
            continue
        url = str(ext.get("url") or "").strip()
        if url == _DISCHARGE_NOTE_EXT:
            note_text = str(ext.get("valueString") or "").strip()
        elif url == _DISCHARGED_BY_EXT:
            ref_obj = ext.get("valueReference") or {}
            if isinstance(ref_obj, dict):
                discharged_by_ref = str(ref_obj.get("reference") or "").strip()
        elif url == _DISCHARGE_DATE_EXT:
            discharge_date = str(ext.get("valueDate") or ext.get("valueDateTime") or "").strip()

    if not note_text or not discharge_date or not discharged_by_ref.startswith("Practitioner/"):
        return None

    expected_target = f"EpisodeOfCare/{ep_id}"
    provenance_verified = False
    for prov in provenances:
        if not isinstance(prov, dict):
            continue
        targets = [
            str(t.get("reference") or "").strip()
            for t in (prov.get("target") or [])
            if isinstance(t, dict)
        ]
        if not any(t == expected_target or t.endswith(f"/{ep_id}") for t in targets):
            continue

        activity_text = str((prov.get("activity") or {}).get("text") or "").strip().lower()
        if activity_text and activity_text != "discharge":
            continue

        agents = prov.get("agent") or []
        if any(
            isinstance(ag, dict)
            and str((ag.get("who") or {}).get("reference") or "").strip() == discharged_by_ref
            for ag in agents
        ):
            provenance_verified = True
            break

    if not provenance_verified:
        return None

    return ApprovedInstruction(
        source_reference=expected_target,
        title="Clinician Discharge Note",
        text=note_text,
    )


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
    provenances = [r for r in (resources.get("Provenance") or []) if isinstance(r, dict)]
    resolved_binaries = (bundle or {}).get("_resolved_binary_texts") or {}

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
        text = _decode_doc_text(doc, resolved_binaries=resolved_binaries)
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

    # 2b. Verified EpisodeOfCare clinician discharge notes (requires status=finished + Provenance)
    seen_texts = {ins.text for ins in approved_instructions}
    for ep in episodes:
        ep_instruction = _extract_verified_episode_discharge_note(ep, provenances)
        if ep_instruction and ep_instruction.text not in seen_texts:
            approved_instructions.append(ep_instruction)
            seen_texts.add(ep_instruction.text)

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
