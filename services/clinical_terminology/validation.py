"""Deterministic Python validation for coded clinical extraction output.

Validates LLM-proposed ``(code, system)`` pairs strictly against complete,
successfully retrieved FHIR ValueSets authorized for each output category.
No network calls, no fuzzy matching, and never trusts LLM ``validationStatus``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal

ValidationStatus = Literal["valid", "invalid", "unchecked"]

# Exact FHIR element path -> ClinicalExtractionResponse category.
# MedicationRequest is intentionally not mapped in this workflow.
FHIR_USE_TO_CATEGORY: dict[str, str] = {
    "Condition.code": "conditions",
    "Observation.code": "observations",
    "ServiceRequest.code": "serviceRequests",
}

ALL_CATEGORIES: tuple[str, ...] = (
    "conditions",
    "observations",
    "medicationRequests",
    "serviceRequests",
)

_INVALID_STATUS: ValidationStatus = "invalid"
_UNCHECKED_STATUS: ValidationStatus = "unchecked"
_VALID_STATUS: ValidationStatus = "valid"


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _is_complete_value_set(entry: dict[str, Any]) -> bool:
    """Return True only when a ValueSet retrieval succeeded without truncation."""
    if entry.get("status") != "ok":
        return False
    if entry.get("error_kind") is not None:
        return False
    if entry.get("truncated") is True:
        return False
    if entry.get("complete") is False:
        return False

    concepts = entry.get("concepts")
    if not isinstance(concepts, list):
        return False

    total = entry.get("total")
    if isinstance(total, int) and not isinstance(total, bool) and len(concepts) < total:
        return False

    return True


@dataclass
class _CategoryIndex:
    applicable_count: int = 0
    has_incomplete_or_failed: bool = False
    # (code, system) -> deduplicated authorized ValueSet URLs (insertion order)
    concept_urls: dict[tuple[str, str], list[str]] = field(
        default_factory=lambda: defaultdict(list)
    )


def _build_index(
    terminology: list[dict[str, Any]] | None,
) -> dict[str, _CategoryIndex]:
    index: dict[str, _CategoryIndex] = {
        cat: _CategoryIndex() for cat in FHIR_USE_TO_CATEGORY.values()
    }

    for entry in terminology or []:
        if not isinstance(entry, dict):
            continue

        use = _clean_str(entry.get("use"))
        category = FHIR_USE_TO_CATEGORY.get(use) if use else None
        if category is None:
            # Unknown or unmapped use paths (including MedicationRequest) are ignored.
            continue

        cat_index = index[category]
        cat_index.applicable_count += 1

        if not _is_complete_value_set(entry):
            cat_index.has_incomplete_or_failed = True
            continue

        url = _clean_str(entry.get("url"))
        if not url:
            cat_index.has_incomplete_or_failed = True
            continue

        for concept in entry["concepts"]:
            if not isinstance(concept, dict):
                continue
            code = _clean_str(concept.get("code"))
            system = _clean_str(concept.get("system"))
            if not code or not system:
                continue
            urls = cat_index.concept_urls[(code, system)]
            if url not in urls:
                urls.append(url)

    return index


def _clear_coding(item: dict[str, Any], status: ValidationStatus) -> dict[str, Any]:
    updated = dict(item)
    updated["code"] = None
    updated["system"] = None
    updated["valueSetUrl"] = None
    updated["validationStatus"] = status
    return updated


def _validate_item(
    category: str,
    item: dict[str, Any],
    cat_index: _CategoryIndex | None,
) -> dict[str, Any]:
    # Always preserve display and clinical fields; ignore LLM-supplied validationStatus.
    if cat_index is None:
        # Unmapped category (e.g., medicationRequests): keep uncoded and unchecked.
        return _clear_coding(item, _UNCHECKED_STATUS)

    code = _clean_str(item.get("code"))
    system = _clean_str(item.get("system"))

    # No code or system proposed -> plain-text recommendation, unchecked.
    if code is None and system is None:
        return _clear_coding(item, _UNCHECKED_STATUS)

    # No applicable ValueSet supplied for this category -> cannot verify, leave unchecked.
    if cat_index.applicable_count == 0:
        return _clear_coding(item, _UNCHECKED_STATUS)

    # Partial (code without system, or system without code).
    if code is None or system is None:
        status = _UNCHECKED_STATUS if cat_index.has_incomplete_or_failed else _INVALID_STATUS
        return _clear_coding(item, status)

    matched_urls = cat_index.concept_urls.get((code, system))
    if matched_urls:
        updated = dict(item)
        updated["code"] = code
        updated["system"] = system
        # Provenance strictly from authorized ValueSets; None if ambiguous across >1.
        updated["valueSetUrl"] = matched_urls[0] if len(matched_urls) == 1 else None
        updated["validationStatus"] = _VALID_STATUS
        return updated

    # Not found in any complete, authorized ValueSet for this category.
    # If any applicable ValueSet failed, was incomplete, or was truncated, absence
    # cannot be proven — do not classify as invalid.
    status = _UNCHECKED_STATUS if cat_index.has_incomplete_or_failed else _INVALID_STATUS
    return _clear_coding(item, status)


def validate_clinical_extraction(
    extraction: dict[str, Any],
    terminology: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate all categories in a parsed clinical extraction payload.

    - Preserves ``display`` and all clinical-specific fields.
    - Clears ``code``, ``system``, and ``valueSetUrl`` whenever a code is not
      proven valid.
    - Computes ``validationStatus`` strictly in Python (ignoring any LLM value).
    - Normalizes missing or ``null`` sections to ``[]``.
    """
    index = _build_index(terminology)
    validated: dict[str, Any] = {}

    for category in ALL_CATEGORIES:
        raw_items = extraction.get(category)
        if not isinstance(raw_items, list):
            validated[category] = []
            continue

        cat_index = index.get(category)
        validated[category] = [
            _validate_item(category, item, cat_index)
            for item in raw_items
            if isinstance(item, dict)
        ]

    return validated
