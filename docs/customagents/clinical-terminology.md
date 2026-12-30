# Clinical Terminology Retrieval (Clinical Extraction)

How the Clinical Extraction Agent gets the clinic's coded vocabulary, and why it
looks the way it does. Implemented across Phases 1–4.

## Why this exists

The extraction agent turns a SOAP note + assessment into FHIR-style resources
(conditions, observations, medication requests, service requests). The codes it
may use come from clinic-controlled **FHIR ValueSets** — each clinic has its own,
exposed through a GraphQL terminology gateway. Hard-coding a code list would make
every new clinic a code change. So:

- the **caller** sends the ValueSet URLs it wants honoured (`valueSets`),
- the backend **retrieves** those lists once per request,
- the retrieved lists become **context** for the LLM, not a tool it can choose to call.

## End-to-end flow

```
POST /agent/clinical-extraction
  body: { soap, assessment?, valueSets? }
        │
        ▼
api/routers/clinical.py::generate_clinical_extraction
  1. request_id = uuid4().hex
  2. session = SessionManager.get_session(user_id, config, session_id=request_id)   ← isolation
  3. session.auth_token = request.state.token
     session.metadata["value_sets"] = [...]; session.metadata["request_id"] = request_id
  4. terminology = await retrieve_value_set_terminology(value_sets, token, config, request_id)
     session.metadata["terminology"] = [...per-ValueSet dict...]                     (skipped if no valueSets)
        │
        ▼
customagents/reportagent/clinicalextraction.py::ClinicalExtractionAgent.generate
  5. context_manager.clear() → set_system_prompt() →
     add_user_message(SOAP + assessment JSON) →
     add_user_message(terminology JSON)          ← added AFTER clear, so it survives
  6. start_mlflow_run → _agentic_loop() → end_mlflow_run
  7. _parse_output() (strip fences, json.loads)
  8. validate_clinical_extraction(parsed, terminology)   (module: services/clinical_terminology/validation.py)
        │
        ▼
ClinicalExtractionResponse { conditions, observations, medicationRequests, serviceRequests }
```

## Phase 1 — Request schema and per-request Session isolation

- `api/routers/schemas.py`: `ValueSetRef(url, use, description)` — all three
  non-empty. `value_sets` on `ClinicalExtractionRequest` accepts JSON
  `valueSets` **and** the Python name (`AliasChoices`), defaults to `[]`;
  `soap` and `assessment` unchanged → existing callers keep working.
- `api/routers/clinical.py`: each request gets `session_id=uuid4().hex`, so the
  lookup key becomes `<user_id>:<uuid>` instead of `<user_id>:default`. That
  gives each request its own `Session`, `tool_registry`, `context_manager`,
  `metadata` and `auth_token` — no cross-request overwrites. `SessionManager`
  itself was not changed.

## Phase 2 — Retrieval service (`services/clinical_terminology/__init__.py`)

A plain async function — **not** a Tool, not registered in ToolRegistry, never
visible to the model.

```python
async def retrieve_value_set_terminology(
    value_sets, auth_token, config=None, request_id=None,
    *, endpoint=None, timeout=5.0, transport=None,
) -> TerminologyResult
```

- One `httpx.AsyncClient` shared across all pages and ValueSets.
- Fixed GraphQL `EXPAND_QUERY`; only variables vary: `{url, q: None, limit: 100, offset}`.
- Pagination by `offset` until short page / `offset >= total` / `MAX_PAGES`
  (sets `status="error"`, `error_kind="truncated"` if exhausted) /
  **repeated concept codes** (a server ignoring `offset` is flagged
  `error_kind="malformed"` and stops).
- Endpoint resolution: `endpoint` arg → `config.fhir_gql_endpoint` → env
  `FHIR_GQL_ENDPOINT` — never hardcoded. Same token, `Authorization: Bearer`.
- Per-ValueSet `status` (`ok`/`error`) and `error_kind`: `auth` (401), `forbidden`
  (403), `invalid_valueset` (400/404), `rate_limited` (429 after Retry-After),
  `timeout`, `connection`, `unavailable` (5xx), `malformed`, `truncated`, `config`.
- One retry on timeout / connection / 5xx / 429; none on 4xx.
- Never raises; a failed ValueSet keeps `concepts=[]` and the others survive.
- Logs one line per ValueSet: url, status, error_kind, concept count, ms,
  request_id — never the token or payload.

## Phase 3 — Getting terminology into the model's context

- Router stores the normalised result in `session.metadata["terminology"]`:
  per ValueSet `url`, `title`, `use`, `description`, `status`, `error_kind`,
  `total`, and `concepts[{system, code, display, definition, synonyms}]`.
- `ClinicalExtractionAgent.generate()` appends
  `terminology_context_message(terminology)` as a **second user message** after
  the SOAP document. It is plain JSON with a preamble telling the model the
  ValueSets marked `status=error` are unavailable and must not be guessed.
- Ordering matters: `generate()` starts with `context_manager.clear()`, so the
  terminology message must be added **after** that call.

## Prompt rules (clinicalprompt.py)

- Codes/system/valueSetUrl may only be copied verbatim from concepts in the
  `clinic_terminology` message (`status: "ok"`, matching `use` path).
- `Condition.code` → `conditions`, `Observation.code` → `observations`,
  `ServiceRequest.code` → `serviceRequests`; `medicationRequests` are never coded.
- **Never omit** an ordered service because no concept matches: keep the
  doctor-facing `display` and set `code`/`system`/`valueSetUrl` to `null`.
- `display` stays the doctor's wording; never replace it with a long official
  LOINC/SNOMED description.
- The model must not emit `validationStatus` — validation is Python's job.

## Phase 4 — Code validation (status)

Active. `api/routers/schemas.py` adds optional `code`, `system`, `valueSetUrl`,
and `validationStatus` (`valid` | `invalid` | `unchecked`) fields on all four
recommendation models via `_CodedClinicalItem`.
`customagents/reportagent/clinicalextraction.py` calls
`validate_clinical_extraction(parsed, terminology)` after `_parse_output()`:

- Exact `use` mapping: `Condition.code` → `conditions`, `Observation.code` →
  `observations`, `ServiceRequest.code` → `serviceRequests`.
- `medicationRequests` is intentionally unmapped and stays uncoded/`unchecked`.
- Unknown `use` paths are ignored; LLM-supplied `validationStatus` is ignored.
- Missing concepts are left `unchecked` (never falsely `invalid`) when
  retrieval failed, was incomplete, or was truncated.

## Testing

| File | What it covers |
|---|---|
| `test/test_clinical_value_sets.py` | schema acceptance/validation; per-request Session isolation |
| `test/test_clinical_terminology_service.py` | retrieval service with `httpx.MockTransport` (pagination, retries, error kinds, logging safety) |
| `test/test_clinical_terminology_context.py` | router orchestration + ContextManager ordering |
| `test/test_clinical_prompt_terminology.py` | prompt rules for preserving unmatched services |
| `test/test_clinical_extraction_live_prompt.py` | **opt-in** real-LLM test (skipped unless `ENDO_RUN_LIVE_EXTRACTION=1`) |
| `test/test_clinical_extraction.py` | existing mocked extraction tests |
| `test/test_clinical_terminology_validation.py` | validation tests (pre-existing) |

Run them with `uv run pytest test/test_clinical_*.py -q`. For the live check:

```bash
ENDO_RUN_LIVE_EXTRACTION=1 uv run pytest test/test_clinical_extraction_live_prompt.py -q -s
```

## Configuration and security

- `FHIR_GQL_ENDPOINT` (or `config.fhir_gql_endpoint`) — GraphQL endpoint.
  `VISION_MODEL_NAME` etc. are unrelated to this flow; the LLM comes from the
  agent/model config (`clinical_model`).
- Bearer token is taken from the incoming request (`request.state.token`) and
  lives only on the per-request Session; it is never logged, and retrieval
  forwards the same token in the `Authorization` header.
- No SOAP/assessment text is logged; terminology logs carry metadata only.
- ValueSet URLs are supplied per request — never hardcoded.

## Known limitations

- Retrieval runs **once per HTTP request**; a follow-up request re-retrieves.
- `X-Request-ID` from the caller is not captured; `request_id` is local (`uuid4`).
- The retrieval service is written not to raise; an unexpected exception would
  surface as the router's 500.
- Exact clinic `use` paths for `Condition.code` and `Observation.code` (and
  whether `MedicationRequest` will ever be mapped here) remain to be confirmed
  with HMS configuration.
- `api/routers/workflow.py` does not yet perform terminology retrieval.
