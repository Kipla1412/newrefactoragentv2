# DischargeQAAgent (Post-Discharge Patient Q&A)

`DischargeQAAgent` answers patients' post-discharge surgical questions using
approved, patient-specific FHIR `DocumentReference` discharge instructions and
a structured 200-question surgical question bank. It is the
`AgentType.DISCHARGE_QA` agent.

Every question is classified into one of three decisions:
- **`answer`** — explicitly supported by the patient's approved discharge instructions with an exact `source_reference` and verbatim `source_quote`
- **`handoff`** — forwarded to the care team when instructions are missing, unapproved, conflicting, ambiguous, or require clinical judgement (`not_in_instructions`, `symptom`, `unclear`, `conflicting`)
- **`escalate`** — deterministic pre-LLM emergency escalation for red-flag text or emoji combinations

---

## Files

| File | Role |
|---|---|
| `customagents/discharge_qa/discharge_qa_agent.py` | `DischargeQAAgent` class (`Agent` subclass) |
| `customagents/discharge_qa/agent.py` | Re-export of `DischargeQAAgent` for `AgentFactory` |
| `customagents/discharge_qa/schemas.py` | `DischargeQARequest`, `DischargeQAResponse`, `ApprovedInstruction` |
| `customagents/discharge_qa/prompts.py` | `DISCHARGE_QA_PROMPT` (untrusted-input & evidence-only rules) |
| `customagents/discharge_qa/safety.py` | Deterministic multilingual + emoji emergency detection & fail-closed validator |
| `customagents/discharge_qa/fhir_context.py` | `build_discharge_context_from_bundle`, approval filtering, `text/plain` + base64 extraction |
| `customagents/discharge_qa/question_bank/__init__.py` | `QuestionBank`, `infer_surgery_type`, similarity retrieval |
| `customagents/discharge_qa/question_bank/discharge_qa_bank.json` | 200-question structured bank across 8 surgery types |
| `customagents/discharge_qa/config.yaml` | Per-agent YAML config (`tools: []`) |
| `services/medplum_client.py` | `ReadOnlyMedplumClient` (PKCE S256 auth, `GET`-only FHIR R4 reads) |
| `api/routers/discharge_qa.py` | `POST /api/agents/discharge-qa` route |
| `api/rate_limit.py` | In-memory sliding-window rate limiter (no Redis) |

---

## Configuration

`customagents/discharge_qa/config.yaml`:

```yaml
name: discharge_qa
model: clinical_model
prompt: discharge_qa
tools: []
```

`tools: []` and `self.allowed_tool_names = []` ensure `DischargeQAAgent` never
calls Medplum or builtin tools independently; patient-scoped FHIR retrieval is
handled by `ReadOnlyMedplumClient` (`GET`-only).

---

## Runtime & Safety Flow — `POST /api/agents/discharge-qa`

1. **Auth & Rate Limiting (`api/main.py`, `api/rate_limit.py`)**:
   - `auth_middleware` validates the Bearer JWT (`401` on missing/invalid token) and `require_permission("consultagent", "chat")` enforces permissions.
   - `rate_limit_middleware` applies an in-memory sliding-window limit keyed by SHA-256 of authenticated `sub`/`client_id` (`429` + `Retry-After`).
   - If the token carries a `patient_id` claim that does not match `body.patient_id`, the route returns `403`.
2. **Deterministic Emergency Gate (`safety.py`)**:
   - `detect_deterministic_emergency(question)` runs **before** Medplum or LLM calls.
   - Covers **English, Tamil, Tanglish, Hindi, and Arabic** phrases (bleeding, chest pain, breathing difficulty, unconsciousness, seizures, severe allergic reactions, suicidal/self-harm, overdose) and **emoji combinations** (`🤒🩸`, `🩸🩸`, `😵‍💫🫁`, `🫁❌`, `❤️‍🩹🩸`).
   - Always returns `decision="escalate"`, and `validate_and_enforce_response(..., pre_escalate=True)` prevents the LLM from ever downgrading it.
3. **Read-Only Medplum Context (`services/medplum_client.py`, `fhir_context.py`)**:
   - `ReadOnlyMedplumClient` authenticates via PKCE S256 (`/auth/login` → `/auth/profile` → `/oauth2/token`), refreshes on expiry/`401`, and issues `GET`-only requests scoped to the single `patient_id`.
   - `build_discharge_context_from_bundle()` filters `DocumentReference`s by patient ownership, `status == "current"`, `docStatus` (`final`/`amended`), and approval tags/extensions.
   - Fails closed to `HANDOFF` if instructions conflict (`conflicting`), an active `Flag` exists (`symptom`), or no approved instructions exist (`not_in_instructions`).
4. **Question Bank & Grounded LLM Reasoning**:
   - `infer_surgery_type()` identifies the procedure (`TKR`, `LAP_CHOLE`, `WHIPPLE`, `HEPATECTOMY`, `COLORECTAL`, `BARIATRIC`, `HERNIA`, `EDGE`).
   - `QuestionBank` matches against the 200-question bank and validates any `ANSWER` entry against the patient's own retrieved `DocumentReference` instructions.
   - Otherwise `_run_core_reasoning()` runs `_agentic_loop()` and `validate_and_enforce_response()` enforces strict 6-field JSON, valid `source_reference`, and verbatim `source_quote`, failing closed to `HANDOFF(reason="unclear")` on malformed output.

---

## Request & Response Schemas

### Request (`POST /api/agents/discharge-qa`)
```json
{
  "patient_id": "<patient-uuid-or-key>",
  "question": "When can I take a shower?",
  "session_id": "optional-session-id",
  "patient_language": "en"
}
```

### Response
```json
{
  "decision": "answer",
  "category": "wound_care",
  "reply_text": "You may shower gently after 48 hours and pat dry with a clean towel.",
  "source_reference": "DocumentReference/doc-001",
  "source_quote": "You may shower gently after 48 hours and pat dry with a clean towel.",
  "handoff_reason": null,
  "session_id": "optional-session-id"
}
```

---

## Environment Variables

| Variable | Purpose | Default |
|---|---|---|
| `MEDPLUM_BASE` | Hosted Medplum base or FHIR R4 URL | `https://app.pattacare.com/fhir/R4` |
| `MEDPLUM_EMAIL` | Medplum service account email | _(required for live Medplum)_ |
| `MEDPLUM_PASSWORD` | Medplum service account password | _(required for live Medplum)_ |
| `MEDPLUM_PROJECT` | Medplum project name/ID (e.g. `PattaCare`) | `""` |
| `API_RATE_LIMIT_ENABLED` | Enable in-memory rate limiting | `"true"` |
| `API_RATE_LIMIT_MAX_REQUESTS` | Max `/api/` requests per window | `"60"` |
| `API_RATE_LIMIT_WINDOW_SECONDS` | Sliding window duration in seconds | `"60"` |

---

## Tests

```bash
# Unit, safety, question bank, Medplum client, integration, API & rate-limit tests (mocked)
MLFLOW_ENABLED=false .venv/bin/python3 -m pytest \
  test/test_discharge_qa_agent.py \
  test/test_discharge_qa_question_bank.py \
  test/test_discharge_qa_multilingual_safety.py \
  test/test_medplum_readonly_client.py \
  test/test_discharge_qa_medplum_integration.py \
  test/test_discharge_qa_api.py \
  test/test_api_rate_limit.py \
  test/test_factory.py -v

# Opt-in live Medplum connectivity check (GET-only, no writes)
RUN_LIVE_MEDPLUM_TEST=1 .venv/bin/python3 -m pytest test/test_medplum_live_connectivity.py -v -s
```
