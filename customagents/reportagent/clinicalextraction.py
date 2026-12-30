import json
import re
from typing import Any, Dict

from agent.agent import Agent
from agent.events import AgentEventType, AgentType
from services.clinical_terminology.validation import validate_clinical_extraction
from .clinicalprompt import CLINICAL_EXTRACTION_PROMPT

def terminology_context_message(terminology: list[dict[str, Any]]) -> str:
    """Render retrieved clinic terminology for the ContextManager.

    ValueSets are grouped and keep their provenance; a ValueSet whose retrieval
    failed is shown with its error kind and no concepts, so the model can tell
    "unavailable" from "empty".
    """
    body = json.dumps({"clinic_terminology": terminology}, indent=2, ensure_ascii=False)
    return (
        "Retrieved clinic terminology for this consultation. Use ONLY codes listed "
        "here; ValueSets marked status=error are unavailable and must not be "
        "guessed.\n" + body
    )


_EXPECTED_KEYS = (
    "conditions",
    "observations",
    "medicationRequests",
    "serviceRequests",
)


class ClinicalExtractionAgent(Agent):
    def __init__(self, config, session=None):
        super().__init__(
            config,
            CLINICAL_EXTRACTION_PROMPT,
            AgentType.CLINICAL_EXTRACTION,
        )
        if session is not None:
            self.session = session

    async def generate(
        self,
        soap_note: Dict[str, Any],
        assessment_report: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        if getattr(self, "session", None) is None:
            return {"error": "SESSION_NOT_INITIALIZED"}

        if not self.session.context_manager:
            await self.session.initialize()

        self.session.agent_name = "ClinicalExtractionAgent"
        self.session.context_manager.clear()
        self.session.context_manager.set_system_prompt(self.system_prompt)

        clinical_document: Dict[str, Any] = {"soap": soap_note}
        if assessment_report:
            clinical_document["assessment"] = assessment_report

        self.session.context_manager.add_user_message(
            json.dumps(clinical_document, indent=2, ensure_ascii=False)
        )

        # Added after clear(), so it survives into the agentic loop. Kept as a
        # separate, structured message from the SOAP document.
        terminology = (self.session.metadata or {}).get("terminology") or []
        if terminology:
            self.session.context_manager.add_user_message(terminology_context_message(terminology))

        self.session.start_mlflow_run("Clinical Concept Extraction")
        delta_chunks: list[str] = []
        complete_text: str | None = None
        error_messages: list[str] = []

        try:
            async for event in self._agentic_loop():
                if event.type == AgentEventType.TEXT_DELTA:
                    delta_chunks.append(event.data.get("content", ""))
                elif event.type == AgentEventType.TEXT_COMPLETE:
                    content = event.data.get("content")
                    if content:
                        complete_text = content
                elif event.type == AgentEventType.AGENT_ERROR:
                    message = (event.data or {}).get("error")
                    if message:
                        error_messages.append(str(message)[:500])

            raw_output = complete_text if complete_text is not None else "".join(delta_chunks)
            if not raw_output.strip():
                if error_messages:
                    return {"error": f"Clinical extraction failed: {error_messages[-1]}"}
                return {"error": "EMPTY_MODEL_OUTPUT"}

            parsed = self._parse_output(raw_output)
            if "error" in parsed:
                return parsed
            return validate_clinical_extraction(parsed, terminology)
        except Exception as e:
            return {"error": f"Clinical extraction failed: {e}"}
        finally:
            try:
                self.session.end_mlflow_run()
            except Exception:
                pass

    def _parse_output(self, raw_text: str) -> Dict[str, Any]:
        cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw_text, flags=re.IGNORECASE).strip()

        # Fallback: slice from first '{' to last '}' if model wrapped JSON in prose
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        candidate = cleaned[start : end + 1] if start != -1 and end != -1 and end > start else cleaned

        try:
            parsed = json.loads(candidate)
            if not isinstance(parsed, dict):
                return {
                    "error": "JSON_PARSING_FAILED",
                    "details": "Top-level JSON value must be an object",
                    "raw_output": raw_text[:1000],
                }
            return {
                key: parsed.get(key) if isinstance(parsed.get(key), list) else []
                for key in _EXPECTED_KEYS
            }
        except Exception as e:
            return {
                "error": "JSON_PARSING_FAILED",
                "details": str(e),
                "raw_output": raw_text[:1000],
            }