---
name: pha-orchestration
description: |
  Coordinates the Personal Health Agent (PHA) specialist team: Data Science,
  Domain Expert, and Health Coach. Plans which specialists to invoke, checks
  consistency across their outputs, and synthesizes one grounded user response.
---

# Personal Health Agent Orchestration

## Purpose

Route every consumer health request to the right subset of specialists instead of
answering complex multi-domain questions with one monolithic step:

| Specialist | Agent Name | When to Invoke |
|---|---|---|
| Data Science | `pha_data_science` | Wearable time-series, sleep/HRV/steps trends, biomarkers, correlations, averages, deltas, anomalies |
| Domain Expert | `pha_domain_expert` | Clinical guidelines, reference ranges, symptoms, physiology, medication/condition facts, FHIR lookups |
| Health Coach | `pha_health_coach` | Goal setting, habit plans, barriers, motivation, multi-turn behavior change, storing user goals/preferences |

## Routing Rules

1. **Plan explicitly** before delegating: decide the minimal set of specialists needed.
2. **Quantitative before interpretation**: when a question needs personal data analysis AND medical context, run `pha_data_science` first, then pass its exact computed summary to `pha_domain_expert`.
3. **Ground coaching in facts**: when building a plan or coaching response, pass relevant DS numbers and DE guidance to `pha_health_coach`.
4. **Single-specialist queries**: invoke only the matching specialist (do not waste calls on irrelevant ones).

## Reflection & Synthesis Checklist

Before returning the final answer:
- Every number must trace directly to `pha_data_science` or user-supplied data (never recompute or round into a different claim).
- Clinical statements must stay educational and grounded in `pha_domain_expert` output with caveats.
- Clearly state what data was **missing or unavailable** rather than guessing.
- Never diagnose disease, prescribe medication, or change dosages.
- Recommend prompt professional care for red-flag symptoms (e.g., chest pain, severe shortness of breath, fainting, neurological changes).
- Keep the final response cohesive, empathetic, and structured around the user's question.
