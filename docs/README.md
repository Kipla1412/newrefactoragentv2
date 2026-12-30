# Documentation

Architecture and operations notes for this framework.

| Document | Covers |
|---|---|
| [installation.md](installation.md) | **Start here** — prerequisites, install, `.env`, running the API and CLI, troubleshooting |
| [customagents.md](customagents.md) | The config-driven agent system: two-level YAML, `enabled` gating, `AgentFactory`, the ToolRegistry boundary |
| [customagents/new-agent.md](customagents/new-agent.md) | **Build guide** — how to add a new agent, step by step, with the registration checklist and failure modes |
| [customagents/](customagents/README.md) | One doc per agent — files, configuration, runtime flow, contracts, testing |
| [customagents/pha-agent.md](customagents/pha-agent.md) | **Personal Health Agent (PHA)** — multi-agent orchestrator, Data Science (local Python), Domain Expert (web search + FHIR MCP), Health Coach (user-scoped memory) |
| [litellm.md](litellm.md) | The provider layer: model resolution, credential strategies, streaming, retry/fallback, routing |
| [skills.md](skills.md) | Reusable per-request instruction sets and how an agent activates one |
| [evaluation.md](evaluation.md) | The shared evaluation engine: layers, real-time + offline modes, metric registry, MLflow DeepEval scorers, the PHI gate |
| [memory.md](memory.md) | Procedural memory: reusable workflows and validated tool sequences, why Mem0 was not used, isolation and privacy |
| [endoscopy.md](endoscopy.md) | **Operations guide** — the endoscopy triage pipeline: one-time Modal setup, the 11-step sandbox call path, verifying real weights vs fallback, troubleshooting |
| [customagents/clinical-terminology.md](customagents/clinical-terminology.md) | Clinical extraction terminology: per-request Session isolation, ValueSet retrieval service, ContextManager injection, prompt rules, validation gate, tests |
| [logging.md](logging.md) | The reusable logging layer: configuration, structured output, PHI/secret safety |

## Quick route map

Agent HTTP endpoints, the agents they require, and the WebSocket routes are
listed in the [agent index](customagents/README.md#route-map).
