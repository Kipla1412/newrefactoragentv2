# Personal Health Agent (PHA)

A multi-agent consumer health team built on dedicated `Agent` subclasses with
pure agent-to-agent orchestration (no delegation tools, no Modal sandbox).

Each agent has its own class, prompt, `SKILL.md`, configuration file, and
strictly scoped tool set.

## Agents

| Logical Name | Class | `AgentType` | Skill | Tools | History Policy |
|---|---|---|---|---|---|
| `pha_orchestrator` | `PHAOrchestratorAgent` | `PHA_ORCHESTRATOR` | `pha-orchestration` | None (`[]`) | Reads full recent turns |
| `pha_data_science` | `PHADataScienceAgent` | `PHA_DATA_SCIENCE` | `pha-data-science` | `pha_python_analysis` | `user_only` |
| `pha_domain_expert` | `PHADomainExpertAgent` | `PHA_DOMAIN_EXPERT` | `pha-domain-expert` | `web_search` + runtime `fhir__*` MCP | `full_recent` |
| `pha_health_coach` | `PHAHealthCoachAgent` | `PHA_HEALTH_COACH` | `pha-health-coach` | `pha_user_memory` | `full_recent` |

## Files

| Piece | Location |
|---|---|
| Orchestrator & SOLID collaborators | `customagents/phaagent/phaagent.py` |
| Shared specialist base class | `customagents/phaagent/base.py` |
| Specialist agents | `customagents/phaagent/data_science_agent.py`, `domain_expert_agent.py`, `health_coach_agent.py` |
| Prompts | `customagents/phaagent/phaprompt.py` (registered in `registries/prompt_registry.py`) |
| Per-agent configs | `customagents/phaagent/config.yaml`, `data_science.config.yaml`, `domain_expert.config.yaml`, `health_coach.config.yaml` |
| Skills | `skills/library/pha-orchestration/`, `pha-data-science/`, `pha-domain-expert/`, `pha-health-coach/` |
| Built-in tools | `tools/builtin/python_analysis.py`, `web_search.py`, `user_memory.py` |
| HTTP route | `api/routers/pha.py` (`POST /api/agent/pha`) |
| Interactive CLI harness | `test/runnabletest/check_pha.py` |
| Unit tests | `test/test_pha_agent.py`, `test/test_pha_tools.py` |

## Orchestrator Architecture (SOLID)

`PHAOrchestratorAgent` coordinates the specialist agents directly through four
small protocols injected into `__init__` (defaults are wired automatically):

| Collaborator | Protocol | Responsibility |
|---|---|---|
| `LLMRoutingPlanner` | `RoutingPlanner` | Selects the minimal ordered list of specialist agents using `LLMClient` (no tools) |
| `PHASpecialistSessionProvider` | `SpecialistSessionProvider` | Creates/closes isolated child `Session`s, inherits `user_id` & `auth_token`, binds `pha_user_memory` |
| `AgentSpecialistInvoker` | `SpecialistInvoker` | Instantiates each specialist via `specialist_factory` (default: `AgentFactory.create`), collects events into `SpecialistResult`, isolates errors |
| `LLMSynthesizer` | `ResponseSynthesizer` | Reflects across specialist outputs + conversation history and streams the final reply |

Specialists are declared in `SPECIALISTS` (`customagents/phaagent/phaagent.py`).
Adding a specialist means adding a class extending `PHASpecialistAgent`, its
prompt/config/skill, registry entries, and one `SpecialistSpec` entry.

## Request Flow

```text
POST /api/agent/pha  { "message": "...", "session_id": "...", "skill": null }
  │  JWT auth + require_permission("consultagent", "chat")
  │  SessionManager.get_session(user_id, session_id, config)
  ▼
PHAOrchestratorAgent.run(message, skill)
  │  • Activates pha-orchestration skill & scoped memory
  │  • Opens root MLflow agent_span (nested specialist spans omit run_id)
  │  • Reads bounded prior turns from Session.context_manager
  │
  ├─ 1. LLMRoutingPlanner.plan()          → ordered RoutingSteps
  ├─ 2. For each step (sequential handoff):
  │        • Applies spec.history_policy (data minimization)
  │        • Appends prior within-turn SpecialistResults (DS → DE → HC)
  │        • Emits agent_start (NDJSON: specialist_start)
  │        • AgentSpecialistInvoker.invoke() runs the dedicated specialist agent
  │        • Emits agent_end   (NDJSON: specialist_end)
  ├─ 3. LLMSynthesizer.synthesize()       → streams text_delta / text_complete
  └─ finally: schedules real-time evaluation & ends MLflow run
```

## Multi-Turn Conversation History

PHA reuses the framework's existing `Session` and `ContextManager` — no separate
history store or memory database is introduced.

- `SessionManager` isolates histories by `f"{user_id}:{session_id or 'default'}"`.
- `extract_prior_history(session, current_message, max_messages=8, max_chars=4000)`
  reads `session.context_manager.get_messages()`, excludes `system`/`tool`
  entries, strips the trailing copy of the current user message so it is never
  duplicated, and trims to the most recent turns within budget.
- Per-specialist `history_policy`:
  - `user_only` (`pha_data_science`): forwards recent user messages only (keeps
    earlier wearable/lab data while avoiding prior assistant medical/coaching prose).
  - `full_recent` (`pha_domain_expert`, `pha_health_coach`): forwards bounded
    recent `user` and `assistant` turns inside `<conversation_history>` tags.
  - `none`: forwards no prior turns.

## Built-in Tools & Security

### `pha_python_analysis` (`tools/builtin/python_analysis.py`)
- Executes quantitative Python locally (**no Modal sandbox**) over in-memory
  `DATA` (`DATA_PATH` is `None`).
- **Auto-detects `bwrap` (bubblewrap)** for unprivileged OS namespace isolation
  (`--unshare-all`, read-only Python runtime mounts, no mount of the repo,
  `.env`, or `data/user_memory/`).
- When `bwrap` is unavailable, runs in `restricted_subprocess` mode with:
  - Scrubbed environment (zero inherited secrets; BLAS/OpenMP threads pinned to `1`)
  - Kernel limits (`RLIMIT_CORE=0`, `RLIMIT_CPU`, `RLIMIT_FSIZE=1 MiB`,
    `RLIMIT_NOFILE=64`, `RLIMIT_AS=1 GiB`) and process-group kill on timeout
  - Input/output caps (`20,000` chars code, `2 MiB` JSON data, `8,000` chars output)
  - Pre-import of allowlisted modules followed by an irremovable PEP 578
    `sys.addaudithook` and minimal `__builtins__`
  - AST pre-check (`validate_analysis_code`) as UX/defense-in-depth **only**
- Every call returns `metadata["isolation_level"]` (`"bubblewrap"` or
  `"restricted_subprocess"`) and `metadata["os_isolated"]`. Pass
  `require_os_isolation=True` to fail closed when `bwrap` is absent.
- Restricted features: `open()`, file-based `pandas`/`numpy` I/O, `getattr`/
  `globals`/`locals`/`vars`, networking, subprocesses, and non-allowlisted imports.

### `web_search` (`tools/builtin/web_search.py`)
- Strategy backends behind `SearchBackend`:
  - `tavily` (preferred in `backend="auto"` when `TAVILY_API_KEY` and `tavily`
    are installed; reuses `TavilyClient`, defaults to `search_depth="basic"`).
  - `duckduckgo` (`ddgs` zero-key fallback; over-fetches and ranks trusted
    health domains first).
- Default authoritative health domains: `mayoclinic.org`, `cdc.gov`, `who.int`,
  `nih.gov`, `clevelandclinic.org`, `webmd.com`, `healthline.com`.
- Async timeout (`15.0s`), structured errors (`status="timeout"|"failed"`), and
  outgoing PHI guard (`detect_phi_in_query`) blocking email, SSN, phone, MRN,
  and DOB patterns (`status="blocked_phi"`).

### `pha_user_memory` (`tools/builtin/user_memory.py`)
- Backed by `ScopedUserMemory` (SHA-256 user-isolated note files).
- `PHAHealthCoachAgent._prepare_session_tools()` locks `bound_user_id` to
  `session.metadata["user_id"]` so the model cannot read or write another user's
  notes.

## Configuration

Enable all four agents in `agents.yaml` (required to mount `POST /api/agent/pha`):

```yaml
agents:
  pha_orchestrator:  { enabled: true }
  pha_data_science:  { enabled: true }
  pha_domain_expert: { enabled: true }
  pha_health_coach:  { enabled: true }
```

Optional environment variable:
- `TAVILY_API_KEY` — enables Tavily backend in `web_search` (`backend="auto"`).
  Without it, `web_search` falls back to `ddgs`.

## Testing

### Interactive Local Harness
```bash
uv run python test/runnabletest/check_pha.py --agent orch --user alice
uv run python test/runnabletest/check_pha.py --agent ds
uv run python test/runnabletest/check_pha.py --agent de
uv run python test/runnabletest/check_pha.py --agent hc --user alice
```

Useful commands inside the loop: `/sample`, `/safety`, `/agent <orch|ds|de|hc>`,
`/user <id>`, `/history`, `/clear`, `/help`, `/exit`.

### Automated Tests
```bash
.venv/bin/pytest test/test_pha_agent.py test/test_pha_tools.py -q
```

### API Call Example
```bash
curl -N -X POST http://127.0.0.1:8000/api/agent/pha \
  -H "Authorization: Bearer <YOUR_JWT_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "pha-test-001",
    "message": "Average my last 5 days of sleep: Mon 6.2, Tue 7.1, Wed 5.8, Thu 7.4, Fri 6.5"
  }'
```

## Known Limitations
- On hosts without `bubblewrap` (e.g., WSL2 environments where `unshare -Ur` is
  disabled), `pha_python_analysis` runs in `restricted_subprocess` mode
  (`os_isolated: false`). Use `bubblewrap` or a dedicated container with
  `require_os_isolation=True` for untrusted multi-tenant workloads.
- `SessionManager` stores `ContextManager` histories in memory only.
- `pha_user_memory` writes with `agent_id="pha_health_coach"`, while
  `Session._load_memory()` reads with `agent_id=None`.
- Follow-up improvements tracked from review: skip MCP init and `auth_token`
  forwarding for non-MCP specialists, add `llm_span` / error handling to planner
  and synthesizer, cap/deduplicate planned steps, and add a PHA evaluation dataset.
