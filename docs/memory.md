# Procedural memory

Remembers **reusable procedures** — workflows, task strategies, validated
tool-calling sequences — per agent. It is *not* conversation history: `Session`,
`ContextManager`, the sliding window and compaction are untouched and remain the
only record of a conversation.

No vector store, no embedding provider.

## Why not Mem0

Mem0 was the requested integration. It was evaluated against its own docs and
issue tracker, and rejected **for this requirement**:

| Evidence | Consequence |
|---|---|
| OSS prerequisites: "a running vector store such as Qdrant or Postgres + pgvector" and "API keys for your chosen LLM and embedder providers" | a store and an embedder are mandatory |
| `Memory()` defaults to LLM + `text-embedding-3-small` + Qdrant + SQLite | cloud-by-default |
| `add(..., infer=False)` "stores raw messages" but **still performs N embedding calls** ([#7775](https://github.com/mem0ai/mem0/issues/7775)) | there is no write path without an embedder |
| `search()` returns a similarity `score` | retrieval is *nearest*, not *identity* |

Mem0's model is unstructured text + embedding + score. A procedure is structured
data + exact lookup + an approval lifecycle. Forcing one into the other buys an
embedder that adds no retrieval value and a vector index that cannot express
"approved version 2 for agent ehr".

**What exists instead:** `SqliteProcedureRepository` — the standard library, an
index on `(agent_id, task_type, status, version)`, nothing leaving the process.

**What is preserved:** `MemoryProvider` is a `Protocol`. A semantic backend is a
new class implementing it; the manager, policy, injector and agent hooks do not
change. `memory/adapters/mem0_adapter.py` documents the limitation in code and
`provider: mem0` raises with the reason rather than degrading silently.

## The lifecycle

```
Agent._agentic_loop()
  │
  ├─ with agent.use_memory()                     agent/agent.py
  │    └─ MemoryManager.recall(agent_id, user_id, task_type)
  │         ├─ ProcedureQuery → SqliteProcedureRepository.lookup()
  │         │     SQL: agent_id = ? AND status IN ('approved')
  │         │          AND (user_id IS NULL OR user_id = ?)
  │         └─ MemoryPolicy.permits_read() per procedure
  │    └─ ContextManager.set_memory_instructions(text)
  │         └─ build_system_prompt() appends "## Known procedures"
  │
  ├─ LLM runs, tools execute → ActionRecorder records each call
  │
  └─ finally: agent._schedule_memory_capture()   (never awaited)
       └─ MemoryManager.record()                 (returns immediately)
            └─ asyncio task → ProcedureExtractor.extract()
                 ├─ every action succeeded?      else refuse
                 ├─ ≥ 2 calls?                   else refuse
                 ├─ ≥ 2 distinct tools?          else refuse
                 └─ MemoryPolicy.permits_write()
                      ├─ agent enabled + learn_from_runs?
                      ├─ PHI screen on names/prose?  else refuse
                      └─ SqliteProcedureRepository.add_candidate(status=DRAFT)
```

A learned procedure is a **draft**. It reaches an agent only after
`approve()` — `MemoryPolicy.permits_read` refuses anything not `APPROVED`, and
`MemoryInjector.render` filters again.

## Configuration

```yaml
memory:
  enabled: false                 # master switch
  provider: structured           # "mem0" raises: see above
  path: ./data/memory.db
  persist_phi: false             # refuse patient-shaped procedures
  retention_days: 365
  max_procedures_per_agent: 200
  timeout: 2.0
  agents:
    ehr:
      enabled: false
      learn_from_runs: false
      require_approval: true
      task_types: [allergy-lookup, patient-core, contact-lookup]
      max_procedures: 3
```

Every default is closed: memory off, PHI off, approval required, learning off.

## Isolation

Three levels, each enforced where it cannot be bypassed:

| Level | Enforced by |
|---|---|
| Agent | `ProcedureQuery.agent_id` + the SQL predicate |
| User | `(user_id IS NULL OR user_id = ?)` in every read |
| Lifecycle | `status IN ('approved')` for injection, `DRAFT` on write |

`user_id=None` is **shared agent knowledge**; a set `user_id` is that user's.
`delete_scope(agent_id)` removes only shared rows, so deleting an agent cannot
destroy a user's own memory.

## Privacy

- `ActionRecord` stores tool names, argument **names**, success and duration —
  never values. So a procedure has no patient text to leak.
- `MemoryPolicy.contains_phi` additionally screens names and prose against a broad
  deny-list (`patient_id`, `mrn`, `dob`, `phone`, `address`, …).
- Nothing leaves the process: the structured provider has no network path.
- Raw contents are never logged: only counts, agent ids and reasons.

`ScopedUserMemory` replaces the old global `data/user_memory.json`, which had no
user scoping at all — one user's notes reached every user's prompt.

## Failure isolation

| Failure | Result |
|---|---|
| Store unreachable | `recall` returns empty with a reason; `stats["failed"]` increments |
| Capture raises | logged and swallowed in `_capture` |
| Capture slow | abandoned after `timeout` |
| No event loop | `record` returns False instead of blocking |
| Store fails at write | the agent turn is already complete; nothing user-visible |

## Operating it

```python
from memory.composition import get_memory_manager

manager = get_memory_manager(config)      # None unless memory.enabled
manager.recall(agent_id="ehr", user_id="alice", task_type="allergy-lookup")
manager.record_now(agent_id="ehr", actions=records, task_type="allergy-lookup")
manager.approve / provider.approve(procedure_id, "dr.smith")
await manager.drain(timeout=5)
```

## Status

**Implemented:** structured store, versioning/approve/retire, structured lookup,
validated extraction, per-agent policy, PHI screen, context injection, async
capture, drain, user scoping, failure isolation, Mem0 verdict.

**Not implemented, deliberately:** semantic retrieval (the port is ready; needs an
embedder), graph memory (Mem0 Platform only), automatic task-type inference
(config-driven, because a wrong guess injects the wrong procedure).

**Not integrated:** Mem0. Evaluated and refused, with evidence.
