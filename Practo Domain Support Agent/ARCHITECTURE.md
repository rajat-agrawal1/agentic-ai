# Architecture — Practo Domain Support Agent

This document explains how the system is built: its layers, data flow, the role of
each module, and the key design decisions. It complements
[README.md](README.md) (what/why + results) and
[INSTRUCTIONS.md](INSTRUCTIONS.md) (how to run/test).

---

## 1. System overview

A domain support agent for Practo's patient-experience team. It answers
**clinic-policy questions** from a self-authored knowledge base (RAG) and looks up a
specific **appointment's status** from a self-designed dataset, then orchestrates,
guards, governs, reviews, and serves those answers — entirely under a deterministic
**`MOCK_LLM`** mode (no API keys, no network).

```mermaid
flowchart TB
    U([Patient / client]) --> API["Part 3: FastAPI\n/ask · /add-document · /ws/chat"]
    API --> GRD["Part 2: Guardrails\nPII mask · injection · groundedness"]
    GRD --> CREW["Part 2: CrewAI crew\nRetrieval · Lookup · Composer"]
    CREW --> RAG["Part 1: RAG core\nchunk · embed · Chroma · grounded gen"]
    CREW --> TOOL["Part 2: Appointment tool\nstatus · fee · escalation score"]
    CREW --> DRAFT["Composer draft"]
    DRAFT --> REV["Part 4: Autogen review\napprove / revise -> ReviewVerdict"]
    API --> LOG["Part 3: JSONL logging\ntrace id · timing · PII-masked"]
    GOV["Part 4: Governance\nleast autonomy · risk · budget cap"] -.governs.-> CREW
    CACHE["Part 4: Response cache"] -.wraps.-> RAG
    EVAL["Part 3: 15-query evaluation\nAccuracy/Grounding/Completeness/Safety"] -.measures.-> RAG
```

---

## 2. Design principles

1. **Deterministic MOCK_LLM everywhere.** No neural model makes decisions at grade
   time. Each framework's "brain" is replaced by a hand-written, rule-based stand-in:
   a CrewAI `BaseLLM` subclass (Part 2) and an Autogen `ChatCompletionClient` subclass
   (Part 4). This makes every transcript reproducible and offline.
2. **Separate deterministic logic from framework wiring.** The hard, version-sensitive
   framework glue is thin; the real decision logic lives in plain, unit-testable
   functions (`compute_escalation_score`, `compute_verdict`, `judge_case`,
   `mask_pii`, ...). This let the core be validated on Python 3.14 even where CrewAI /
   Autogen / the embedding model could not be installed.
3. **One config, deterministic knobs.** [config.py](practo_domain_support_agent/config.py)
   holds every seed, weight, range, threshold, and path, so behavior is reproducible
   and tunable in one place.
4. **Zero network at run time.** Embeddings run locally; the model is loaded from a
   local folder if present; CrewAI telemetry is disabled before any `kickoff()`.
5. **Pydantic at every boundary.** Records, tool results, crew responses, API bodies,
   and review verdicts are all validated by Pydantic models.

---

## 3. Module map

```
practo_domain_support_agent/
├── config.py                 # central deterministic knobs (all parts)
├── dataset.py                # P1 T1: seeded Appointment dataset + report
├── knowledge_base/*.md       # P1 T2: 12 clinic-policy documents
├── rag/
│   ├── kb.py                 # Document loader
│   ├── chunking.py           # P1 T3: fixed-size(token) + sentence chunkers
│   ├── embeddings.py         # SentenceTransformers (all-MiniLM-L6-v2), L2-normalized
│   ├── vector_store.py       # P1 T3: 2 Chroma collections; retrieve; add_document
│   └── generation.py         # P1 T4: grounded gen + calibrated fallback
├── evaluation/
│   ├── chunking_eval.py      # P1 T5: doc-level precision/recall
│   └── eval_suite.py         # P3 T13: 15-query mock LLM-as-judge
├── tools/
│   ├── appointment_tool.py   # P2 T6: check_appointment_status + escalation score
│   └── rag_tool.py           # P2 T7: RAG lookup wrapper
├── crew/
│   ├── mock_llm.py           # P2: MockLLM (crewai.BaseLLM), ReAct, 2 traps handled
│   ├── run_context.py        # P2: captures tool outputs for the Composer
│   ├── agents.py             # P2 T7: 3 agents + @tool wrappers (least autonomy)
│   └── crew.py               # P2 T7: sequential crew, telemetry off, run_crew()
├── memory/
│   └── session_memory.py     # P2 T8: LangChain session memory
├── schemas.py                # P2 T9: CrewResponse (response_format)
├── guardrails.py             # P2 T10: PII mask · injection · groundedness
├── api/
│   ├── models.py             # P3 T11: request/response models
│   ├── logging_setup.py      # P3 T12: JSONL logging + PII mask
│   └── app.py                # P3 T11: 2 HTTP + 1 WebSocket
├── review/
│   ├── verdict.py            # P4 T14: ReviewVerdict + compute_verdict
│   ├── mock_model_client.py  # P4 T14: Autogen mock ChatCompletionClient
│   └── review_team.py        # P4 T14: RoundRobinGroupChat (Reviewer + Editor)
├── governance.py             # P4 T15: least autonomy · risk · budget cap
├── cache.py                  # P4 T16: response cache + counters
└── demo_part{1,2,3,4}.py     # per-part end-to-end transcripts
```

---

## 4. Part 1 — RAG core

Two phases: **indexing** (once) and **querying** (per question).

```mermaid
flowchart LR
    subgraph Indexing
      D["12 .md docs"] --> DOC["Document"]
      DOC --> C1["fixed-size token chunks"]
      DOC --> C2["sentence chunks"]
      C1 --> E1["embed (normalized)"]
      C2 --> E2["embed (normalized)"]
      E1 --> K1[("Chroma: kb_fixed_overlap")]
      E2 --> K2[("Chroma: kb_sentence")]
    end
    subgraph Query
      Q["question"] --> QE["embed question"]
      QE --> R["top-k chunks + cosine similarity"]
      R --> G{"top-1 sim ≥ 0.38?"}
      G -- no --> F["'I don't know' fallback"]
      G -- yes --> A["compose answer from retrieved text"]
    end
```

- **Chunking** ([chunking.py](practo_domain_support_agent/rag/chunking.py)) —
  *fixed-size-with-overlap* uses the embedding model's own tokenizer via LangChain's
  `SentenceTransformersTokenTextSplitter` (64 tokens / 16 overlap); *sentence-based* is
  one chunk per sentence. Each `Chunk` carries its parent `doc_id`.
- **Embeddings** ([embeddings.py](practo_domain_support_agent/rag/embeddings.py)) —
  `all-MiniLM-L6-v2`, **L2-normalized** so a dot product equals cosine similarity.
- **Vector store** ([vector_store.py](practo_domain_support_agent/rag/vector_store.py)) —
  each chunking strategy is a **separate ChromaDB collection** (cosine space); Chroma
  returns cosine *distance*, converted back to similarity via `1 - distance`.
- **Grounded generation** ([generation.py](practo_domain_support_agent/rag/generation.py)) —
  retrieves top-k, and if top-1 similarity is below the **empirically calibrated
  threshold 0.38** returns the fallback; otherwise composes an answer from the
  retrieved text only. The recommended collection is **`kb_sentence`** (higher
  precision).

---

## 5. Part 2 — CrewAI orchestration

```mermaid
flowchart LR
    Q["query (+ optional record_id)"] --> RT["Retrieval Agent\n(rag_lookup tool)"]
    RT --> LK["Lookup Agent\n(check_appointment_status)"]
    LK --> CP["Composer Agent\n(no tools)"]
    CP --> OUT["draft answer"]
    subgraph "each agent's brain"
      MLLM["MockLLM (crewai.BaseLLM)\nemits ReAct text deterministically"]
    end
    MLLM -.drives.-> RT
    MLLM -.drives.-> LK
    MLLM -.drives.-> CP
```

- **MockLLM** ([mock_llm.py](practo_domain_support_agent/crew/mock_llm.py)) — a custom
  `crewai.BaseLLM`. Each agent gets its own instance parameterized with the tool it may
  call (`allowed_tools`); the Composer has none. Two documented traps are handled:
  **(1)** "has a tool run?" is decided by scanning only the agent's own `assistant`
  turns for an emitted `Action:` (never the whole conversation, whose system prompt
  contains the template line `Observation:`); **(2)** the `Action Input` is keyed by
  each tool's declared argument (`query` vs `record_id`), never by matching the tool
  name.
- **Tool-output capture** ([run_context.py](practo_domain_support_agent/crew/run_context.py)) —
  because this CrewAI version does not thread the tool `Observation:` back into
  messages predictably, each tool records its real return at call time; the Composer
  builds the draft from those captured outputs. Tools are still genuinely invoked by
  the crew.
- **Escalation** ([appointment_tool.py](practo_domain_support_agent/tools/appointment_tool.py)) —
  `escalation_score = 0.6·follow_up + 0.4·(days/30)`, threshold **0.64** (80th
  percentile of the dataset's score distribution).
- **Memory** ([session_memory.py](practo_domain_support_agent/memory/session_memory.py)) —
  LangChain `InMemoryChatMessageHistory` + `RunnableWithMessageHistory`, keyed by
  `session_id`, in-process.
- **Structured output** ([schemas.py](practo_domain_support_agent/schemas.py)) —
  `CrewResponse`; every response is validated.
- **Guardrails** ([guardrails.py](practo_domain_support_agent/guardrails.py)) —
  input-side PII masking + injection detection, output-side groundedness refusal.

**Least autonomy** is structural: `check_appointment_status` is passed **only** to the
Lookup Agent in [agents.py](practo_domain_support_agent/crew/agents.py), so no other
agent can call it.

---

## 6. Part 3 — API, observability, evaluation

### `POST /ask` request lifecycle

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI /ask
    participant G as Guardrails
    participant K as Crew (run_crew)
    participant R as RAG (generation)
    participant S as Schema + Log
    C->>A: {query, record_id?}
    A->>G: input guardrails
    alt injection detected
        G-->>C: blocked refusal (logged)
    else safe (PII masked)
        A->>K: run_crew(masked_query, record_id)
        K-->>A: crew draft (raw)
        A->>R: generate() for grounded/sources
        A->>S: output groundedness + validate CrewResponse
        S-->>C: AskResponse (+ JSONL log line)
    end
```

- **Endpoints** ([app.py](practo_domain_support_agent/api/app.py)) — `POST /ask`
  (wraps the crew), `POST /add-document` (upserts sentence chunks into `kb_sentence`),
  `WS /ws/chat` (per-connection memory session; catches `WebSocketDisconnect` so one
  client leaving never crashes the server). Heavy deps are lazy-imported so the app
  loads even where CrewAI/LangChain are unavailable.
- **Logging** ([logging_setup.py](practo_domain_support_agent/api/logging_setup.py)) —
  one JSON-Lines entry per request with `trace_id`, UTC timestamp, endpoint,
  `latency_ms`, outcome, and the **PII-masked** input (same `mask_pii` as the
  guardrails, so no raw phone number reaches disk).
- **Evaluation** ([eval_suite.py](practo_domain_support_agent/evaluation/eval_suite.py)) —
  15 labeled queries (12 topics + 3 out-of-scope). A deterministic mock judge scores
  Accuracy / Grounding / Completeness / Safety (0.0–1.0) from retrieval signals; prints
  per-query scores + four averages.

---

## 7. Part 4 — Resilience & governance

```mermaid
flowchart LR
    DR["crew draft"] --> RT["Policy-Compliance Reviewer"]
    CTX["retrieved context"] --> RT
    RT --> FE["Final-Editor\n(output_content_type=ReviewVerdict)"]
    FE --> V["ReviewVerdict\napproved · final_answer · reason"]
```

- **Autogen review** ([review_team.py](practo_domain_support_agent/review/review_team.py)) —
  a 2-agent `RoundRobinGroupChat` (`max_turns=2`) with
  `custom_message_types=[StructuredMessage[ReviewVerdict]]`. The Final-Editor emits a
  structured `ReviewVerdict`. Under MOCK_LLM the decision is made by
  [verdict.py](practo_domain_support_agent/review/verdict.py) `compute_verdict`: a draft
  sentence is unsupported when its content-word overlap with the retrieved context
  falls below `REVIEW_MIN_SUPPORT` (0.34); such sentences are dropped (revise), else the
  draft is approved unchanged. The
  [mock_model_client.py](practo_domain_support_agent/review/mock_model_client.py) is a
  deterministic `ChatCompletionClient` — the Part 4 analogue of the Part 2 MockLLM.
- **Governance** ([governance.py](practo_domain_support_agent/governance.py)) —
  *Application layer:* `check_least_autonomy()` confirms only the Lookup Agent holds the
  appointment tool; `risk_classification()` returns **High** (medical data) with
  justification. *Runtime layer:* `enforce_budget()` estimates tokens as `len//4` and
  **rejects** requests over `MAX_REQUEST_TOKENS` (500).
- **Caching** ([cache.py](practo_domain_support_agent/cache.py)) — in-memory cache keyed
  by normalized query text, wrapping the grounded-generation step, with
  `underlying_calls`/`hits`/`misses` counters for before/after evidence.

---

## 8. Cross-cutting concerns

- **MOCK_LLM strategy.** Two independent mock "brains": `MockLLM` (CrewAI ReAct text)
  and `MockChatCompletionClient` (Autogen structured output). Both are deterministic
  and offline; the underlying decision logic is plain Python.
- **Configuration & reproducibility.** All randomness flows from `config.SEED` (42);
  weights, ranges, thresholds, and paths are centralized. Local model preference plus
  Hub fallback keeps it offline on locked-down networks yet auto-downloading for a
  grader.
- **Data model (Pydantic).** `Appointment` (dataset) · `Document` / `Chunk` /
  `Retrieved` / `Answer` (RAG) · `CrewResponse` (crew) · `AskRequest` / `AskResponse` /
  `AddDocument*` (API) · `EvalCase` (eval) · `ReviewVerdict` (review).
- **Generated artifacts.** `venv/`, `.chroma/`, `logs/`, `models/`, `__pycache__/` are
  gitignored and regenerable; only code + KB text is committed.

---

## 9. Key design decisions & trade-offs

| Decision | Rationale | Trade-off |
|---|---|---|
| Extend `BaseLLM` / `ChatCompletionClient` for MOCK_LLM | Frameworks drive the whole agent loop through these; the documented extension point | Version-sensitive glue that needs validation on the run target |
| Capture tool outputs in `run_context` | This CrewAI version doesn't thread `Observation:` back predictably | Slight coupling between tools and the Composer's compose step |
| `/ask` re-derives grounded/sources via `generation.generate` | Reliable structured metadata without parsing crew text | RAG runs twice per `/ask` (the Part 4 cache absorbs the repeat) |
| Escalation weights `0.6 / 0.4` (follow-up dominant) | Follow-up is the stronger clinical reason to escalate; recency ranks urgency | With these weights recency rarely flips the yes/no decision by itself |
| Sentence chunking recommended | Higher precision (0.806 vs 0.500) at equal recall | Slightly more chunks than fixed-size windows |
| Deterministic mock judge (Part 3) & reviewer (Part 4) | Required under MOCK_LLM; fully reproducible | Heuristic, not a real LLM's nuanced judgment |
```
