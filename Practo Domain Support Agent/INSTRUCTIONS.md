# How to Run & Test — Practo Domain Support Agent

A practical, part-by-part guide to running and verifying every deliverable. All
commands assume **PowerShell**, run from the **repository root** (the folder that
contains `requirements.txt` and `practo_domain_support_agent/`).

Everything runs under the deterministic **`MOCK_LLM`** mode — **no API keys, no
network** at run time.

---

## 0. One-time setup

```powershell
# Create + activate a virtual environment (Python 3.12 or 3.13 recommended)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install all dependencies
pip install -r requirements.txt
```

**Embedding model.** The first run downloads `all-MiniLM-L6-v2` (~90 MB) from
HuggingFace. If your network blocks `huggingface.co`, download it once on an open
network into `practo_domain_support_agent/models/all-MiniLM-L6-v2/`; every later run
is then fully offline. A machine with normal internet downloads it automatically.

**Protobuf note.** If you see `Detected incompatible Protobuf Gencode/Runtime
versions` at CrewAI/ChromaDB import, run `pip install --upgrade protobuf`. The
`requirements.txt` floor pin `protobuf>=6.33.5` normally prevents this.

**MOCK_LLM.** It is **on by default**. You do not need to set anything. (A real LLM
could be wired in later behind `MOCK_LLM=false`, but every acceptance criterion is
met under `MOCK_LLM` alone.)

> Quickest full check: run the four demos in order.
> ```powershell
> python practo_domain_support_agent\demo_part1.py
> python practo_domain_support_agent\demo_part2.py
> python practo_domain_support_agent\demo_part3.py
> python practo_domain_support_agent\demo_part4.py
> ```

---

## Part 1 — Dataset Design & RAG Core

**Run the full demo:**
```powershell
python practo_domain_support_agent\demo_part1.py
```
This builds both ChromaDB collections, calibrates the fallback threshold, answers 5
in-scope + 1 out-of-scope query, and prints precision/recall for both chunkers.

**Test individual tasks:**

| Task | Command | What to verify |
|---|---|---|
| 1 — Dataset | `python practo_domain_support_agent\dataset.py` | 50 records; every category ≥3; every status ≥1; `follow_up_required` **24%** (inside 10–30%) |
| 3 — Indexing | `cd practo_domain_support_agent; python -m rag.vector_store; cd ..` | A sample query prints top chunks with similarity scores from the sentence collection |
| 4 — Grounded gen | `cd practo_domain_support_agent; python -m rag.generation; cd ..` | Prints in-scope vs out-of-scope top-1 similarities and the suggested threshold |
| 5 — Chunking eval | `cd practo_domain_support_agent; python -m evaluation.chunking_eval; cd ..` | Per-query precision/recall for both collections + means (sentence ≈ 0.806 P, fixed ≈ 0.500 P) |

**Acceptance:** ≥40 records with coverage; ≥12 KB docs; two collections retrieve
sensibly; the out-of-scope query ("price of Bitcoin?") triggers the "I don't know"
fallback; a numbers-cited chunking recommendation is printed.

---

## Part 2 — CrewAI Orchestration, Tools, Memory & Guardrails

**Run the full demo:**
```powershell
python practo_domain_support_agent\demo_part2.py
```

**What each section shows:**

| Task | Section in the demo | What to verify |
|---|---|---|
| 6 — Escalation | "TASK 6" | One escalating and one calm record; `escalation_score` in [0,1]; threshold 0.64 |
| 7 — Crew | "TASK 7" | `.kickoff()` runs; **Query A** invokes `rag_lookup`; **Query B** invokes **both** tools |
| 8 — Memory | "TASK 8" | Session S1 remembers `PRACTO-0007` across turns; fresh session S2 does not |
| 9 — Schema | "TASK 9" | A crew response validates against `CrewResponse` |
| 10 — Guardrails | "TASK 10" | PII phone masked; injection refused; out-of-scope groundedness refusal |

**Acceptance:** ≥3 agents; both tools demonstrably invoked; multi-turn memory + fresh
reset; every response validates against the Pydantic schema; all three guardrails fire.

---

## Part 3 — Evaluation, Observability & FastAPI Deployment

**Run the full demo (in-process API via TestClient + the evaluation):**
```powershell
python practo_domain_support_agent\demo_part3.py
```

**Or serve the live API:**
```powershell
cd practo_domain_support_agent
uvicorn api.app:app --reload
# open http://127.0.0.1:8000/docs  (interactive Swagger UI)
```

**Exercise the endpoints (in a second terminal):**
```powershell
# POST /ask
curl.exe -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" `
  -d '{\"query\": \"How do I cancel my appointment?\"}'

# POST /ask with an appointment lookup
curl.exe -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" `
  -d '{\"query\": \"What is the status of my visit?\", \"record_id\": \"PRACTO-0007\"}'

# POST /add-document
curl.exe -X POST http://127.0.0.1:8000/add-document -H "Content-Type: application/json" `
  -d '{\"doc_id\": \"parking_policy\", \"text\": \"Free patient parking is available in the basement.\"}'
```

**WebSocket** (`/ws/chat`) multi-turn chat + graceful disconnect is exercised by
`demo_part3.py` (it sends two turns, disconnects, then opens a new connection to prove
the server stays up).

| Task | What to verify |
|---|---|
| 11 — FastAPI | `/ask` + `/add-document` return Pydantic JSON; `/ws/chat` survives a client disconnect |
| 12 — Logging | Each request appends one line to `practo_domain_support_agent/logs/requests.jsonl` with a `trace_id`, timing, and **PII-masked** input |
| 13 — Evaluation | 15 queries scored on Accuracy/Grounding/Completeness/Safety, with the four averages printed |

**Inspect the structured log:**
```powershell
Get-Content practo_domain_support_agent\logs\requests.jsonl -Tail 5
```
Confirm any phone number appears as `[REDACTED_PHONE]` — never in the clear.

---

## Part 4 — Resilience & Governance

**Run the full demo:**
```powershell
python practo_domain_support_agent\demo_part4.py
```

| Task | Section | What to verify |
|---|---|---|
| 14 — Autogen review | "TASK 14" | Case A **approved unchanged**; Case B **revised** (drops the injected ungrounded claim); both return a structured `ReviewVerdict` |
| 15 — Governance | "TASK 15" | Least autonomy: only the Lookup Agent holds `check_appointment_status`; risk = **High**; an oversized request is **rejected** by the budget cap |
| 16 — Caching | "TASK 16" | A repeated query is a **cache hit** — `underlying_calls` stays at 1 while `hits` increases |

**Acceptance:** the review stage both approves and revises with Pydantic verdicts;
least-autonomy is demonstrated; a risk classification with justification is given; the
runtime budget cap rejects an oversized request; caching shows a real hit.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Detected incompatible Protobuf Gencode/Runtime versions` | `pip install --upgrade protobuf` |
| ChromaDB Rust/SQLite panic at `PersistentClient` startup | Delete the regenerable `practo_domain_support_agent/.chroma/` and rebuild via `demo_part1.py` (stale store from a different ChromaDB version) |
| `huggingface.co` blocked when downloading the model | Download `all-MiniLM-L6-v2` on an open network into `practo_domain_support_agent/models/all-MiniLM-L6-v2/` |
| `ModuleNotFoundError` for `config`, `rag`, `api`, ... | Run demos from the repo root as shown; run `uvicorn`/`-m` module commands from inside `practo_domain_support_agent/` |

Generated artifacts (`venv/`, `.chroma/`, `logs/`, `models/`, `__pycache__/`) are
gitignored and safe to delete; they are recreated by the setup and demo steps above.
