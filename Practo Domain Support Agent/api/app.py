"""Task 11 - FastAPI deployment: 2 HTTP endpoints + 1 WebSocket.

- POST /ask          : run the Part 2 crew behind guardrails + structured output.
- POST /add-document : add a policy doc to the live kb_sentence collection.
- WS   /ws/chat      : real-time multi-turn chat using session memory; a client
                       disconnecting mid-conversation is handled gracefully and
                       never takes the server down for other clients.

Every request is logged as one JSON-Lines entry with a trace id, timing, and
PII-masked input (Task 12). Heavy deps (CrewAI, LangChain) are imported lazily
inside handlers so this module imports even where they are unavailable.

Run: uvicorn api.app:app --reload   (from the practo_domain_support_agent dir)
"""
import uuid

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

import config
from api.logging_setup import Timer, log_request, new_trace_id
from api.models import (
    AddDocumentRequest,
    AddDocumentResponse,
    AskRequest,
    AskResponse,
)
from guardrails import UNGROUNDED_REFUSAL, apply_input_guardrails, passes_groundedness
from rag import generation, vector_store
from schemas import validate_response
from tools.appointment_tool import check_appointment_status

app = FastAPI(title="Practo Domain Support Agent", version="1.0")


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    trace_id = new_trace_id()

    # Input-side guardrails first: block injection, mask PII before anything sees it.
    with Timer() as t:
        guard = apply_input_guardrails(req.query)
    if not guard["safe"]:
        log_request(trace_id, "/ask", req.query, t.ms, "blocked_injection")
        return AskResponse(
            trace_id=trace_id, answer=guard["refusal"], grounded=False, blocked=True
        )

    masked_query = guard["text"]
    with Timer() as t:
        # Run the Part 2 crew (lazy import so the app loads without CrewAI).
        from crew.crew import run_crew

        crew_result = run_crew(masked_query, record_id=req.record_id)
        crew_answer = str(getattr(crew_result, "raw", crew_result))

        # Metadata for the structured response + output-side groundedness check.
        rag = generation.generate(masked_query, collection_name=config.CREW_RAG_COLLECTION)
        appt = check_appointment_status(req.record_id) if req.record_id else None
        has_appt = bool(appt and appt.get("found"))

        # Groundedness gate: refuse only when RAG is ungrounded AND there is no
        # appointment record to report (a successful lookup is grounded data itself).
        if not has_appt and not passes_groundedness(rag.grounded, rag.top_similarity):
            answer, grounded, outcome = UNGROUNDED_REFUSAL, False, "refused_ungrounded"
        else:
            answer, grounded, outcome = crew_answer, (rag.grounded or has_appt), "ok"

        sources = list(dict.fromkeys(rag.sources))  # dedup, preserve order

        # Task 9: validate the composed response against the crew schema.
        validate_response({
            "answer": answer,
            "grounded": grounded,
            "sources": sources,
            "record_id": req.record_id,
            "escalation_score": appt["escalation_score"] if has_appt else None,
            "escalate": bool(appt["escalate"]) if has_appt else False,
        })

        resp = AskResponse(
            trace_id=trace_id,
            answer=answer,
            grounded=grounded,
            sources=sources,
            record_id=req.record_id,
            escalation_score=appt["escalation_score"] if has_appt else None,
            escalate=bool(appt["escalate"]) if has_appt else False,
        )
    log_request(trace_id, "/ask", req.query, t.ms, outcome,
                extra={"grounded": grounded, "pii_masked": guard["pii_masked"]})
    return resp


@app.post("/add-document", response_model=AddDocumentResponse)
def add_document(req: AddDocumentRequest) -> AddDocumentResponse:
    trace_id = new_trace_id()
    with Timer() as t:
        n = vector_store.add_document(req.doc_id, req.text)
    log_request(trace_id, "/add-document", req.text, t.ms, "ok",
                extra={"doc_id": req.doc_id, "chunks_added": n})
    return AddDocumentResponse(
        trace_id=trace_id, doc_id=req.doc_id, chunks_added=n, status="indexed"
    )


@app.websocket("/ws/chat")
async def chat(ws: WebSocket) -> None:
    """Real-time multi-turn chat. Each connection is its own memory session."""
    await ws.accept()
    session_id = f"ws-{uuid.uuid4().hex[:8]}"
    from memory.session_memory import ask as memory_ask  # lazy: needs LangChain

    try:
        while True:
            text = await ws.receive_text()
            trace_id = new_trace_id()
            with Timer() as t:
                guard = apply_input_guardrails(text)
                if not guard["safe"]:
                    reply, outcome = guard["refusal"], "blocked_injection"
                else:
                    reply, outcome = memory_ask(session_id, guard["text"]), "ok"
            log_request(trace_id, "/ws/chat", text, t.ms, outcome,
                        extra={"session_id": session_id})
            await ws.send_text(reply)
    except WebSocketDisconnect:
        # Client left mid-conversation: clean up quietly, keep serving others.
        log_request(new_trace_id(), "/ws/chat", "", 0.0, "client_disconnected",
                    extra={"session_id": session_id})
