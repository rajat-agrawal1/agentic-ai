"""Task 8 - Session-based conversation memory with LangChain.

Uses InMemoryChatMessageHistory + RunnableWithMessageHistory to keep per-session
history within one process run. State is carried across turns of the SAME
session_id and is absent for a fresh session_id.

Note: RunnableWithMessageHistory raises a LangChainDeprecationWarning pointing to
LangGraph's persistence layer; that is expected and the class still works here.
In-process memory (does not survive a restart) is sufficient for this task.

The responder is deterministic (MOCK_LLM): it answers policy questions via the
RAG tool and appointment questions via the lookup tool, and it uses the stored
history to resolve follow-up references (e.g. remembering the last record_id).
"""
import re

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory

from tools.appointment_tool import check_appointment_status
from tools.rag_tool import rag_answer

# One history object per session_id, kept in-process only.
_STORE: dict[str, InMemoryChatMessageHistory] = {}

# Words that indicate the user is asking about a specific appointment.
_APPOINTMENT_HINT = re.compile(
    r"appointment|status|fee|follow[- ]?up|escalat|record", re.IGNORECASE
)


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """Return (creating if needed) the history for a session id."""
    if session_id not in _STORE:
        _STORE[session_id] = InMemoryChatMessageHistory()
    return _STORE[session_id]


def _last_record_id(history_messages) -> str | None:
    """Find the most recent PRACTO-#### id mentioned earlier in this session."""
    for msg in reversed(history_messages):
        found = re.search(r"PRACTO-\d+", getattr(msg, "content", ""))
        if found:
            return found.group(0)
    return None


def _respond(payload: dict) -> AIMessage:
    """Deterministic responder that uses prior history to resolve references."""
    user_text = payload["input"]
    history_messages = payload.get("history", [])

    # A record id in THIS turn, else the one remembered from earlier turns.
    here = re.search(r"PRACTO-\d+", user_text)
    record_id = here.group(0) if here else _last_record_id(history_messages)

    if record_id and _APPOINTMENT_HINT.search(user_text):
        info = check_appointment_status(record_id)
        if info.get("found"):
            answer = (
                f"Appointment {record_id}: status={info['status']}, "
                f"fee=INR {info['consultation_fee_inr']}, "
                f"follow_up_required={info['follow_up_required']}, "
                f"escalation_score={info['escalation_score']} "
                f"(escalate={info['escalate']})."
            )
        else:
            answer = f"No appointment found for {record_id}."
    else:
        answer = rag_answer(user_text)["answer"]

    return AIMessage(content=answer)


# The runnable wrapped with per-session history.
chat_with_memory = RunnableWithMessageHistory(
    RunnableLambda(_respond),
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)


def ask(session_id: str, text: str) -> str:
    """Send one turn to a session and return the answer text."""
    result = chat_with_memory.invoke(
        {"input": text},
        config={"configurable": {"session_id": session_id}},
    )
    return result.content