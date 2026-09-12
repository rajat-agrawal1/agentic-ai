"""Task 7 - The three crew agents and the CrewAI tool wrappers.

- Retrieval Agent: owns the rag_lookup tool (Part 1 RAG core).
- Lookup Agent: owns the check_appointment_status tool (Task 6). It is the ONLY
  agent given this tool - the least-autonomy guard demonstrated in Part 4.
- Response Composer: owns no tools; merges the other two agents' outputs.

Each agent gets its own MockLLM configured with the tool it may call.
"""
from crewai import Agent
from crewai.tools import tool

from crew.mock_llm import MockLLM
from crew.run_context import record_output
from tools.appointment_tool import check_appointment_status
from tools.rag_tool import rag_answer


# --- CrewAI tool wrappers (name + declared argument drive dispatch) ----------
@tool("rag_lookup")
def rag_lookup(query: str) -> str:
    """Search Practo's clinic-policy knowledge base and return a grounded answer."""
    out = rag_answer(query)["answer"]  # readable prose, not the raw result dict
    record_output(out)  # capture for the Composer
    return out


@tool("check_appointment_status")
def check_appointment_status_tool(record_id: str) -> str:
    """Look up an appointment's status, fee, and escalation score by record_id."""
    info = check_appointment_status(record_id)
    if info.get("found"):
        out = (
            f"Appointment {record_id}: status={info['status']}, "
            f"fee=INR {info['consultation_fee_inr']}, "
            f"follow_up_required={info['follow_up_required']}, "
            f"escalation_score={info['escalation_score']} (escalate={info['escalate']})."
        )
    else:
        out = f"No appointment found for {record_id}."
    record_output(out)  # capture for the Composer
    return out


def build_agents() -> dict:
    """Construct the three agents; return them keyed by role for easy access."""
    retrieval = Agent(
        role="Policy Retrieval Specialist",
        goal="Find the clinic-policy passages that answer the patient's question.",
        backstory="You retrieve and ground answers strictly in Practo policy documents.",
        tools=[rag_lookup],
        llm=MockLLM(allowed_tools=["rag_lookup"]),
        verbose=False,
        allow_delegation=False,
    )
    lookup = Agent(
        role="Appointment Lookup Agent",
        goal="Report an appointment's status, fee, and escalation recommendation.",
        backstory="You are the only agent authorized to read appointment records.",
        tools=[check_appointment_status_tool],
        llm=MockLLM(allowed_tools=["check_appointment_status"]),
        verbose=False,
        allow_delegation=False,
    )
    composer = Agent(
        role="Response Composer",
        goal="Combine the retrieval and lookup results into one clear answer.",
        backstory="You write the final patient-facing reply from the other agents' outputs.",
        tools=[],  # no tools: least autonomy, cannot call the appointment tool
        llm=MockLLM(allowed_tools=[]),
        verbose=False,
        allow_delegation=False,
    )
    return {"retrieval": retrieval, "lookup": lookup, "composer": composer}
