"""Task 7 - Assemble and run the CrewAI crew via .kickoff().

Builds a sequential crew: Retrieval -> (optional) Lookup -> Composer. The
Composer task receives the earlier tasks' outputs as context so it can merge
them. Telemetry is disabled in config (imported here) before any kickoff.
"""
import config  # noqa: F401  (import sets CREWAI_DISABLE_TELEMETRY before kickoff)
from crewai import Crew, Process, Task

from crew.agents import build_agents


def build_crew(query: str, record_id: str | None = None):
    """Return a (crew, tasks) pair for one patient request."""
    agents = build_agents()

    # Task 1: retrieve a grounded policy answer for the question.
    retrieval_task = Task(
        description=(
            f"Answer this clinic-policy question using your rag_lookup tool: {query}"
        ),
        expected_output="A grounded policy answer with its sources.",
        agent=agents["retrieval"],
    )
    tasks = [retrieval_task]

    # Task 2 (optional): only when a specific appointment was referenced.
    if record_id:
        lookup_task = Task(
            description=(
                f"Look up appointment {record_id} using check_appointment_status "
                "and report its status, fee, and escalation recommendation."
            ),
            expected_output="The appointment's status, fee, and escalation score.",
            agent=agents["lookup"],
        )
        tasks.append(lookup_task)

    # Final task: compose one answer from the previous task outputs (context).
    compose_task = Task(
        description=(
            "Combine the retrieval result"
            + (" and the appointment lookup result" if record_id else "")
            + " into one clear, patient-facing answer."
        ),
        expected_output="One combined final answer for the patient.",
        agent=agents["composer"],
        context=list(tasks),  # pass prior task outputs as context
    )
    tasks.append(compose_task)

    crew = Crew(
        agents=[agents["retrieval"], agents["lookup"], agents["composer"]],
        tasks=tasks,
        process=Process.sequential,
        verbose=False,
    )
    return crew, tasks


def run_crew(query: str, record_id: str | None = None):
    """Build and run the crew, returning CrewAI's kickoff result."""
    from crew.run_context import reset_outputs

    reset_outputs()  # start each run with a clean tool-output buffer
    crew, _ = build_crew(query, record_id)
    return crew.kickoff()
