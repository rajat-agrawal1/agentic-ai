"""Deterministic plumbing for the MOCK_LLM crew.

Captures each tool's real return value during one kickoff so the Composer can
build the final answer from actual tool outputs, instead of depending on how a
particular CrewAI version threads the tool "Observation:" back into messages
(which is opaque and version-specific). Tools are still genuinely invoked by the
crew; this only records what they returned.

Single-run scope: reset_outputs() is called at the start of each run_crew().
"""

# Tool outputs collected during the current crew run, in call order.
_OUTPUTS: list[str] = []


def reset_outputs() -> None:
    """Clear captured outputs at the start of a crew run."""
    _OUTPUTS.clear()


def record_output(text: str) -> None:
    """Record one tool's return value."""
    _OUTPUTS.append(text)


def all_outputs() -> list[str]:
    """Every tool output captured so far this run (for the Composer)."""
    return list(_OUTPUTS)


def last_output() -> str:
    """The most recent tool output (for a single-tool agent's final answer)."""
    return _OUTPUTS[-1] if _OUTPUTS else ""
