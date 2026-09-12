"""Task 15 - Four-layer AI governance: Application + Runtime layers.

Application layer:
  - least-autonomy check: only the Lookup Agent may call check_appointment_status.
  - risk classification for this system (Low/Medium/High) with justification.
Runtime layer:
  - a per-request token/cost budget cap that REJECTS an oversized request rather
    than silently exceeding it.
"""
import config


# --- Application layer: least autonomy ---------------------------------------
def check_least_autonomy() -> dict:
    """Verify only the Lookup Agent is wired with the appointment tool.

    Returns each agent's tool names and a boolean that no agent other than the
    Lookup Agent holds `check_appointment_status`.
    """
    from crew.agents import build_agents  # lazy: needs CrewAI

    agents = build_agents()
    ownership = {
        role: [getattr(t, "name", str(t)) for t in agent.tools]
        for role, agent in agents.items()
    }
    others_have_it = any(
        "check_appointment_status" in tools
        for role, tools in ownership.items() if role != "lookup"
    )
    lookup_has_it = "check_appointment_status" in ownership.get("lookup", [])
    return {"ownership": ownership, "least_autonomy_ok": lookup_has_it and not others_have_it}


# --- Application layer: risk classification ----------------------------------
def risk_classification() -> dict:
    """Classify this system's risk level with a one-paragraph justification."""
    return {
        "level": config.RISK_LEVEL,  # "High"
        "justification": (
            "This agent handles patient appointment records and clinic medical "
            "policy, and it drives an escalation decision that can affect a "
            "patient's care pathway. Under the Low/Medium/High scheme (Low: "
            "summarization/transcription; Medium: code generation/support tickets; "
            "High: medical data, hiring, financial data), handling medical/appointment "
            "data places it firmly in the High-risk tier, which is why it is layered "
            "with guardrails, an independent review stage, and least-autonomy limits."
        ),
    }


# --- Runtime layer: token/cost budget cap ------------------------------------
def estimate_tokens(text: str) -> int:
    """Approximate token count as characters / CHARS_PER_TOKEN (MOCK_LLM proxy)."""
    return max(1, len(text) // config.CHARS_PER_TOKEN)


def check_budget(text: str) -> dict:
    """Report the request's estimated tokens against the cap."""
    est = estimate_tokens(text)
    return {"tokens_estimated": est, "cap": config.MAX_REQUEST_TOKENS,
            "within_budget": est <= config.MAX_REQUEST_TOKENS}


def enforce_budget(text: str) -> dict:
    """Reject (raise) an oversized request instead of letting it run."""
    result = check_budget(text)
    if not result["within_budget"]:
        raise ValueError(
            f"Request rejected: estimated {result['tokens_estimated']} tokens "
            f"exceeds the per-request cap of {result['cap']}."
        )
    return result
