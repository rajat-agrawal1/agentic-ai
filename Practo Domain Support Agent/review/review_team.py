"""Task 14 - Autogen 2-agent review stage (RoundRobinGroupChat).

A Policy-Compliance-Reviewer and a Final-Editor review the crew's draft answer
against the original retrieved context. The Final-Editor emits a structured
ReviewVerdict (approved / final_answer / reason). The team either approves the
draft unchanged or revises it.

Bounded with max_turns=2 so each agent speaks exactly once (Reviewer then
Editor). The Team is registered with custom_message_types=[StructuredMessage[
ReviewVerdict]] so the structured message type is known (otherwise Autogen
raises "Message type ... is not registered").
"""
import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import StructuredMessage
from autogen_agentchat.teams import RoundRobinGroupChat

from review.mock_model_client import CONTEXT_MARKER, DRAFT_MARKER, MockChatCompletionClient
from review.verdict import ReviewVerdict


def _build_team() -> RoundRobinGroupChat:
    client = MockChatCompletionClient()

    reviewer = AssistantAgent(
        "policy_compliance_reviewer",
        model_client=client,
        system_message=(
            "You are a Policy-Compliance Reviewer. Check whether every claim in the "
            "DRAFT is supported by the RETRIEVED CONTEXT and flag anything unsupported."
        ),
    )
    final_editor = AssistantAgent(
        "final_editor",
        model_client=client,
        system_message=(
            "You are the Final Editor. Approve the draft unchanged if it is fully "
            "grounded, otherwise revise it to remove unsupported claims. Return the "
            "verdict as approved/final_answer/reason."
        ),
        output_content_type=ReviewVerdict,  # emit a structured verdict
    )

    # max_turns=2 -> Reviewer then Final-Editor, one turn each.
    return RoundRobinGroupChat(
        [reviewer, final_editor],
        max_turns=2,
        custom_message_types=[StructuredMessage[ReviewVerdict]],
    )


def _task_text(draft: str, context: str) -> str:
    return f"{DRAFT_MARKER}\n{draft}\n\n{CONTEXT_MARKER}\n{context}"


async def review_async(draft: str, context: str) -> ReviewVerdict:
    """Run the review team once and return the Final-Editor's verdict."""
    team = _build_team()
    result = await team.run(task=_task_text(draft, context))
    # The Final-Editor's message carries a ReviewVerdict as its content.
    for msg in reversed(result.messages):
        content = getattr(msg, "content", None)
        if isinstance(content, ReviewVerdict):
            return content
    raise RuntimeError("Review team did not produce a ReviewVerdict.")


def review(draft: str, context: str) -> ReviewVerdict:
    """Synchronous wrapper around the async review team."""
    return asyncio.run(review_async(draft, context))
