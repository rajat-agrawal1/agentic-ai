"""Task 14 - Deterministic MOCK model client for Autogen (no real LLM).

Autogen's AssistantAgent needs a ChatCompletionClient. Under MOCK_LLM there is
no model, so this implements the client interface deterministically:

- Reviewer turn (json_output is None): returns a short plain-text review.
- Final-Editor turn (json_output set, i.e. output_content_type=ReviewVerdict):
  returns JSON matching ReviewVerdict, computed by review.verdict.compute_verdict
  from the DRAFT and RETRIEVED CONTEXT carried in the task text.

This is the Part 4 analogue of the Part 2 CrewAI MockLLM. Validated on the
Python 3.13 target; guarded in the demo where Autogen is unavailable.
"""
from autogen_core import CancellationToken
from autogen_core.models import (
    ChatCompletionClient,
    CreateResult,
    ModelFamily,
    ModelInfo,
    RequestUsage,
)

from review.verdict import compute_verdict

# Markers the review task uses to carry the draft and its grounding context.
DRAFT_MARKER = "DRAFT:"
CONTEXT_MARKER = "RETRIEVED CONTEXT:"


def _extract_draft_and_context(messages) -> tuple[str, str]:
    """Pull the DRAFT and RETRIEVED CONTEXT sections out of the conversation."""
    blob = "\n".join(str(getattr(m, "content", m)) for m in messages)
    draft, context = "", ""
    if DRAFT_MARKER in blob and CONTEXT_MARKER in blob:
        after = blob.split(DRAFT_MARKER, 1)[1]
        draft, _, context = after.partition(CONTEXT_MARKER)
    return draft.strip(), context.strip()


class MockChatCompletionClient(ChatCompletionClient):
    def __init__(self, model: str = "mock-review") -> None:
        self._model = model
        self._usage = RequestUsage(prompt_tokens=0, completion_tokens=0)

    async def create(self, messages, *, tools=None, json_output=None,
                     extra_create_args=None, cancellation_token: CancellationToken | None = None,
                     **kwargs) -> CreateResult:
        draft, context = _extract_draft_and_context(messages)
        verdict = compute_verdict(draft, context)

        if json_output:  # Final-Editor turn -> return the structured verdict as JSON
            content = verdict.model_dump_json()
        else:            # Reviewer turn -> plain-text compliance note
            issue = "grounded" if verdict.approved else "an unsupported claim"
            content = f"Policy-compliance review: the draft appears to contain {issue}."

        return CreateResult(
            finish_reason="stop", content=content, usage=self._usage, cached=False
        )

    async def create_stream(self, messages, *, tools=None, json_output=None,
                            extra_create_args=None, cancellation_token=None, **kwargs):
        # Single-shot mock: yield the full result once.
        yield await self.create(
            messages, tools=tools, json_output=json_output,
            extra_create_args=extra_create_args, cancellation_token=cancellation_token,
        )

    async def close(self) -> None:
        return None

    def actual_usage(self) -> RequestUsage:
        return self._usage

    def total_usage(self) -> RequestUsage:
        return self._usage

    def count_tokens(self, messages, *, tools=None) -> int:
        return sum(len(str(getattr(m, "content", m))) for m in messages) // 4

    def remaining_tokens(self, messages, *, tools=None) -> int:
        return 8192 - self.count_tokens(messages)

    @property
    def model_info(self) -> ModelInfo:
        return ModelInfo(
            vision=False,
            function_calling=False,
            json_output=True,
            family=ModelFamily.UNKNOWN,
            structured_output=True,
        )

    @property
    def capabilities(self) -> ModelInfo:  # deprecated alias some versions still read
        return self.model_info
