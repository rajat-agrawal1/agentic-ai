"""Deterministic MOCK_LLM: a custom crewai.BaseLLM subclass.

Under MOCK_LLM there is no real model. This class plays the "brain" of a CrewAI
agent by emitting the ReAct text CrewAI expects (Thought / Action / Action Input,
then Final Answer), driven by deterministic rules instead of a neural network.

Each agent gets its OWN MockLLM parameterized with the tool name(s) it owns, so
tool selection never depends on CrewAI's internal `tools` payload shape.

Two documented traps are handled (see NOTES.md Part 2):
  Trap 1: to decide "has a tool already run?", we scan only OUR OWN assistant
          turns for an emitted "Action:" - never the whole conversation, whose
          system prompt contains the literal template line "Observation: ...".
  Trap 2: the Action Input we emit is keyed by the tool's declared argument
          (query vs record_id), never chosen by matching substrings of the name.
"""
import json
import re

from crewai import BaseLLM

# Which argument name each tool declares -> lets us emit a correct Action Input.
_TOOL_ARG = {
    "rag_lookup": "query",
    "check_appointment_status": "record_id",
}


class MockLLM(BaseLLM):
    def __init__(self, allowed_tools=None, model="mock", temperature=None):
        # REQUIRED by CrewAI: initialize the base with model + temperature.
        super().__init__(model=model, temperature=temperature)
        # Tool name(s) this agent may call; empty means "compose only" (Composer).
        self.allowed_tools = list(allowed_tools or [])

    # We emit ReAct text ourselves rather than native tool_calls.
    def supports_function_calling(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192

    # **kwargs absorbs extra keyword args CrewAI passes (from_task, from_agent,
    # response_model, ...) that this deterministic mock does not need.
    def call(self, messages, tools=None, callbacks=None, available_functions=None, **kwargs) -> str:
        messages = self._as_message_list(messages)

        # Agents with no tools (Composer) answer straight from their context.
        if not self.allowed_tools:
            return self._final_answer(messages)

        # Otherwise: first turn emits an Action; once WE have acted, we conclude.
        if self._already_acted(messages):
            return self._final_answer(messages)
        return self._emit_action(messages)

    # --- turn 1: choose a tool by argument schema and emit ReAct text --------
    def _emit_action(self, messages) -> str:
        user_text = self._latest_user_text(messages)
        record = re.search(r"PRACTO-\d+", user_text)

        # Prefer the appointment tool only when a record id is present AND owned.
        if record and "check_appointment_status" in self.allowed_tools:
            tool_name = "check_appointment_status"
            value = record.group(0)
        else:
            tool_name = self.allowed_tools[0]
            value = user_text

        arg = _TOOL_ARG.get(tool_name, "query")   # key by the tool's declared arg
        action_input = json.dumps({arg: value})
        # No "Observation:" line here - CrewAI appends the real one after running.
        return (
            f"Thought: I should use {tool_name} to answer this.\n"
            f"Action: {tool_name}\n"
            f"Action Input: {action_input}"
        )

    # --- turn 2 (or Composer): compose the final answer ----------------------
    def _final_answer(self, messages) -> str:
        # Build the answer from the tools' captured outputs (reliable across
        # CrewAI versions); fall back to the latest message if none were run.
        from crew.run_context import all_outputs, last_output

        if not self.allowed_tools:  # Composer: merge every tool output this run
            outputs = all_outputs()
            body = "\n\n".join(outputs) if outputs else self._latest_content(messages)
        else:  # single-tool agent: report the tool result it just produced
            body = last_output() or self._latest_content(messages)
        return f"Thought: I now have what I need.\nFinal Answer: {body}"

    @staticmethod
    def _latest_content(messages) -> str:
        return messages[-1].get("content", "").strip() if messages else ""

    # --- Trap 1 dodge: only inspect our own assistant turns ------------------
    @staticmethod
    def _already_acted(messages) -> bool:
        assistant_turns = [m for m in messages if m.get("role") == "assistant"]
        return any("Action:" in m.get("content", "") for m in assistant_turns)

    @staticmethod
    def _latest_user_text(messages) -> str:
        for m in reversed(messages):
            if m.get("role") == "user":
                return m.get("content", "")
        return messages[-1].get("content", "") if messages else ""

    @staticmethod
    def _as_message_list(messages):
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]
        return messages
