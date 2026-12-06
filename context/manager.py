from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any
from client.response import TokenUsage
from config.config import Config
from prompts.system import get_system_prompt
from dataclasses import dataclass, field

from tools.base import Tool
from utils.text import count_tokens


@dataclass
class MessageItem:
    role: str
    content: str
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    token_count: int | None = None
    pruned_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"role": self.role}

        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id

        if self.tool_calls:
            result["tool_calls"] = self.tool_calls

        if self.content:
            result["content"] = self.content

        return result


class ContextManager:
    PRUNE_PROTECT_TOKENS = 40_000
    PRUNE_MINIMUM_TOKENS = 20_000

    # Heading used when active skill instructions are injected into the system
    # message. Matches the "# Section" style used by prompts.system.
    SKILL_SECTION_HEADER = "# Active Skill"

    # Heading for recalled procedures. Injected the same way as a skill — into
    # the system message — so memory never adds a conversation turn and never
    # duplicates history.
    MEMORY_SECTION_HEADER = "## Known procedures"

    def __init__(
        self,
        config: Config,
        user_memory: str | None,
        tools: list[Tool] | None,
    ) -> None: 
    
        self._default_system_prompt = get_system_prompt(config, "", user_memory, tools)
        self._system_prompt = None
        self._skill_instructions: str | None = None
        # Recalled procedures for the current request only. Cleared by the agent
        # when the turn ends, so nothing leaks into a later turn.
        self._memory_instructions: str | None = None
        self.config = config
        self._model_name = self.config.model_name
        self._messages: list[MessageItem] = []
        self._latest_usage = TokenUsage()
        self.total_usage = TokenUsage()

    @property
    def message_count(self) -> int:
        return len(self._messages)

    def add_user_message(self, content: str) -> None:
        item = MessageItem(
            role="user",
            content=content,
            token_count=count_tokens(
                content,
                self._model_name,
            ),
        )

        self._messages.append(item)

    def add_assistant_message(
        self,
        content: str,
        tool_calls: list[dict[str, any]] | None = None,
    ) -> None:
        item = MessageItem(
            role="assistant",
            content=content or "",
            token_count=count_tokens(
                content or "",
                self._model_name,
            ),
            tool_calls=tool_calls or [],
        )

        self._messages.append(item)

    def add_tool_result(self, tool_call_id: str, content: str) -> None:
        item = MessageItem(
            role="tool",
            content=content,
            tool_call_id=tool_call_id,
            token_count=count_tokens(content, self._model_name),
        )

        self._messages.append(item)
   
    # retrieval: role, or knowledgebase
    
    def get_messages(self) -> list[dict[str, Any]]:
        messages = []

        system_prompt = self.build_system_prompt()
        if system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": system_prompt,
                }
            )

        for item in self._messages:
            messages.append(item.to_dict())

        return messages

    def build_system_prompt(self) -> str | None:
        """Return the system message content for the next LLM call.

        Active skill instructions are appended to the configured system
        prompt, so they are delivered as part of the existing system message
        rather than as a separate one — this keeps a single system turn at the
        head of the conversation and leaves history ordering untouched.

        Returns:
            The combined system prompt, or None when neither a system prompt
            nor skill instructions are set.
        """
        parts = [self._system_prompt]

        if self._skill_instructions and self._skill_instructions.strip():
            parts.append(
                f"{self.SKILL_SECTION_HEADER}\n\n{self._skill_instructions.strip()}"
            )

        # Recalled procedures, already rendered by memory.injector. Appended after
        # the skill so a procedural workflow is read as operational guidance for
        # the activated skill rather than replacing it.
        if self._memory_instructions and self._memory_instructions.strip():
            parts.append(self._memory_instructions.strip())

        combined = "\n\n".join(part for part in parts if part and part.strip())
        return combined or None

    def needs_compression(self) -> bool:
        context_limit = self.config.model.context_window
        current_tokens = self._latest_usage.total_tokens

        return current_tokens > (context_limit * 0.8)

    def set_latest_usage(self, usage: TokenUsage):
        self._latest_usage = usage

    def add_usage(self, usage: TokenUsage):
        self.total_usage += usage

    def replace_with_summary(self, summary: str) -> None:
        self._messages = []

        continuation_content = f"""# Context Restoration (Previous Session Compacted)

        The previous conversation was compacted due to context length limits. Below is a detailed summary of the work done so far. 

        **CRITICAL: Actions listed under "COMPLETED ACTIONS" are already done. DO NOT repeat them.**

        ---

        {summary}

        ---

        Resume work from where we left off. Focus ONLY on the remaining tasks."""

        summary_item = MessageItem(
            role="user",
            content=continuation_content,
            token_count=count_tokens(continuation_content, self._model_name),
        )
        self._messages.append(summary_item)

        ack_content = """I've reviewed the context from the previous session. I understand:
- The original goal and what was requested
- Which actions are ALREADY COMPLETED (I will NOT repeat these)
- The current state of the project
- What still needs to be done

I'll continue with the REMAINING tasks only, starting from where we left off."""
        ack_item = MessageItem(
            role="assistant",
            content=ack_content,
            token_count=count_tokens(ack_content, self._model_name),
        )
        self._messages.append(ack_item)

        continue_content = (
            "Continue with the REMAINING work only. Do NOT repeat any completed actions. "
            "Proceed with the next step as described in the context above."
        )

        continue_item = MessageItem(
            role="user",
            content=continue_content,
            token_count=count_tokens(continue_content, self._model_name),
        )
        self._messages.append(continue_item)

    def prune_tool_outputs(self) -> int:
        user_message_count = sum(1 for msg in self._messages if msg.role == "user")

        if user_message_count < 2:
            return 0

        total_tokens = 0
        pruned_tokens = 0
        to_prune: list[MessageItem] = []

        for msg in reversed(self._messages):
            if msg.role == "tool" and msg.tool_call_id:
                if msg.pruned_at:
                    break

                tokens = msg.token_count or count_tokens(msg.content, self._model_name)
                total_tokens += tokens

                if total_tokens > self.PRUNE_PROTECT_TOKENS:
                    pruned_tokens += tokens
                    to_prune.append(msg)

        if pruned_tokens < self.PRUNE_MINIMUM_TOKENS:
            return 0

        pruned_count = 0

        for msg in to_prune:
            msg.content = "[Old tool result content cleared]"
            msg.token_count = count_tokens(msg.content, self._model_name)
            msg.pruned_at = datetime.now()
            pruned_count += 1

        return pruned_count

    def set_system_prompt(self, prompt: str) -> None:
        self._system_prompt = prompt

    @property
    def skill_instructions(self) -> str | None:
        """Return the skill instructions currently active, if any."""
        return self._skill_instructions

    def set_skill_instructions(self, instructions: str | None) -> None:
        """Activate, replace, or clear the active skill instructions.

        Args:
            instructions: Instruction text to activate, or None (or blank) to
                clear. Passing new text replaces whatever was active.
        """
        if instructions is not None and not instructions.strip():
            instructions = None

        self._skill_instructions = instructions

    def clear_skill_instructions(self) -> None:
        """Remove the active skill instructions.

        The system prompt, conversation history, and token usage are left
        untouched, so the next LLM call looks exactly as it did before any
        skill was activated.
        """
        self._skill_instructions = None

    # ------------------------------------------------------------------
    # Recalled procedures
    # ------------------------------------------------------------------

    @property
    def memory_instructions(self) -> str | None:
        """The procedures currently injected, if any."""
        return self._memory_instructions

    def set_memory_instructions(self, text: str | None) -> None:
        """Set the recalled procedures for this request.

        Args:
            text: A rendered section (see ``memory.injector``), or None to clear.
        """
        if text is not None and not text.strip():
            text = None
        self._memory_instructions = text

    def clear_memory_instructions(self) -> None:
        """Remove recalled procedures, leaving everything else untouched."""
        self._memory_instructions = None

    @contextmanager
    def use_skill(self, instructions: str) -> Iterator[None]:
        """Activate skill instructions for the duration of a block.

        This is the supported way to scope a skill to a single request or
        execution: the previously active instructions are restored on exit,
        including when the block raises, so instructions cannot leak into a
        later, unrelated request.

        Args:
            instructions: Instruction text to activate.

        Yields:
            None. The skill is active inside the block.
        """
        previous = self._skill_instructions
        self._skill_instructions = instructions
        try:
            yield
        finally:
            self._skill_instructions = previous

    def clear(self) -> None:
        self._messages = []
        self._latest_usage = TokenUsage()
