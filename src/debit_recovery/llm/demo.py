"""``DemoChatModel``: a deterministic, offline stand-in for a real LLM.

Why not LangChain's fake models? ``FakeListChatModel`` / ``GenericFakeChatModel``
replay a fixed list of answers in order; they cannot decide which tool to call or
fill a Pydantic schema based on the question. The graph needs both, so this model
plugs simple keyword rules (``demo_rules``) into the standard ``BaseChatModel``
interface. The graph code cannot tell it apart from Gemini or OpenAI.

It is NOT an AI: it exists so anyone can clone the repo and watch the whole graph
run (routing, tool calls, approvals) without an API key, and so tests are
deterministic and free. See docs/adr/0003-demo-mode-with-deterministic-models.md.
"""

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

from debit_recovery.llm import demo_rules


class DemoChatModel(BaseChatModel):
    """Rule-based chat model that supports ``bind_tools`` and ``with_structured_output``."""

    bound_tool_names: tuple[str, ...] = ()

    @property
    def _llm_type(self) -> str:
        return "demo"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._respond(messages))])

    def _respond(self, messages: list[BaseMessage]) -> AIMessage:
        if not self.bound_tool_names:
            return AIMessage(content=demo_rules.free_text_answer(messages))

        # Second step of the tool loop: tool results came back, write the answer.
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content=demo_rules.summarize_tool_results(messages))

        # First step: decide which tool to call (or ask for missing information).
        plan = demo_rules.plan_tool_call(messages, self.bound_tool_names)
        if isinstance(plan, str):
            return AIMessage(content=plan)
        name, args = plan
        call_id = f"demo-call-{len(messages)}"  # deterministic, unique within a thread
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        names = tuple(convert_to_openai_tool(t)["function"]["name"] for t in tools)
        return self.model_copy(update={"bound_tool_names": names})

    def with_structured_output(  # type: ignore[override]
        self,
        schema: type[BaseModel],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, BaseModel]:
        if include_raw:
            raise NotImplementedError("DemoChatModel does not support include_raw=True")

        def _run(value: LanguageModelInput) -> BaseModel:
            messages = self._convert_input(value).to_messages()
            return schema.model_validate(demo_rules.structured_output(schema.__name__, messages))

        return RunnableLambda(_run, name=f"DemoStructuredOutput[{schema.__name__}]")
