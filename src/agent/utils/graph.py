import json
from collections.abc import Sequence
from time import monotonic
from typing import Any, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

from agent.utils.budgets import Budgets
from agent.utils.context import RunContext
from agent.utils.state import AbstentionReason, AgentState, Answer
from schemas.retrieval import Chunk, Citation


class ToolOutputError(Exception):
    pass


CompiledGraph = CompiledStateGraph[AgentState, RunContext, AgentState, AgentState]


def _elapsed(state: AgentState) -> float:
    started_at = state.get("started_at")
    return 0.0 if started_at is None else monotonic() - started_at


def _tool_call_count(messages: Sequence[BaseMessage]) -> int:
    return sum(isinstance(message, ToolMessage) for message in messages)


def _token_count(message: AIMessage) -> int:
    usage = message.usage_metadata
    return int(usage.get("total_tokens", 0)) if usage is not None else 0


def _text_content(content: str | list[str | dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        part if isinstance(part, str) else str(part.get("text", ""))
        for part in content
        if isinstance(part, str) or part.get("type") == "text"
    )


def _citations(messages: Sequence[BaseMessage]) -> list[Citation]:
    citations: list[Citation] = []
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        if message.status == "error":
            raise ToolOutputError("Tool execution failed")
        try:
            if isinstance(message.content, str):
                raw_chunks = json.loads(message.content)
            elif isinstance(message.content, list):
                raw_chunks = message.content
            else:
                raise ToolOutputError("Tool output must be JSON or a list")
            if not isinstance(raw_chunks, list):
                raise ToolOutputError("Tool output must be a list of chunks")
            for raw_chunk in raw_chunks:
                chunk = Chunk.model_validate(raw_chunk)
                citations.append(
                    Citation(
                        document_id=chunk.document_id,
                        version=chunk.version,
                        chunk_id=chunk.chunk_id,
                        span=chunk.text,
                        page_number=chunk.page_number,
                        section_path=chunk.section_path,
                        source_uri=chunk.source_uri,
                        char_start=None,
                    )
                )
        except (json.JSONDecodeError, ValidationError) as error:
            raise ToolOutputError("Tool returned malformed chunk output") from error
    return citations


def build_graph(model: BaseChatModel, tools: list[BaseTool], budgets: Budgets) -> CompiledGraph:
    tool_node = ToolNode(tools, handle_tool_errors=True)
    bound_model = model.bind_tools(tools)

    def initialize(state: AgentState) -> AgentState:
        messages = state.get("messages", [])
        return cast(
            AgentState,
            {
                "started_at": monotonic(),
                "llm_calls": 0,
                "token_count": 0,
                "_initial_message_count": len(messages),
            },
        )

    def call_model(state: AgentState) -> dict[str, object]:
        messages = state.get("messages", [])
        response = bound_model.invoke(messages)
        if not isinstance(response, AIMessage):
            raise TypeError("Chat model must return an AIMessage")
        return {
            "messages": [response],
            "llm_calls": state.get("llm_calls", 0) + 1,
            "token_count": state.get("token_count", 0) + _token_count(response),
        }

    def route_after_model(state: AgentState) -> str:
        messages = state.get("messages", [])
        initial_message_count = state.get("_initial_message_count", 0)
        run_messages = messages[initial_message_count:]
        last = messages[-1]
        if not isinstance(last, AIMessage):
            raise TypeError("Expected an AIMessage from the agent node")
        if _elapsed(state) >= budgets.max_seconds:
            return "budget_exceeded"
        if last.tool_calls:
            if _tool_call_count(run_messages) + len(last.tool_calls) > budgets.max_tool_calls:
                return "budget_exceeded"
            if state.get("token_count", 0) >= budgets.max_tokens:
                return "budget_exceeded"
            if state.get("llm_calls", 0) >= budgets.max_llm_calls:
                return "budget_exceeded"
            return "tools"
        return "finalize"

    def route_after_tools(state: AgentState) -> str:
        messages = state.get("messages", [])
        run_messages = messages[state.get("_initial_message_count", 0) :]
        if any(
            message.status == "error"
            for message in run_messages
            if isinstance(message, ToolMessage)
        ):
            return "tool_error"
        if _elapsed(state) >= budgets.max_seconds:
            return "budget_exceeded"
        if state.get("token_count", 0) >= budgets.max_tokens:
            return "budget_exceeded"
        if state.get("llm_calls", 0) >= budgets.max_llm_calls:
            return "budget_exceeded"
        return "agent"

    def finalize(state: AgentState) -> dict[str, Answer]:
        messages = state.get("messages", [])
        run_messages = messages[state.get("_initial_message_count", 0) :]
        last = messages[-1]
        try:
            citations = _citations(run_messages)
        except ToolOutputError:
            return {"answer": Answer(text="", abstention=AbstentionReason.TOOL_ERROR)}
        if not citations:
            return {"answer": Answer(text="", abstention=AbstentionReason.NO_EVIDENCE)}
        if not isinstance(last, AIMessage):
            raise TypeError("Expected an AIMessage as the final graph message")
        return {"answer": Answer(text=_text_content(last.content), citations=citations)}

    def set_budget_abstention(_: AgentState) -> dict[str, Answer]:
        return {"answer": Answer(text="", abstention=AbstentionReason.BUDGET_EXHAUSTED)}

    def set_tool_error(_: AgentState) -> dict[str, Answer]:
        return {"answer": Answer(text="", abstention=AbstentionReason.TOOL_ERROR)}

    graph: StateGraph[AgentState, RunContext, AgentState, AgentState] = StateGraph(
        AgentState, context_schema=RunContext
    )
    graph.add_node("initialize", RunnableLambda[AgentState, AgentState](initialize))
    graph.add_node("agent", call_model, input_schema=AgentState)
    graph.add_node("tools", tool_node)
    graph.add_node(
        "budget_exceeded",
        RunnableLambda[AgentState, dict[str, Answer]](set_budget_abstention),
    )
    graph.add_node("tool_error", RunnableLambda[AgentState, dict[str, Answer]](set_tool_error))
    graph.add_node("finalize", finalize, input_schema=AgentState)

    graph.set_entry_point("initialize")
    graph.add_edge("initialize", "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_model,
        {"tools": "tools", "budget_exceeded": "budget_exceeded", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "tools",
        route_after_tools,
        {"agent": "agent", "budget_exceeded": "budget_exceeded", "tool_error": "tool_error"},
    )
    graph.add_edge("budget_exceeded", END)
    graph.add_edge("tool_error", END)
    graph.add_edge("finalize", END)

    compiled = cast(Runnable[Any, Any], graph.compile())
    return cast(CompiledGraph, compiled.with_config({"recursion_limit": 25}))
