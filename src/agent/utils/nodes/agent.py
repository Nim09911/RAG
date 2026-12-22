from collections.abc import Callable, Sequence
from functools import partial
from time import monotonic
from typing import Any, cast

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import Runnable

from agent.utils.budgets import Budgets
from agent.utils.state import AgentState


def initialize_run(state: AgentState) -> AgentState:
    messages = state.get("messages", [])
    return cast(
        AgentState,
        {
            "started_at": monotonic(),
            "model_calls_this_turn": 0,
            "tokens_this_turn": 0,
            "_initial_message_count": len(messages),
        },
    )


def make_call_model(
    bound_model: Runnable[Any, Any],
) -> Callable[[AgentState], dict[str, object]]:
    return partial(call_model, bound_model=bound_model)


def call_model(state: AgentState, *, bound_model: Runnable[Any, Any]) -> dict[str, object]:
    messages = state.get("messages", [])
    response = bound_model.invoke(messages)
    if not isinstance(response, AIMessage):
        raise TypeError("Chat model must return an AIMessage")
    usage = response.usage_metadata
    tokens = int(usage.get("total_tokens", 0)) if usage is not None else 0
    return {
        "messages": [response],
        "model_calls_this_turn": state.get("model_calls_this_turn", 0) + 1,
        "tokens_this_turn": state.get("tokens_this_turn", 0) + tokens,
    }


def _tool_call_count(messages: Sequence[BaseMessage]) -> int:
    return sum(isinstance(message, ToolMessage) for message in messages)


def _elapsed(state: AgentState) -> float:
    started_at = state.get("started_at")
    return 0.0 if started_at is None else monotonic() - started_at


def _turn_messages(state: AgentState) -> Sequence[BaseMessage]:
    messages = state.get("messages", [])
    initial_count = state.get("_initial_message_count", 0)
    return messages[initial_count:]


def _over_budget(state: AgentState, budgets: Budgets, *, check_tool_calls: bool = False) -> bool:
    exceeds_run_limit = (
        _elapsed(state) >= budgets.max_seconds_per_turn
        or state.get("tokens_this_turn", 0) >= budgets.max_tokens_per_turn
        or state.get("model_calls_this_turn", 0) >= budgets.max_model_calls_per_turn
    )
    if exceeds_run_limit:
        return True
    messages = _turn_messages(state)
    last = messages[-1] if messages else None
    pending_calls = len(last.tool_calls) if isinstance(last, AIMessage) else 0
    exceeds_tool_limit = (
        _tool_call_count(messages) + pending_calls > budgets.max_tool_calls_per_turn
    )
    return check_tool_calls and exceeds_tool_limit


def route_after_model(state: AgentState, *, budgets: Budgets) -> str:
    messages = state.get("messages", [])
    last = messages[-1]
    if not isinstance(last, AIMessage):
        raise TypeError("Expected an AIMessage from the agent node")
    if last.tool_calls:
        return "budget_exceeded" if _over_budget(state, budgets, check_tool_calls=True) else "tools"
    return "budget_exceeded" if _elapsed(state) >= budgets.max_seconds_per_turn else "finalize"


def route_after_tools(state: AgentState, *, budgets: Budgets) -> str:
    if any(
        message.status == "error"
        for message in _turn_messages(state)
        if isinstance(message, ToolMessage)
    ):
        return "tool_error"
    return "budget_exceeded" if _over_budget(state, budgets) else "agent"
