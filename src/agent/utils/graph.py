from functools import partial
from typing import Any, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from agent.utils.budgets import Budgets
from agent.utils.context import RunContext
from agent.utils.nodes.agent import (
    initialize_run,
    make_call_model,
    route_after_model,
    route_after_tools,
)
from agent.utils.nodes.outcomes import finalize, set_budget_abstention, set_tool_error
from agent.utils.state import AgentState

CompiledGraph = CompiledStateGraph[AgentState, RunContext, AgentState, AgentState]


def build_graph(model: BaseChatModel, tools: list[BaseTool], budgets: Budgets) -> CompiledGraph:
    tool_node = ToolNode(tools, handle_tool_errors=True)
    bound_model = model.bind_tools(tools)

    graph: StateGraph[AgentState, RunContext, AgentState, AgentState] = StateGraph(
        AgentState, context_schema=RunContext
    )
    graph.add_node("initialize", RunnableLambda[AgentState, AgentState](initialize_run))
    graph.add_node(
        "agent",
        RunnableLambda[AgentState, dict[str, object]](make_call_model(bound_model)),
        input_schema=AgentState,
    )
    graph.add_node("tools", tool_node)
    graph.add_node(
        "budget_exceeded",
        RunnableLambda[AgentState, dict[str, Any]](set_budget_abstention),
    )
    graph.add_node("tool_error", RunnableLambda[AgentState, dict[str, Any]](set_tool_error))
    graph.add_node(
        "finalize",
        RunnableLambda[AgentState, dict[str, Any]](finalize),
        input_schema=AgentState,
    )

    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", "agent")
    graph.add_conditional_edges(
        "agent",
        partial(route_after_model, budgets=budgets),
        {"tools": "tools", "budget_exceeded": "budget_exceeded", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "tools",
        partial(route_after_tools, budgets=budgets),
        {"agent": "agent", "budget_exceeded": "budget_exceeded", "tool_error": "tool_error"},
    )
    graph.add_edge("budget_exceeded", END)
    graph.add_edge("tool_error", END)
    graph.add_edge("finalize", END)

    compiled = cast(Runnable[Any, Any], graph.compile())
    return cast(CompiledGraph, compiled.with_config({"recursion_limit": 25}))
