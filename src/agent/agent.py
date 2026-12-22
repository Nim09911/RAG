from langchain_core.language_models.chat_models import BaseChatModel

from agent.utils.budgets import Budgets
from agent.utils.graph import CompiledGraph, build_graph
from agent.utils.tools.rag_tool import search_policies_mock_tool


def build_agent(model: BaseChatModel, budgets: Budgets) -> CompiledGraph:
    return build_graph(model, [search_policies_mock_tool], budgets)
