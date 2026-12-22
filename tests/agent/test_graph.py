from collections.abc import Sequence
from typing import Any, Self

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from pydantic import ConfigDict

from agent.utils.budgets import Budgets
from agent.utils.context import RunContext
from agent.utils.graph import build_graph
from agent.utils.nodes import agent as agent_nodes
from agent.utils.state import AbstentionReason, Answer
from agent.utils.tools import rag_tool
from agent.utils.tools.rag_tool import search_policies_mock_tool
from schemas.access import Role, UserContext


class ScriptedChatModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    responses: list[AIMessage]
    calls: int = 0
    bind_calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-test-model"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Self:
        del tools, kwargs
        self.bind_calls += 1
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        response = self.responses[self.calls]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=response)])


def _context() -> RunContext:
    return RunContext(user=UserContext(user_id="user-1", tenant_id="tenant-1", role=Role.EMPLOYEE))


def _budgets(**overrides: int | float) -> Budgets:
    values: dict[str, int | float] = {
        "max_model_calls_per_turn": 5,
        "max_tokens_per_turn": 10_000,
        "max_seconds_per_turn": 30,
    }
    values.update(overrides)
    return Budgets(**values)


def test_default_budgets_are_per_turn() -> None:
    budgets = Budgets()

    assert budgets.max_tool_calls_per_turn == 5
    assert budgets.max_model_calls_per_turn == 5
    assert budgets.max_tokens_per_turn == 3_000
    assert budgets.max_seconds_per_turn == 60


def test_react_graph_returns_citation_from_mock_tool() -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_policies",
                        "args": {"query": "annual leave"},
                        "id": "call-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Employees receive 22 days of annual leave."),
        ]
    )
    graph = build_graph(model, [search_policies_mock_tool], _budgets())

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "How much annual leave?"}]},
        context=_context(),
    )

    answer = result["answer"]
    assert isinstance(answer, Answer)
    assert answer.citations[0].chunk_id == "fixture-chunk-1A"
    assert "user_id" not in search_policies_mock_tool.args
    assert "tenant_id" not in search_policies_mock_tool.args
    assert "role" not in search_policies_mock_tool.args
    assert model.bind_calls == 1


def test_tool_uses_run_context_identity(monkeypatch: Any) -> None:
    seen_users: list[UserContext] = []

    def search_mock(query: str, user: UserContext) -> list[Any]:
        del query
        seen_users.append(user)
        return rag_tool.FIXTURE_CHUNKS

    monkeypatch.setattr(rag_tool, "search_policies_mock", search_mock)
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_policies",
                        "args": {
                            "query": "annual leave",
                            "user_id": "attacker",
                            "tenant_id": "attacker-tenant",
                            "role": "leadership",
                        },
                        "id": "call-identity",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Employees receive 22 days of annual leave."),
        ]
    )
    graph = build_graph(model, [search_policies_mock_tool], _budgets())
    context = _context()

    graph.invoke(
        {"messages": [{"role": "user", "content": "How much annual leave?"}]},
        context=context,
    )

    assert seen_users == [context.user]


def test_tool_call_budget_returns_budget_abstention() -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_policies",
                        "args": {"query": "annual leave"},
                        "id": "call-1",
                        "type": "tool_call",
                    },
                    {
                        "name": "search_policies",
                        "args": {"query": "annual leave"},
                        "id": "call-2",
                        "type": "tool_call",
                    },
                ],
            )
        ]
    )
    graph = build_graph(model, [search_policies_mock_tool], _budgets(max_tool_calls_per_turn=1))

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "How much annual leave?"}]},
        context=_context(),
    )

    answer = result["answer"]
    assert isinstance(answer, Answer)
    assert answer.abstention == AbstentionReason.BUDGET_EXHAUSTED


def test_model_call_budget_returns_budget_abstention() -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_policies",
                        "args": {"query": "annual leave"},
                        "id": "call-model-budget",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    graph = build_graph(model, [search_policies_mock_tool], _budgets(max_model_calls_per_turn=1))

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "How much annual leave?"}]},
        context=_context(),
    )

    answer = result["answer"]
    assert isinstance(answer, Answer)
    assert answer.abstention == AbstentionReason.BUDGET_EXHAUSTED
    assert model.calls == 1


def test_answer_without_retrieval_abstains() -> None:
    model = ScriptedChatModel(responses=[AIMessage(content="Unsupported answer.")])
    graph = build_graph(model, [search_policies_mock_tool], _budgets())

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "Answer without evidence."}]},
        context=_context(),
    )

    answer = result["answer"]
    assert isinstance(answer, Answer)
    assert answer.abstention == AbstentionReason.NO_EVIDENCE


def test_tool_failure_returns_tool_error_abstention() -> None:
    @tool("failing_search", description="A search tool that fails for testing.")
    def failing_search(query: str) -> str:
        raise RuntimeError(f"search failed: {query}")

    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "failing_search",
                        "args": {"query": "annual leave"},
                        "id": "call-failure",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    graph = build_graph(model, [failing_search], _budgets())

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "Search."}]},
        context=_context(),
    )

    answer = result["answer"]
    assert isinstance(answer, Answer)
    assert answer.abstention == AbstentionReason.TOOL_ERROR


def test_tool_time_overrun_prevents_another_model_call(monkeypatch: Any) -> None:
    now = [100.0]
    monkeypatch.setattr(agent_nodes, "monotonic", lambda: now[0])

    @tool("slow_search", description="A slow search tool for testing.")
    def slow_search(query: str) -> str:
        now[0] += 1.0
        return query

    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "slow_search",
                        "args": {"query": "annual leave"},
                        "id": "call-slow",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="This response must not be used."),
        ]
    )
    graph = build_graph(model, [slow_search], _budgets(max_seconds_per_turn=0.5))

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "Search."}]},
        context=_context(),
    )

    answer = result["answer"]
    assert isinstance(answer, Answer)
    assert answer.abstention == AbstentionReason.BUDGET_EXHAUSTED
    assert model.calls == 1


def test_final_answer_is_kept_when_total_token_budget_is_reached() -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_policies",
                        "args": {"query": "annual leave"},
                        "id": "call-token-budget",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content=[{"type": "text", "text": "Employees receive 22 days of annual leave."}],
                usage_metadata={"input_tokens": 9, "output_tokens": 1, "total_tokens": 10},
            ),
        ]
    )
    graph = build_graph(model, [search_policies_mock_tool], _budgets(max_tokens_per_turn=10))

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "How much annual leave?"}]},
        context=_context(),
    )

    answer = result["answer"]
    assert isinstance(answer, Answer)
    assert answer.abstention is None
    assert answer.text == "Employees receive 22 days of annual leave."
    assert answer.citations[0].chunk_id == "fixture-chunk-1A"


def test_second_invocation_resets_per_run_budgets() -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(content="A prior answer."),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_policies",
                        "args": {"query": "annual leave"},
                        "id": "call-second-run",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Employees receive 22 days of annual leave."),
        ]
    )
    graph = build_graph(model, [search_policies_mock_tool], _budgets(max_tool_calls_per_turn=1))

    first = graph.invoke(
        {"messages": [{"role": "user", "content": "First turn."}]}, context=_context()
    )
    second = graph.invoke(
        {"messages": [*first["messages"], {"role": "user", "content": "Second turn."}]},
        context=_context(),
    )

    answer = second["answer"]
    assert isinstance(answer, Answer)
    assert answer.abstention is None
    assert answer.citations[0].chunk_id == "fixture-chunk-1A"


def test_citations_do_not_leak_between_turns() -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_policies",
                        "args": {"query": "annual leave"},
                        "id": "call-first-turn",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Employees receive 22 days of annual leave."),
            AIMessage(content="Answer from no new retrieval."),
        ]
    )
    graph = build_graph(model, [search_policies_mock_tool], _budgets())

    first = graph.invoke(
        {"messages": [{"role": "user", "content": "How much annual leave?"}]},
        context=_context(),
    )
    second = graph.invoke(
        {"messages": [*first["messages"], {"role": "user", "content": "Answer again."}]},
        context=_context(),
    )

    answer = second["answer"]
    assert isinstance(answer, Answer)
    assert answer.abstention == AbstentionReason.NO_EVIDENCE
    assert answer.citations == []


def test_non_json_successful_tool_output_returns_tool_error() -> None:
    @tool("plain_search", description="A search tool that returns plain text.")
    def plain_search(query: str) -> str:
        return f"plain result: {query}"

    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "plain_search",
                        "args": {"query": "annual leave"},
                        "id": "call-plain",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="This text must not become an answer."),
        ]
    )
    graph = build_graph(model, [plain_search], _budgets())

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "Search plain text."}]},
        context=_context(),
    )

    answer = result["answer"]
    assert isinstance(answer, Answer)
    assert answer.abstention == AbstentionReason.TOOL_ERROR
