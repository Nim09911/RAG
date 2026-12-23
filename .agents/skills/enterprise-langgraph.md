---
name: langgraph-enterprise-code
description: Best practices for writing production-grade LangGraph (Python) code. Covers LLM workflows and agents (prompt chaining, parallelization, routing, orchestrator-worker with Send, evaluator-optimizer, tool-calling agents, subgraphs, human-in-the-loop), state schemas (TypedDict, dataclass, Pydantic) and reducers, memory (trimming, summarization, RemoveMessage, long-term Store), checkpointer usage with Postgres (thread ids, durability, state history, retention, encryption), and the FastAPI API layer (service class, SSE streaming, interrupts, errors, testing). Use whenever the user writes, reviews or refactors LangGraph code (StateGraph, nodes, edges, reducers, agents, tools, memory, checkpointers, streaming or resuming runs from FastAPI), even if they do not say "best practices". For repo and infrastructure setup (uv, pool, docker, CI) use the langgraph-fastapi-setup skill.
---
 
# LangGraph enterprise-grade code
 
Guidance for writing and reviewing LangGraph code and the FastAPI layer around it. Repo bootstrap, pool wiring, migrations, Docker and CI belong to `langgraph-fastapi-setup`.
 
LangGraph is a low-level orchestration runtime: state, durable execution via checkpointers, streaming, human-in-the-loop. Keep layers apart: routes → service → compiled graph → nodes.
 
Verified against docs.langchain.com (LangGraph 1.x, Nov 2026). Snippets come from the docs and were not executed against installed packages. Check signatures listed under "Verify against installed version" in the reference at https://reference.langchain.com/python/langgraph.
 
## Workflow
 
1. **Clarify only what changes the design**, in one short message if unknown: fixed steps or model-chosen path, tools needed and their side effects, what must persist per conversation vs per user, approval points, streaming need.
2. **Pick the pattern** from the decision table. Prefer the simplest that fits.
3. **Design state first**: fields, which are lists/dicts needing reducers, input/output schemas, runtime context.
4. **Write nodes as factories** that receive dependencies, then the builder, then routing.
5. **Add memory management** before the context window becomes a problem, not after.
6. **Add the API layer**: service class, sync and streaming endpoints, interrupt handling, error mapping.
7. **Test** with `InMemorySaver` and a fake chat model, then against real Postgres.
8. **Review** against the rules and checklist below.
 
## Decision table
 
| Need | Use | Read |
|---|---|---|
| Fixed sequence of LLM steps | Prompt chaining | references/workflows-and-agents.md |
| Independent sub-tasks | Parallelization (fan-out + reducer) | same |
| Pick one specialist branch | Routing (structured output + conditional edges) | same |
| Sub-tasks unknown until runtime | Orchestrator-worker (`Send`) | same |
| Generate, grade, retry | Evaluator-optimizer with attempt cap | same |
| Model chooses tools and steps | Tool-calling loop (`ToolNode`) or `langchain.agents.create_agent` | same |
| Pause for approval or input | `interrupt()` + `Command(resume=...)` | same + references/api-layer.md |
| State shape, reducers, schemas, runtime context | | references/state-and-memory.md |
| Context window growing | Trim, summarize, `RemoveMessage` | references/state-and-memory.md |
| Cross-thread user memory | `AsyncPostgresStore` | references/state-and-memory.md |
| Durability, thread ids, history, locking, encryption, retention | | references/persistence-usage.md |
| Routes, SSE, auth, errors, cancellation, observability, tests | | references/api-layer.md |
 
A fixed workflow beats an agent when the steps are known: cheaper, testable, predictable. Use an agent loop only when the model must choose the path.
 
## Non-negotiable rules
 
1. **Compile once, reuse.** The graph is built at startup (see `langgraph-fastapi-setup`) and reused. Never compile or create a checkpointer per request.
2. **Async end to end.** `ainvoke`/`astream`, async nodes, async tools, async clients. `AsyncPostgresSaver` needs the async graph API. Blocking calls in a node stall every request; wrap unavoidable sync code in `asyncio.to_thread`.
3. **State is small and serializable.** Messages, ids, short strings, counters. Large payloads live in object storage or a DB; state holds references. State is rewritten to Postgres at each super-step.
4. **Pydantic at the boundaries, dataclass/TypedDict inside.** Request/response models and structured LLM output use Pydantic. Graph state uses `@dataclass` or `TypedDict`: cheaper per step with no validation surprises.
5. **Every channel written by parallel branches or loops has a reducer** (`add_messages`, `operator.add`, custom). Without one, writes overwrite and concurrent writes raise `InvalidUpdateError`.
6. **Nodes return partial updates and never mutate state.** Side effects are idempotent: on resume or retry a node re-executes from its start.
7. **Inject dependencies through factories or closures** (`make_agent_node(llm, tools)`), not globals. Per-run configuration that is not conversation data (`user_id`, model choice) goes in `context_schema` and is read through `Runtime[Context]`.
8. **Use `input_schema`** so callers cannot write internal channels such as `summary` or flags.
9. **Thread ids are server-controlled.** Generate UUIDs, namespace by tenant or user (`f"{user_id}:{uuid}"`), keep under 255 characters, never accept a raw client id. One active run per thread; return 409 when busy.
10. **Bound the context.** Trim or summarize before the window overflows. Never separate an `AIMessage` with `tool_calls` from its `ToolMessage` results when cutting history. Long-term facts go to the Store, not into ever-growing state.
11. **Every loop has an exit.** Set `recursion_limit` in config, cap evaluator and agent iterations with a counter in state, put timeouts on model and tool calls, and map `GraphRecursionError` to a clean API error.
12. **Retries belong on nodes** (`RetryPolicy`) for transient failures, plus model client `timeout`/`max_retries`. Do not blindly retry non-idempotent tools, and do not multiply node retries by client retries.
13. **Tools are least-privilege.** Typed async signatures, Pydantic `args_schema`, explicit timeouts, short results, no secrets in error text. Destructive or costly tools pause on `interrupt()`.
14. **Stream with SSE** using `astream(stream_mode="messages")`, filter by `metadata["langgraph_node"]`, send an `error` event instead of crashing the stream, set `X-Accel-Buffering: no`.
15. **Human-in-the-loop needs a checkpointer and a `thread_id`.** Surface pending interrupts through the API; resume with `Command(resume=...)` using the same thread and context.
16. **Choose durability deliberately**: `"sync"` for steps with real-world side effects, `"async"` for chat, `"exit"` only for short throwaway runs.
17. **Secure persisted state.** Strict msgpack deserialization, `EncryptedSerializer` for sensitive state, no pickle fallback, authorize every thread endpoint from verified credentials.
18. **Observe.** Pass `metadata` (user, tenant) and `tags` in the run config; log `thread_id` and a request id on every line; do not log message content by default.
19. **Test without infrastructure first**: `InMemorySaver` + fake chat model; then a small suite against real Postgres covering persistence across graph instances, recursion limit, busy thread, interrupt and resume.
20. **Typed, lint-clean, small units.** Type hints on every function, no code smells, DRY, single responsibility per node, comments only where logic is non-obvious.
 
## Canonical shapes
 
Graph factory (dependency injection, no globals):
 
```python
def build_graph(*, llm, tools, checkpointer=None, store=None) -> CompiledStateGraph:
    builder = StateGraph(ChatState, context_schema=ChatContext, input_schema=ChatInput)
    builder.add_node("agent", make_agent_node(llm, tools), retry_policy=RetryPolicy(max_attempts=3))
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer, store=store)
```
 
State with a reducer, dataclass flavor:
 
```python
@dataclass
class ChatState:
    messages: Annotated[list[AnyMessage], add_messages] = field(default_factory=list)
    summary: str = ""
```
 
Per-call config:
 
```python
config = {
    "configurable": {"thread_id": f"{user_id}:{thread_uuid}"},
    "recursion_limit": 25,
    "metadata": {"user_id": user_id},
}
await graph.ainvoke({"messages": [HumanMessage(content=text)]}, config,
                    context=ChatContext(user_id=user_id), durability="async")
```
 
Service boundary: routes call `ChatService`; only the service touches the graph (details in references/api-layer.md).
 
## Review checklist
 
- Graph compiled per request, or checkpointer created per request?
- Sync LLM, HTTP or DB calls inside async nodes?
- Parallel or looping channels without reducers? Large blobs or non-serializable objects in state?
- Clients able to set internal state keys (no `input_schema`)?
- Client-controlled `thread_id`; no per-thread run guard; no ownership check?
- Unbounded message history; tool-call/result pairs split by trimming?
- Loops without caps; no `recursion_limit`; no timeouts on model or tools?
- Non-idempotent side effects before an `interrupt()` or in retried nodes?
- Streaming without error events, node filtering or disconnect handling?
- Raw exception text returned to clients; no auth on thread endpoints?
- No fake-model tests; nothing tested against real Postgres?
 
## Verify against installed version
 
These changed across 0.x → 1.x and may change again; confirm in the reference before use: `retry_policy=` on `add_node`; `durability=` on `ainvoke`/`astream`; `Runtime` and `context=`; `Overwrite` import path; `langchain.agents.create_agent` parameters; `DeltaChannel` (beta, `langgraph>=1.2`); `AsyncPostgresStore` index/TTL options; `version="v2"` stream output format.
 
## Source map
 
- Overview: https://docs.langchain.com/oss/python/langgraph/overview
- Persistence, checkpointers, stores: `/oss/python/langgraph/persistence`, `/checkpointers`, `/stores`
- Durable execution: `/oss/python/langgraph/durable-execution`
- Graph API (state, reducers, schemas): `/oss/python/langgraph/use-graph-api`
- Workflows and agents: `/oss/python/langgraph/workflows-agents`
- Memory: `/oss/python/langgraph/add-memory`
- API reference: https://reference.langchain.com/python/langgraph
 
## Course map (Intro to LangGraph, LangChain Academy)
 
The course page is behind a login; this mapping follows its public syllabus structure.
 
| Module | Topic | Here |
|---|---|---|
| 1 | Simple graph, chain, router, agent, agent with memory | workflows-and-agents.md |
| 2 | State schema, reducers, multiple schemas, trim/filter, summarizing chatbot, external DB memory | state-and-memory.md, persistence-usage.md |
| 3 | Streaming, breakpoints, editing state, dynamic breakpoints, time travel | api-layer.md (SSE, interrupts), persistence-usage.md (state history) |
| 4 | Parallelization, subgraphs, map-reduce, research assistant | workflows-and-agents.md |
| 5 | Long-term memory Store, profile and collection schemas, memory agent | state-and-memory.md |
 