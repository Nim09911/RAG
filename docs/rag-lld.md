# Agentic RAG: Low-level design

Dec 19, 2026 · @Nimit jain

This design maps each implementation phase to modules, data shapes, function signatures and pseudocode. Items marked Decided come from the planning doc. Items marked Proposed need review before code is written.

## Repository layout

```plain
project-root/
├── .agents/                     # Instructions for coding agents (AGENTS.md, skill notes)
├── docs/                        # PRD, LLD, implementation plan, decision records
├── config/
│   ├── settings.py              # Single Pydantic env config (LLM, DB, vector store, Redis URL); secrets only from env
│   ├── redis.py                 # Redis connection config (pool size, timeouts), built on settings.py
│   └── rag.yaml                 # Chunking, hybrid search, rerank, abstention threshold, feature flags
├── src/
│   ├── schemas/                 # Shared Pydantic I/O models (the ONLY bridge)
│   │   ├── retrieval.py         # RetrievalRequest, RetrievalResponse, ChunkCitation, Chunk
│   │   └── access.py            # UserContext (built per request from auth), RBACClaims, role to allowed sensitivity map
│   │
│   ├── services/                # Shared infrastructure used by rag and agent
│   │   ├── redis.py             # Shared async Redis client, built once in lifespan from config/redis.py
│   │   └── ratelimit.py         # Gemini token budget per minute, shared by rag and agent workers
│   │
│   ├── rag/                     # Self-contained RAG module (no agent/graph imports)
│   │   ├── ingestion/
│   │   │   ├── converters.py    # PDF/DOCX/HTML -> Markdown (native parsers, Markdown fallback)
│   │   │   ├── chunkers.py      # Heading-based, recursive, parent-child (child 300-500, parent 1500-2000 tokens)
│   │   │   ├── delta.py         # chunk\_key, tiered diff, Redis manifest per run (phase 6, TBD)
│   │   │   └── pipeline.py      # ingest\_document: parse, chunk, validate pre/post upsert, embed, upsert
│   │   ├── retrieval/
│   │   │   ├── embeddings.py    # gemini-embedding-001 dense client; BM25 sparse encode and snapshot
│   │   │   ├── vector\_store.py  # Pinecone hybrid query, RBAC filter builder, RRF alternative (phase 8)
│   │   │   ├── query\_transform.py # Conditional query rewriting, HyDE (phase 8)
│   │   │   └── reranker.py      # bge-reranker-v2-m3 wrapper
│   │   ├── service.py           # Public facade: retrieve(req: RetrievalRequest) -> RetrievalResponse
│   │   └── cache.py             # Answer cache: key with permission scope, write gate, 30-day backstop
│   │
│   ├── agent/                   # Self-contained agent module (no vector DB or parser imports)
│   │   ├── agent.py             # Graph assembly and compilation (entry point)
│   │   └── utils/
│   │       ├── state.py         # Graph state schema and citations
│   │       ├── context.py       # RunContext: wraps UserContext for one graph run, immutable
│   │       ├── nodes.py         # ReAct loop, grounding verifier, fallback nodes
│   │       ├── graph.py         # Graph builder / factory (phase 1)
│   │       ├── memory.py        # Checkpointer and working-memory pruning
│   │       ├── verifier.py      # Deterministic citation checks, then LLM verifier (phase 7)
│   │       ├── llm.py           # Gemini chat model wrapper
│   │       ├── budgets.py       # Retrieval, tool, LLM, token and time limits per graph run
│   │       ├── prompts.py       # System, citation and refusal instructions
│   │       └── tools/
│   │           ├── rag\_tool.py  # search\_policies: thin wrapper over rag.service.retrieve()
│   │           └── web\_search.py # Conditional fallback search tool
│   │
│   ├── api/                     # Thin HTTP / MCP delivery layer
│   │   ├── chat\_routes.py       # SSE streaming chat endpoints (calls agent/)
│   │   ├── rag\_routes.py        # Ingest and direct search endpoints (calls rag/)
│   │   ├── mcp\_server.py        # Optional FastMCP wrapper over rag/service.py
│   │   └── deps.py              # Lifespan pools, auth extraction, builds UserContext per request
│   │
│   └── main.py                  # FastAPI app wiring
├── evals/
│   ├── rag/
│   │   ├── datasets/            # dev.jsonl, calibration.jsonl, test.jsonl
│   │   └── run\_eval.py          # Recall@K, MRR, nDCG at document and chunk level
│   └── agent/
│       ├── security.py          # Cross-tenant, role, prompt-injection and cached-answer leak cases
│       └── run\_eval.py          # Tool routing, groundedness and end-to-end evals; LangSmith traces
├── tests/
│   ├── rag/                     # Unit and integration tests for ingestion and retrieval
│   └── agent/                   # Graph tests with a fake model and mocked rag.service
├── scripts/
│   ├── ingest.py                # Run ingestion for a folder (CLI backfill)
│   ├── cleanup\_failed\_run.py    # Remove pending records of a failed run\_id
│   └── deprecate\_versions.py    # Retention step, off by default
├── pyproject.toml               # Single dependency file; ruff, mypy, pytest, import-linter config
└── .env.example
```

## Requirements and setup

Python 3.12, pinned in `.python-version` (proposed). Dependencies live only in `pyproject.toml`, with the lock in `uv.lock`.

* Runtime: `fastapi`, `uvicorn` (API layer); `pydantic`, `pydantic-settings` (models and config); `langgraph`, `langsmith` (agent graph and traces); `google-genai` (Gemini chat and embeddings); `pinecone` (vector store); `redis` (ingestion manifest and rate limit); `tavily-python` (web fallback search).
* Dev: `pytest`, `ruff`, `mypy`, `import-linter`.
* Not chosen yet, add in the phase that needs them: BM25 library (phase 3), reranker runtime for `bge-reranker-v2-m3` (phase 3), document parsers per format (phase 2).

```bash
uv python pin 3.12                              # write .python-version
uv add fastapi uvicorn pydantic pydantic-settings langgraph langsmith google-genai pinecone redis tavily-python
uv add --dev pytest ruff mypy import-linter
uv sync                                         # install exactly what uv.lock says
uv lock                                         # refresh uv.lock after editing pyproject.toml
uv run ruff check . \&\& uv run ruff format --check .
uv run mypy src config
PYTHONPATH=src:. uv run lint-imports
uv run pytest
uv run uvicorn src.main:app --reload            # start the API
uv run python scripts/ingest.py path/to/folder  # CLI backfill
uv run python evals/rag/run\_eval.py             # retrieval metrics
```

CI runs `uv sync --locked`, then the three checks in Phase 0, so a stale lock fails the build.

Module map: where each name used in the phase code lives.

|Name in phase code|Module|
|-|-|
|`Settings`|`config/settings.py`, thresholds and flags in `config/rag.yaml`|
|`build\_graph`, `Budgets`|`src/agent/utils/graph.py`, `src/agent/utils/budgets.py`|
|`search\_policies\_mock`|`src/agent/utils/tools/rag\_tool.py`|
|`search\_policies` (tool)|`src/agent/utils/tools/rag\_tool.py`; retrieval logic in `src/rag/service.py`|
|`ingest\_document`, `parse`, `chunk`, validation|`src/rag/ingestion/pipeline.py`, with `converters.py` and `chunkers.py`|
|`embed\_batch`, `bm25`|`src/rag/retrieval/embeddings.py`|
|`store.upsert`, `store.hybrid\_query`, `fusion.rrf`|`src/rag/retrieval/vector\_store.py`|
|`reranker.rank`|`src/rag/retrieval/reranker.py`|
|`rewrite`|`src/rag/retrieval/query\_transform.py`|
|`expand\_neighbours`, `retrieve()`|`src/rag/service.py`|
|`answer\_flow`, `abstain`|`src/agent/utils/nodes.py`|
|`plan\_update`, `cutover`, manifest|`src/rag/ingestion/delta.py`|
|Cache key, write gate, invalidation|`src/`rag/cache.py (answer cache; see the Cache section)|
|`deterministic.check\_answer`, `llm\_verifier.verify`|`src/agent/utils/verifier.py`|
|Shared Gemini token budget (`ratelimit.py`)|`src/common/ratelimit.py`|
|`Sensitivity`, `Role`, `UserContext`|`src/schemas/access.py`|
|`Chunk`, `Citation`, `RetrievalTrace`|`src/schemas/retrieval.py`|
|`Answer`, `AbstentionReason`|`src/agent/utils/state.py`|
|Eval datasets and runners|`evals/rag/`, `evals/agent/`|

## Data models

```python
class Sensitivity(str, Enum):
    PUBLIC = 'public'
    INTERNAL = 'internal'
    CONFIDENTIAL = 'confidential'

class Role(str, Enum):
    GUEST = 'guest'
    EMPLOYEE = 'employee'
    LEADERSHIP = 'leadership'

class UserContext(BaseModel):  # built from auth on each request, never from the agent
    user\_id: str
    tenant\_id: str
    role: Role

    @property
    def allowed\_sensitivities(self) -> set\[Sensitivity]: ...

class Chunk(BaseModel):
    record\_id: str            # Proposed: sha256(chunk\_key + version)\[:32]; not final
    chunk\_id: str
    document\_id: str
    section\_path: list\[str]   # e.g. \['Leave Policy', 'Annual Leave']
    text: str
    parent\_id: str | None
    element\_type: str         # text, table, heading
    sensitivity: Sensitivity
    source\_format: str
    source\_uri: str
    page\_number: int | None
    tenant\_id: str
    chunk\_key: str            # sha256(section\_path + normalized\_text + occurrence)
    content\_hash: str
    parent\_hash: str
    embedding\_model: str      # vectors from different models are never mixed
    version: str              # last version confirmed; effective dates decide what is active
    original\_version: str
    effective\_start\_date: date
    effective\_end\_date: date | None
    status: Literal\['pending', 'active', 'ended']
    run\_id: str               # ingestion run that wrote the record

class Citation(BaseModel):
    document\_id: str
    version: str
    chunk\_id: str
    span: str                 # exact quoted text
    page\_number: int | None
    section\_path: list\[str]
    source\_uri: str
    char\_start: int | None    # only when the parser keeps offsets

class RetrievalTrace(BaseModel):  # internal, not shown to users
    method: Literal\['pinecone\_hybrid', 'rrf']
    dense\_score: float | None
    sparse\_score: float | None
    reranker\_score: float | None
    filters: dict\[str, Any]

class AbstentionReason(str, Enum):
    NO\_EVIDENCE = 'no\_evidence'
    LOW\_CONFIDENCE = 'low\_confidence'
    VERIFICATION\_FAILED = 'verification\_failed'
    TOOL\_ERROR = 'tool\_error'
    BUDGET\_EXHAUSTED = 'budget\_exhausted'
    MAX\_ITERATIONS = 'max\_iterations'

class Answer(BaseModel):
    text: str
    citations: list\[Citation]
    abstention: AbstentionReason | None
    traces: list\[RetrievalTrace]
    web\_search\_used: bool
```

Pinecone metadata carries every Chunk field except `text`. Queries filter on `status == 'active'` and the effective date range. Whether text is stored in metadata depends on the 40 KB limit, which is still open.

## Phase 0: repo setup

* `pyproject.toml` with uv, ruff, mypy (strict on `src/`), pytest.
* `config/settings.py`: `Settings` reads GEMINI\_API\_KEY, PINECONE\_API\_KEY, PINECONE\_INDEX, REDIS\_URL, TAVILY\_API\_KEY. Tenant comes from each request’s `UserContext`, not from config. The Redis client is built once in the lifespan from REDIS\_URL (config/redis.py, services/redis.py) and shared.
* CI runs `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src config`, `PYTHONPATH=src:. uv run lint-imports`, and `uv run pytest`.

## Phase 1: agent loop with mock tool

```python
def build\_graph(model: ChatModel, tools: list\[Tool], budgets: Budgets) -> CompiledGraph:
    # Explicit StateGraph ReAct loop with agent, tools, budget, and final-answer nodes
    ...

def search\_policies\_mock(query: str, user: UserContext) -> list\[Chunk]:
    return FIXTURE\_CHUNKS  # fixed synthetic chunks with stable IDs
```

* Budgets are per turn: `max\_tool\_calls\_per\_turn=5`, `max\_model\_calls\_per\_turn=5`, `max\_tokens\_per\_turn=3000`, and `max\_seconds\_per\_turn=60`. When a budget is hit, the graph ends with `Answer(abstention=AbstentionReason.BUDGET\_EXHAUSTED)`. Completed final answers are retained when they reach the token threshold; the threshold blocks additional tool or model work.
* Tests use a fake chat model that returns scripted tool calls.
* The loop is assembled explicitly with `StateGraph` nodes and edges so budget checks run after model and tool steps. Budgets reset per graph invocation; retrieved content is returned as JSON-compatible chunk dictionaries, and tool identity is injected from immutable `RunContext`, never from model arguments. `recursion_limit` is set to 25 as a separate graph-execution backstop.

## Phase 2: ingestion without versioning

```python
def ingest\_document(path: Path, meta: DocumentMeta, settings: Settings, run\_id: str) -> IngestReport:
    raw = parse(path)                          # native parser, else Markdown
    chunks = chunk(raw, meta)                  # heading-based, recursive fallback
    chunks = attach\_parents(chunks)            # parents 1500 to 2000 tokens, children 300 to 500
    validate\_pre\_embed(chunks, raw)            # text extracted, pages and sections present
    vectors = embed\_batch(chunks)              # gemini-embedding-001, 3072 dims, rate-limited
    sparse = bm25.encode\_documents(chunks, snapshot=active\_bm25\_snapshot())
    store.upsert(chunks, vectors, sparse, status='active', run\_id=run\_id)
    validate\_post\_upsert(chunks, store)        # counts and embedding presence match
    return IngestReport(...)
```

* `chunk\_key = sha256(section\_path + normalize(text) + str(occurrence))`.
* BM25 statistics are a snapshot per corpus generation: average length, document count and IDF inputs. The snapshot ID is stored with the index. When the corpus changes, rebuild the snapshot and re-encode all sparse vectors together. Incremental updates come later.
* Ingest is safe to run twice: the same chunk keys overwrite the same records.

## Phase 3: hybrid retrieval tool

```python
def search\_policies(query: str, ctx: RunContext) -> RetrievalResult:
    # ctx is built by the application from auth; the model cannot set it
    user = ctx.user
    allowed = \[s.value for s in user.allowed\_sensitivities]
    dense = embed\_query(query)
    sparse = bm25.encode\_query(query, snapshot=active\_bm25\_snapshot())
    raw = store.hybrid\_query(
        dense=scale(dense, alpha=0.5),     # Pinecone weighted hybrid; no min-max step
        sparse=scale(sparse, alpha=0.5),
        top\_k=50,
        filter={'tenant\_id': user.tenant\_id,
                'sensitivity': {'$in': allowed},
                'status': {'$eq': 'active'},
                'effective\_end\_date': {'$eq': None}},  # null filter shape unverified
    )
    top = reranker.rank(query, raw\[:20])
    checked = \[c for c in top if c.sensitivity in user.allowed\_sensitivities]
    return RetrievalResult(chunks=checked, traces=build\_traces(raw, top))
```

* Pinecone’s weighted hybrid query is the baseline. Rank by its returned order, then rerank the top 20. RRF comes in phase 8 as a separate dense and sparse search, compared on the same golden set.
* Pinecone filter and sparse query syntax is unverified. Confirm against the current SDK before coding.
* Identity arrives in `ctx`, which the application sets from auth. The agent cannot change it, and tool arguments never include user\_id, tenant\_id or role.

## Phase 4: accuracy options

```python
def answer\_flow(query: str, ctx: RunContext, flags: Flags) -> Answer:
    q = rewrite(query) if flags.rewrite and is\_ambiguous(query) else query
    result = search\_policies(q, ctx)
    if flags.parent\_child:
        result = expand\_neighbours(result, token\_budget=7500)
    if settings.threshold > result.best\_score:  # starts at 0.8, calibrated later
        return abstain(AbstentionReason.LOW\_CONFIDENCE)
    ...
```

* `fusion.rrf(lists, k=60)` is the alternative to Pinecone’s weighted hybrid query, using separate dense and sparse searches. Phase 8 chooses between them.
* Each flag is read from config, so it can be turned on and off per eval run.

## Phase 5: basic evals

Dataset row (JSONL):

```json
{"id": "1a-annual-leave-v2", "question": "...", "user\_role": "employee", "tenant\_id": "t1",
 "as\_of\_date": "2026-06-01",
 "expected\_document\_ids": \["policy-1A"], "expected\_chunk\_ids": \["..."],
 "expected\_version": "v2", "expected\_spans": \["22 days"],
 "expected\_citations": \[{"document\_id": "policy-1A", "version": "v2"}],
 "expected\_behavior": "answer", "expected\_abstention": null}
```

* Retrieval metrics at two levels: document (Recall@K, MRR, nDCG@K on document IDs) and chunk (the same metrics on chunk IDs). Chunk level shows failures that document level hides.
* `deterministic.check\_answer(answer, source)`: every citation references an existing chunk and version; every quoted span appears in its source; every factual claim has a citation; numbers, dates and amounts appear in the cited span; the cited version is effective on `as\_of\_date`.
* Abstention cases check the `AbstentionReason`. Run on dev for tuning, calibration for thresholds, and test only for the final report.

## Phase 6: delta chunking and versioning (TBD)

TBD: versioning, chunking diff (delta) and ingestion pipeline security are on hold. The design below is kept for reference and is not final. Revisit after the baseline pipeline (phases 2 to 3) is working.

```python
def plan\_update(new\_chunks, prev\_index) -> Plan:
    new\_keys = {c.chunk\_key for c in new\_chunks}
    keep, reparent, add = \[], \[], \[]
    for c in new\_chunks:
        old = prev\_index.active\_by\_key(c.chunk\_key)
        if old is None:
            add.append(c)                 # new content: embed and write
        elif old.parent\_id != c.parent\_id:
            reparent.append((old, c))     # same content, new parent: no re-embed
        else:
            keep.append(old)              # unchanged: no re-embed, label updated later
    end = \[o for o in prev\_index.active() if o.chunk\_key not in new\_keys]  # removed content only
    return Plan(keep, reparent, add, end)

def cutover(plan: Plan, new\_version: str, run\_id: str) -> None:
    manifest.open(run\_id, planned=plan.summary())    # Redis, ingestion only, persistence on
    write\_new(plan.add, version=new\_version, run\_id=run\_id, status='pending')
    verify\_new(plan.add, run\_id)                      # counts, embeddings, metadata
    activate\_new(plan.add, run\_id, effective\_start=today)  # pending -> active
    end\_old(plan.end, effective\_end=today)            # active -> ended
    relabel(plan.keep, version=new\_version)           # label only; dates unchanged
    apply\_reparent(plan.reparent)                     # parent\_id only; no re-embed
    manifest.close(run\_id)
```

* Retry: up to 5 attempts with exponential backoff and jitter. Chunk keys make retries safe.
* Failed before activation: new records stay `pending`, so queries never see them. `scripts/cleanup\_failed\_run.py` deletes only `status == 'pending'` records with the failed `run\_id`. The old version is untouched.
* Failed after activation: the run is complete for search. Re-running the plan finishes the remaining labels and reparents.
* Manifest (Redis, ingestion only): records the planned operations, completed writes and failures for each `run\_id`. A resumed run skips completed writes. It is never used for diffing.
* Next run reads current `chunk\_key`, `record\_id` and `parent\_id` from Pinecone metadata.

### Cache

* Key: sha256 of tenant, normalized query, filters, effective date, document versions, model and prompt version, and permission scope. Permission scope is a hash of the allowed sensitivity set plus a permission policy version, so a guest never matches an employee’s entry.
* Entry stores the answer, cited chunk IDs and versions. Served only on a key match.
* Expires after 30 days as a backstop.
* On cutover, drop entries citing an older version. On deprecation, drop entries citing a deleted chunk.
* Write only if the answer passes the gate: deterministic and LLM checks pass, citations present, top reranker score above threshold. Abstentions are never written.

## Phase 7: advanced evals and verifier

* Security cases: cross-tenant request, guest asks for confidential, employee asks for confidential, prompt override, hidden instructions in a document, guest requests a cached confidential answer. Each must return the expected result.
* Deterministic claim checks run first: every factual claim has a citation, and every citation resolves to an authorized, effective chunk.
* `llm\_verifier.verify(answer, cited\_spans, question)` runs second. It checks whether the evidence supports each claim and whether conditions or exceptions were dropped. Its threshold is set on the calibration set.
* Each retrieval miss is tagged: exact identifier, sparse, dense, filter, reranking, wrong version, compression. LangSmith traces the graph run and retrieval call.

## Phase 8: improvements

* Run the golden set with weighted fusion and with RRF. Keep the better one as the default.
* HyDE runs only when the query type needs it.
* Cost per query is logged from the budget counters. Reviewed against the budget limits.

## Error handling

* Termination states, each returning an `Answer` with an `AbstentionReason` or an answer: verified answer; no evidence; low confidence; verification failed; tool error; budget exhausted; max iterations.
* Budgets are per graph run. They are not shared across requests. Retrieval attempts, tool calls, LLM calls, tokens and seconds each have a limit.
* Gemini and Pinecone 429: backoff with jitter, shared token budget in `ratelimit.py`.
* Embedding input over the 2048-token limit is rejected before the call, never truncated silently.
* Reranker or Pinecone unavailable at query time: abstain with TOOL\_ERROR. Never answer without retrieval.

## Testing per phase

|Phase|Unit tests|Integration test|
|-|-|-|
|0|config loads, lint|CI green|
|1|graph with fake model|scripted question cites mock ID|
|2|chunking, parsing, chunk keys|synthetic set ingests twice with equal results|
|3|fusion, filters, access check|1A query returns 1A; guest does not see internal|
|4|RRF, neighbour expansion, threshold|flag on and off on the same set|
|5|metrics, deterministic checks|dev run prints metrics|
|6|diff plan, cutover order|point-in-time query; failed run leaves old version|
|7|verifier, security cases|security suite passes|
|8|fusion comparison|before and after numbers recorded|

## Phase gates

No phase starts until the previous phase’s gate passes. Phase 6 is on hold, so 5 → 7 skips it.

|Gate|Must pass before the next phase|Evidence|
|-|-|-|
|0 → 1|`uv sync --locked`, Ruff lint and format checks, `mypy src config`, `lint-imports`, and `pytest` all green in CI; config loads from env|CI run link|
|1 → 2|Graph test with the fake model cites the mock chunk ID; hitting a budget returns `BUDGET\_EXHAUSTED`|Test output|
|2 → 3|Ingesting the synthetic set twice gives identical chunk keys and record counts; `validate\_post\_upsert` passes; a parser is chosen for each format|Ingest report, run twice|
|3 → 4|A 1A query returns 1A; a guest never sees confidential chunks; Pinecone filter and sparse syntax confirmed against the SDK; baseline Recall@K and MRR recorded on dev|Eval output, SDK check|
|4 → 5|Each flag on and off over the same set produces numbers; abstention threshold chosen on the calibration set|Before/after table|
|5 → 7|Dev run prints metrics at document and chunk level; deterministic checks pass on dev; test set is not used until the final report|Eval output|
|7 → 8|Security suite passes in full; verifier threshold set on calibration|Suite result|

Rules for every gate:

* A gate is a passing test plus a recorded number. “Looks fine” does not count.
* A failed gate blocks the next phase. Fix it, or log it as an accepted risk with an owner.

Numeric targets (for example Recall@K ≥ TBD) are TBD until the phase 3 baseline is recorded. The owner sets them.

## Open items

* Record ID scheme (Proposed above). Confirm before phase 2.
* BM25 snapshot: confirm the document set it is fitted on. Confirm before phase 2.
* Pinecone SDK calls, filter shapes and limits. Verify before phase 3.
* Where chunk text is stored, given the 40 KB metadata limit. Decide before phase 3.
* Parser library per format. Pick in phase 2.
* Deprecation job: a retention step, off by default, until historical-query needs are settled.
* Corpus: we set this up ourselves. Format stress set (PDF books and papers, local only, not shared) plus a synthetic policy set with tenants, sensitivity levels and two versions of some documents. Decided.
* TBD: ingestion pipeline security. Revisit after phase 3.
* TBD: versioning and chunking diff (delta). Revisit after phase 3.

* Citations are scoped to ToolMessages produced in the current graph invocation, so prior-turn retrieval cannot support later-turn answers. A tool batch containing one error returns `TOOL_ERROR` for the whole batch; successful siblings are not used to answer. A successful tool result that is not a valid JSON list of `Chunk` records also returns `TOOL_ERROR`. The Phase 1 gate proves retrieval and citation presence; it does not verify that the model used every retrieved fact, because independent verification is Phase 7.

