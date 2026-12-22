# Agentic RAG: Implementation plan

Dec 19, 2026 · @Nimit jain

Build in eight phases. Each phase runs end to end and has exit checks before the next starts. Language is Python. Phase 0 sets up the repo. Phase 1 gets the agent loop working with a fake retrieval tool. Phases 2 and 3 replace the fake with real ingestion and retrieval. Phases 4 to 8 add accuracy features, evals, versioning and improvements.

## Phase 0: Repo setup

Goal: an empty project that installs, lints, tests and loads config.

* Layout: `src/ragagent/` package, `tests/`, `evals/`, `scripts/`.
* Tooling: uv, ruff, mypy, pytest.
* Config: pydantic-settings reads API keys and Pinecone index name from env.
* CI: run lint and tests on every push.

Exit: `uv run pytest` and `uv run ruff check` pass; config loads from `.env.example`.

## Phase 1: Agent loop with mock RAG tool

Goal: a ReAct loop that calls a retrieval tool and answers with citations.

* Build the loop with LangGraph’s ReAct pattern and a chat model.
* One tool, `search\_policies(query)`, returns fixed synthetic chunks with fake IDs.
* The answer must cite chunk IDs. Add a simple iteration cap of 5.
* Tests use a fake chat model, so no API calls.

Exit: a scripted question triggers the tool, and the answer cites the mock chunk ID.

## Phase 2: Ingestion pipeline (no versioning)

Goal: load synthetic documents into Pinecone with dense and sparse vectors.

* Parse: native parser per format where one exists. Otherwise convert to Markdown.
* Chunk: split by headings (document-based). Use recursive splitting when there are no headings.
* Record metadata: `document\_id`, `section`, `sensitivity`, `source\_format`, `chunk\_id`.
* Embed with `gemini-embedding-001` at 3072 dimensions. Check input length before embedding.
* Fit BM25 on the synthetic set and save the statistics file.
* Upsert to one Pinecone hybrid index. Retry on 429 with backoff.
* Validate after each run: chunk count, every chunk has an embedding, indexed count matches the local count.

Exit: the synthetic set ingests twice with the same result, and validation passes.

## Phase 3: Hybrid retrieval tool

Goal: replace the mock tool with real retrieval.

* Query dense and sparse vectors with alpha 0.5 and per-query min-max normalization.
* Filter by allowed sensitivity levels from the caller’s role.
* Rerank the top results with `bge-reranker-v2-m3`.
* Identity comes from authentication and is passed into the tool, not through the agent’s config.
* Return chunk IDs, scores and spans.

Exit: an exact identifier query (“1A”) returns the 1A document. A guest cannot see an internal chunk.

## Phase 4: Accuracy options

Goal: add retrieval features, each behind a config flag so it can be measured.

* Query rewriting, used only for ambiguous queries.
* Parent-child: return the matched child with neighbouring spans from the parent, within a 7,500-token budget.
* Reranker threshold 0.8 to start. Abstain if no result clears it.
* Reciprocal Rank Fusion as an alternative to weighted fusion.
* Separate budgets for retrieval attempts, tool calls, LLM calls, tokens and time.

Exit: each flag runs on the same questions and its effect is recorded.

## Phase 5: Basic evals

Goal: a repeatable score for retrieval and answers.

* Golden set of 50 synthetic cases, split into development, calibration and held-out test sets.
* Retrieval metrics: Recall@K, MRR, nDCG@K.
* Deterministic answer checks: citation exists, quoted span exists in the source, numbers and dates match.
* Abstention and out-of-scope cases.

Exit: one command prints the metrics for the development set. The held-out set is not used for tuning.

## Phase 6: Delta chunking and versioning

Goal: update documents without re-embedding unchanged chunks.

* Add `chunk\_key`, `version`, `original\_version`, `effective\_start\_date` and `effective\_end\_date`.
* Tiered diff: parents by `parent\_hash`, then children by `chunk\_key` inside changed parents.
* Redis holds the manifest only during a run, with persistence on.
* Failed ingestion retries up to 5 times with backoff. A cleanup script, run by hand, removes partial new-version chunks.
* Cutover order: write new chunks first, then end old ones.
* Cache: invalidate on version change, and expire after 30 days.
* Deprecation run: delete old chunks from Pinecone and update the statistics file.

Exit: changing one paragraph re-embeds only its chunk. Point-in-time queries return the version valid on that date. A failed run leaves the old version active.

## Phase 7: Advanced evals

Goal: security, version and failure-analysis tests.

* Security: cross-tenant request, guest asks for confidential, prompt injection, hidden instructions in a document, cached confidential answer requested by a guest.
* Version pairs and point-in-time questions.
* Failure tags for each miss: exact identifier, sparse, dense, filter, reranking, wrong version, compression.
* Independent LLM verifier, with its threshold calibrated on the calibration set.
* Tracing with LangSmith.

Exit: all security tests pass. Each failed retrieval has a tag.

## Phase 8: Improvements

Goal: measured changes only.

* Compare weighted fusion with RRF on the golden set and keep the better one.
* HyDE stays optional. Run it only on queries that need it.
* Review cost per query from the budget logs.
* Revisit production concerns: atomic cutover, Pinecone limits and plan, and a relational store if needed.

Exit: each change has before and after numbers on the held-out set.

