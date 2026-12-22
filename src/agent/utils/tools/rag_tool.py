from datetime import date
from typing import Any

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from agent.utils.context import RunContext
from agent.utils.state import AgentState
from schemas.access import Sensitivity, UserContext
from schemas.retrieval import Chunk

FIXTURE_CHUNKS = [
    Chunk(
        record_id="fixture-record-1a",
        chunk_id="fixture-chunk-1A",
        document_id="policy-1A",
        section_path=["Leave Policy", "Annual Leave"],
        text="Employees receive 22 days of annual leave.",
        parent_id=None,
        element_type="text",
        sensitivity=Sensitivity.INTERNAL,
        source_format="markdown",
        source_uri="fixture://policy-1A.md",
        page_number=1,
        tenant_id="fixture-tenant",
        chunk_key="fixture-chunk-key-1A",
        content_hash="fixture-content-hash-1A",
        parent_hash="fixture-parent-hash-1A",
        embedding_model="fixture",
        version="v1",
        original_version="v1",
        effective_start_date=date(2026, 1, 1),
        effective_end_date=None,
        status="active",
        run_id="fixture-run",
    )
]


def search_policies_mock(query: str, user: UserContext) -> list[Chunk]:
    del query, user
    return FIXTURE_CHUNKS


@tool("search_policies", description="Search policy documents.")
def search_policies_mock_tool(
    query: str, runtime: ToolRuntime[RunContext, AgentState]
) -> list[dict[str, Any]]:
    chunks = search_policies_mock(query, runtime.context.user)
    return [chunk.model_dump(mode="json") for chunk in chunks]
