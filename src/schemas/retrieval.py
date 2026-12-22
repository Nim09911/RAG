from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict

from schemas.access import Sensitivity


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    record_id: str
    chunk_id: str
    document_id: str
    section_path: list[str]
    text: str
    parent_id: str | None
    element_type: str
    sensitivity: Sensitivity
    source_format: str
    source_uri: str
    page_number: int | None
    tenant_id: str
    chunk_key: str
    content_hash: str
    parent_hash: str
    embedding_model: str
    version: str
    original_version: str
    effective_start_date: date
    effective_end_date: date | None
    status: Literal["pending", "active", "ended"]
    run_id: str


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_id: str
    version: str
    chunk_id: str
    span: str
    page_number: int | None
    section_path: list[str]
    source_uri: str
    char_start: int | None


class RetrievalTrace(BaseModel):
    model_config = ConfigDict(frozen=True)

    method: Literal["pinecone_hybrid", "rrf"]
    dense_score: float | None
    sparse_score: float | None
    reranker_score: float | None
    filters: dict[str, object]
