import json
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import ValidationError

from agent.utils.state import AbstentionReason, AgentState, Answer
from schemas.retrieval import Chunk, Citation


class ToolOutputError(Exception):
    """Raised when a successful tool response cannot be interpreted as chunks."""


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


def finalize(state: AgentState) -> dict[str, Answer]:
    messages = state.get("messages", [])
    initial_count = state.get("_initial_message_count", 0)
    try:
        citations = _citations(messages[initial_count:])
    except ToolOutputError:
        return {"answer": Answer(text="", abstention=AbstentionReason.TOOL_ERROR)}
    if not citations:
        return {"answer": Answer(text="", abstention=AbstentionReason.NO_EVIDENCE)}
    last = messages[-1]
    if not isinstance(last, AIMessage):
        raise TypeError("Expected an AIMessage as the final graph message")
    return {"answer": Answer(text=_text_content(last.content), citations=citations)}


def set_budget_abstention(_: AgentState) -> dict[str, Answer]:
    return {"answer": Answer(text="", abstention=AbstentionReason.BUDGET_EXHAUSTED)}


def set_tool_error(_: AgentState) -> dict[str, Answer]:
    return {"answer": Answer(text="", abstention=AbstentionReason.TOOL_ERROR)}
