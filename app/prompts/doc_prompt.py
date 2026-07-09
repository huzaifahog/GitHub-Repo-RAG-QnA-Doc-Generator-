"""Prompt template for file-level documentation generation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from app.models.schemas import RetrievedChunk
from app.prompts.qna_prompt import format_citation


DOC_PROMPT_TEMPLATE = """You are writing technical documentation for a repository file.

Use only the supplied context. Produce markdown suitable for a docs/ folder.

Rules:
- Start with a title.
- Summarize the file's purpose.
- Call out important symbols, responsibilities, and data flow.
- Mention notable dependencies or side effects when present.
- Include citations inline using [file_path:start_line-end_line].
- Do not speculate beyond the context.

File:
{file_path}

Context:
{context}

Respond with markdown only.
"""


def format_document_context(chunks: Iterable[RetrievedChunk]) -> str:
	parts: list[str] = []
	for index, chunk in enumerate(chunks, start=1):
		citation = format_citation(chunk.metadata)
		symbol = chunk.metadata.symbol_name or Path(chunk.metadata.file_path).stem
		parts.append(f"Section {index}: {symbol} {citation}\n{chunk.content.strip()}")
	return "\n\n".join(parts) if parts else "No file-specific context was retrieved."


def render_doc_prompt(file_path: str, chunks: Iterable[RetrievedChunk]) -> str:
	return DOC_PROMPT_TEMPLATE.format(file_path=file_path.strip(), context=format_document_context(chunks))


__all__ = ["DOC_PROMPT_TEMPLATE", "format_document_context", "render_doc_prompt"]
