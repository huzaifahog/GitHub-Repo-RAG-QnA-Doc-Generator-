"""Prompt template for grounded repository QnA."""

from __future__ import annotations

from typing import Iterable

from app.models.schemas import RetrievedChunk, SourceLocation


QNA_PROMPT_TEMPLATE = """You are a precise repository assistant.

Answer the user's question using only the provided repository context.
If the context is insufficient, say so explicitly.

Rules:
- Keep the answer grounded in the retrieved chunks.
- Include inline citations in the form [file_path:start_line-end_line].
- Do not invent files, line numbers, or symbols.
- Prefer concise, technical language.

Question:
{question}

Repository Context:
{context}

Respond with plain text only.
"""


def format_citation(source: SourceLocation) -> str:
	return f"[{source.file_path}:{source.start_line}-{source.end_line}]"


def format_retrieved_chunks(chunks: Iterable[RetrievedChunk]) -> str:
	parts: list[str] = []
	for index, chunk in enumerate(chunks, start=1):
		citation = format_citation(chunk.metadata)
		header = chunk.metadata.symbol_name or chunk.metadata.file_path
		parts.append(f"Chunk {index}: {header} {citation}\n{chunk.content.strip()}")
	return "\n\n".join(parts) if parts else "No repository context was retrieved."


def render_qna_prompt(question: str, chunks: Iterable[RetrievedChunk]) -> str:
	return QNA_PROMPT_TEMPLATE.format(question=question.strip(), context=format_retrieved_chunks(chunks))


__all__ = ["QNA_PROMPT_TEMPLATE", "format_citation", "format_retrieved_chunks", "render_qna_prompt"]
