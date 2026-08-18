"""Answer and documentation synthesis over retrieved repository chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from anthropic import Anthropic

from app.core.config import settings
from app.models.schemas import DocumentGenerationRequest, DocumentGenerationResult, QueryRequest, QueryResponse, RetrievedChunk, SourceLocation
from app.prompts.doc_prompt import render_doc_prompt
from app.prompts.qna_prompt import render_qna_prompt
from app.services.retriever import RepositoryRetriever, get_retriever


class GenerationBackend(Protocol):
	def answer_question(self, prompt: str, question: str, chunks: list[RetrievedChunk]) -> str:
		...

	def generate_document(self, prompt: str, file_path: str, chunks: list[RetrievedChunk]) -> str:
		...


class LocalFallbackBackend:
	def answer_question(self, prompt: str, question: str, chunks: list[RetrievedChunk]) -> str:
		if not chunks:
			return "I could not find enough repository context to answer that question reliably."
		terms = [term.lower() for term in re.findall(r"[A-Za-z0-9_]+", question) if term.strip()]
		scored = []
		for chunk in chunks:
			text = (chunk.content + " " + (chunk.metadata.symbol_name or "")).lower()
			score = sum(1 for term in terms if term in text)
			scored.append((score, chunk))
		scored.sort(key=lambda item: item[0], reverse=True)
		selected = [chunk for _, chunk in scored[: min(3, len(scored))]]
		parts = []
		for chunk in selected:
			location = f"{chunk.metadata.file_path}:{chunk.metadata.start_line}-{chunk.metadata.end_line}"
			parts.append(f"{chunk.metadata.symbol_name or Path(chunk.metadata.file_path).stem} ({location})\n{chunk.content.strip()}")
		return "Based on the indexed repository context, the most relevant evidence is:\n\n" + "\n\n".join(parts)

	def generate_document(self, prompt: str, file_path: str, chunks: list[RetrievedChunk]) -> str:
		file_name = Path(file_path).name or file_path
		if not chunks:
			return f"# {file_name}\n\nNo repository context was available for this file."
		content = "\n\n".join(chunk.content.strip() for chunk in chunks if chunk.content.strip())
		header = f"# {file_name}\n\n"
		summary = "This file is documented from the repository context currently indexed in the local vector store.\n\n"
		return header + summary + content[:6000].strip() + "\n"


def _build_backend() -> GenerationBackend:
	if settings.llm_provider == "anthropic" and settings.anthropic_api_key:
		class AnthropicBackend:
			def __init__(self, model: str) -> None:
				self.client = Anthropic(api_key=settings.anthropic_api_key)
				self.model = model

			def _extract_text(self, message: Any) -> str:
				parts: list[str] = []
				for block in getattr(message, "content", []) or []:
					text = getattr(block, "text", None)
					if text:
						parts.append(str(text))
				return "".join(parts).strip()

			def answer_question(self, prompt: str, question: str, chunks: list[RetrievedChunk]) -> str:
				message = self.client.messages.create(
					model=self.model,
					max_tokens=1024,
					messages=[{"role": "user", "content": prompt}],
				)
				return self._extract_text(message)

			def generate_document(self, prompt: str, file_path: str, chunks: list[RetrievedChunk]) -> str:
				message = self.client.messages.create(
					model=self.model,
					max_tokens=2048,
					messages=[{"role": "user", "content": prompt}],
				)
				return self._extract_text(message)

		return AnthropicBackend(settings.llm_model)
	return LocalFallbackBackend()


@dataclass(slots=True)
class GeneratorService:
	retriever: RepositoryRetriever = field(default_factory=get_retriever)
	backend: GenerationBackend = field(default_factory=_build_backend)

	def answer_question(self, request: QueryRequest | str) -> QueryResponse:
		query = request if isinstance(request, QueryRequest) else QueryRequest(question=request)
		retrieved_chunks = self.retriever.search(query)
		prompt = render_qna_prompt(query.question, retrieved_chunks)
		answer = self.backend.answer_question(prompt, query.question, retrieved_chunks)
		return self.retriever.build_response(query, answer, retrieved_chunks)

	def generate_document(self, request: DocumentGenerationRequest | str) -> DocumentGenerationResult:
		doc_request = request if isinstance(request, DocumentGenerationRequest) else DocumentGenerationRequest(file_path=request)
		file_path = doc_request.file_path
		file_query = QueryRequest(
			question=Path(file_path).stem or file_path,
			file_path=file_path,
			top_k=settings.max_context_chunks,
			include_docs=True,
		)
		retrieved_chunks = self.retriever.search(file_query)
		prompt = render_doc_prompt(file_path, retrieved_chunks)
		document = self.backend.generate_document(prompt, file_path, retrieved_chunks)

		output_path = doc_request.output_path or _default_output_path(file_path)
		output_file = Path(output_path)
		output_file.parent.mkdir(parents=True, exist_ok=True)
		if output_file.exists() and not (doc_request.overwrite or settings.force_doc_generation_overwrite):
			raise FileExistsError(f"Documentation file already exists: {output_file}")
		output_file.write_text(document, encoding="utf-8")

		sources: list[SourceLocation] = []
		seen: set[tuple[str, int, int]] = set()
		for chunk in retrieved_chunks:
			location = SourceLocation(
				file_path=chunk.metadata.file_path,
				start_line=chunk.metadata.start_line,
				end_line=chunk.metadata.end_line,
			)
			key = (location.file_path, location.start_line, location.end_line)
			if key in seen:
				continue
			seen.add(key)
			sources.append(location)

		return DocumentGenerationResult(
			file_path=file_path,
			output_path=str(output_file),
			document=document,
			sources=sources,
			title=Path(file_path).stem,
		)


def _default_output_path(file_path: str) -> Path:
	source_path = Path(file_path)
	if source_path.is_absolute():
		source_path = Path(source_path.name)
	relative_path = source_path.with_suffix(".md")
	return settings.generated_docs_dir / relative_path


_GENERATOR: GeneratorService | None = None


def get_generator() -> GeneratorService:
	global _GENERATOR
	if _GENERATOR is None:
		_GENERATOR = GeneratorService()
	return _GENERATOR


def refresh_generator() -> GeneratorService:
	global _GENERATOR
	_GENERATOR = GeneratorService()
	return _GENERATOR


__all__ = ["GeneratorService", "get_generator", "refresh_generator"]
