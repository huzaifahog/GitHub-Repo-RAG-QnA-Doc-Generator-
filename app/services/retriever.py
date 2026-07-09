"""Similarity search and retrieval over indexed repository chunks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol
import uuid

from app.core.config import settings
from app.core.chroma_client import get_repo_chunks_collection
from app.models.schemas import ChunkDocument, ChunkMetadata, ChunkType, QueryRequest, QueryResponse, RetrievedChunk, SourceLocation
from app.services.embedder import get_embedder


class VectorStoreBackend(Protocol):
	def upsert(self, chunks: list[ChunkDocument], embeddings: list[list[float]]) -> list[str]:
		...

	def query(
		self,
		embedding: list[float],
		*,
		top_k: int,
		file_path: str | None = None,
		language: str | None = None,
		symbol_name: str | None = None,
		chunk_type: ChunkType | None = None,
	) -> list[RetrievedChunk]:
		...


def _metadata_to_dict(metadata: ChunkMetadata) -> dict[str, Any]:
	payload = metadata.model_dump()
	payload["chunk_type"] = metadata.chunk_type.value if isinstance(metadata.chunk_type, ChunkType) else str(metadata.chunk_type)
	return payload


def _chunk_id_for(document: ChunkDocument) -> str:
	metadata = document.metadata
	chunk_id = metadata.chunk_id or document.chunk_id
	if chunk_id:
		return chunk_id
	return uuid.uuid5(
		uuid.NAMESPACE_URL,
		f"{metadata.file_path}:{metadata.start_line}:{metadata.end_line}:{metadata.symbol_name or ''}:{document.content}",
	).hex




class ChromaVectorStore:
	"""Thin adapter over a Chroma collection."""

	def __init__(self, collection: Any) -> None:
		self.collection = collection

	def upsert(self, chunks: list[ChunkDocument], embeddings: list[list[float]]) -> list[str]:
		ids = [_chunk_id_for(chunk) for chunk in chunks]
		self.collection.upsert(
			ids=ids,
			documents=[chunk.content for chunk in chunks],
			metadatas=[_metadata_to_dict(chunk.metadata) for chunk in chunks],
			embeddings=embeddings,
		)
		return ids

	def query(
		self,
		embedding: list[float],
		*,
		top_k: int,
		file_path: str | None = None,
		language: str | None = None,
		symbol_name: str | None = None,
		chunk_type: ChunkType | None = None,
	) -> list[RetrievedChunk]:
		where: dict[str, Any] = {}
		if file_path is not None:
			where["file_path"] = file_path
		if language is not None:
			where["language"] = language
		if symbol_name is not None:
			where["symbol_name"] = symbol_name
		if chunk_type is not None:
			where["chunk_type"] = chunk_type.value

		query_kwargs: dict[str, Any] = {
			"query_embeddings": [embedding],
			"n_results": top_k,
			"include": ["documents", "metadatas", "distances"],
		}
		if where:
			query_kwargs["where"] = where
		result = self.collection.query(**query_kwargs)
		documents = result.get("documents", [[]])[0]
		metadatas = result.get("metadatas", [[]])[0]
		distances = result.get("distances", [[]])[0]
		ids = result.get("ids", [[]])[0]

		retrieved: list[RetrievedChunk] = []
		for document, metadata, distance, chunk_id in zip(documents, metadatas, distances, ids, strict=False):
			chunk_metadata = ChunkMetadata.model_validate(metadata)
			if chunk_type is not None and chunk_metadata.chunk_type != chunk_type:
				continue
			score = 1.0 - float(distance or 0.0)
			retrieved.append(
				RetrievedChunk(
					content=str(document),
					metadata=chunk_metadata,
					score=score,
					chunk_id=str(chunk_id),
				)
			)
		return retrieved


def _build_store() -> VectorStoreBackend:
	collection = get_repo_chunks_collection()
	return ChromaVectorStore(collection)


@dataclass(slots=True)
class RepositoryRetriever:
	embedder: Any = field(default_factory=get_embedder)
	store: VectorStoreBackend = field(default_factory=_build_store)

	def index_chunks(self, chunks: list[ChunkDocument]) -> list[str]:
		if not chunks:
			return []
		embeddings = self.embedder.embed_documents([chunk.content for chunk in chunks])
		return self.store.upsert(chunks, embeddings)

	def search(
		self,
		query: QueryRequest | str,
		*,
		top_k: int | None = None,
		file_path: str | None = None,
		language: str | None = None,
		symbol_name: str | None = None,
		chunk_type: ChunkType | None = None,
	) -> list[RetrievedChunk]:
		if isinstance(query, QueryRequest):
			question = query.question
			top_k = query.top_k if top_k is None else top_k
			file_path = file_path or query.file_path
			language = language or query.language
			symbol_name = symbol_name or query.symbol_name
			chunk_type = chunk_type or query.chunk_type
			if not query.include_docs and chunk_type is None:
				chunk_type = ChunkType.CODE
		else:
			question = query

		embedding = self.embedder.embed_query(question)
		return self.store.query(
			embedding,
			top_k=top_k or settings.query_top_k,
			file_path=file_path,
			language=language,
			symbol_name=symbol_name,
			chunk_type=chunk_type,
		)

	def retrieve(self, query: QueryRequest | str, **filters: Any) -> list[RetrievedChunk]:
		return self.search(query, **filters)

	def build_response(self, query: QueryRequest, answer: str, retrieved_chunks: list[RetrievedChunk]) -> QueryResponse:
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
		return QueryResponse(answer=answer, sources=sources, retrieved_chunks=retrieved_chunks, question=query.question)


_RETRIEVER: RepositoryRetriever | None = None


def get_retriever() -> RepositoryRetriever:
	global _RETRIEVER
	if _RETRIEVER is None:
		_RETRIEVER = RepositoryRetriever()
	return _RETRIEVER


def refresh_retriever() -> RepositoryRetriever:
	global _RETRIEVER
	_RETRIEVER = RepositoryRetriever()
	return _RETRIEVER


__all__ = [
	"ChromaVectorStore",
	"LocalVectorStore",
	"RepositoryRetriever",
	"get_retriever",
	"refresh_retriever",
]
