"""Embedding helpers backed by sentence-transformers.

This module exposes a LangChain-compatible embeddings implementation that uses
the real sentence-transformers model configured in settings.
"""

from __future__ import annotations

from functools import lru_cache
import re

from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

from app.core.config import settings


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
CAMEL_RE = re.compile(r"(?<!^)(?=[A-Z])")


def _normalize_text(text: str) -> str:
	return text.replace("\r\n", "\n").replace("\r", "\n")


def _split_identifier(token: str) -> list[str]:
	pieces = token.replace("_", " ").split()
	expanded: list[str] = []
	for piece in pieces:
		expanded.extend(part for part in CAMEL_RE.split(piece) if part)
	return expanded or [token]


def tokenize(text: str) -> list[str]:
	tokens: list[str] = []
	for raw_token in TOKEN_RE.findall(_normalize_text(text).lower()):
		tokens.extend(part.lower() for part in _split_identifier(raw_token) if part)
	return tokens



class SentenceTransformersEmbeddings(Embeddings):
	"""LangChain-compatible wrapper around a sentence-transformers model."""

	def __init__(self, model_name: str) -> None:
		self.model_name = model_name
		self.model = SentenceTransformer(model_name)
		dimension_getter = getattr(self.model, "get_embedding_dimension", None)
		if dimension_getter is None:
			dimension_getter = self.model.get_sentence_embedding_dimension
		self._dimension = int(dimension_getter())

	def embed_documents(self, texts: list[str]) -> list[list[float]]:
		vectors = self.model.encode(texts, normalize_embeddings=True)
		return [list(map(float, vector)) for vector in vectors]

	def embed_query(self, text: str) -> list[float]:
		vector = self.model.encode([text], normalize_embeddings=True)[0]
		return list(map(float, vector))

	@property
	def dimension(self) -> int:
		return self._dimension


class EmbeddingService(SentenceTransformersEmbeddings):
	"""Configured embedding service returned by the application factory."""

	def __init__(self, model_name: str) -> None:
		super().__init__(model_name=model_name)


@lru_cache(maxsize=1)
def get_embedder() -> EmbeddingService:
	"""Return the configured embedding service."""

	if settings.embedding_provider != "sentence-transformers":
		raise NotImplementedError("Only sentence-transformers embeddings are wired in this workspace")
	return EmbeddingService(model_name=settings.embedding_model)


def refresh_embedder() -> EmbeddingService:
	get_embedder.cache_clear()
	return get_embedder()


__all__ = [
	"EmbeddingService",
	"get_embedder",
	"refresh_embedder",
	"tokenize",
	"SentenceTransformersEmbeddings",
]
