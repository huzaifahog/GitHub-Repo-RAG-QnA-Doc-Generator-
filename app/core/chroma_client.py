"""Singleton accessors for the local ChromaDB client.

The environment currently does not ship with ChromaDB installed, so the module
imports it lazily and raises a clear runtime error only when a Chroma-backed
operation is actually requested.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any

from app.core.config import settings

try:  # pragma: no cover - optional dependency guard
	import chromadb
except ImportError:  # pragma: no cover - dependency is optional in this workspace
	chromadb = None  # type: ignore[assignment]


DEFAULT_COLLECTION_METADATA: dict[str, str] = {"hnsw:space": "cosine"}

_client_lock = Lock()
_client: Any | None = None
_collections: dict[str, Any] = {}


class ChromaDependencyError(RuntimeError):
	"""Raised when ChromaDB is requested but not installed."""


@dataclass(frozen=True, slots=True)
class CollectionSpec:
	"""Named Chroma collection metadata."""

	name: str
	metadata: dict[str, str] | None = None


REPO_CHUNKS_COLLECTION = CollectionSpec(settings.collection_name, DEFAULT_COLLECTION_METADATA)
CODE_CHUNKS_COLLECTION = CollectionSpec(settings.code_collection_name, DEFAULT_COLLECTION_METADATA)
DOC_CHUNKS_COLLECTION = CollectionSpec(settings.doc_collection_name, DEFAULT_COLLECTION_METADATA)


def _require_chromadb() -> None:
	if chromadb is None:
		raise ChromaDependencyError(
			"chromadb is not installed in this workspace. Install it before indexing or querying."
		)


def get_persistent_client() -> Any:
	"""Return the shared persistent ChromaDB client."""

	global _client
	_require_chromadb()
	if _client is not None:
		return _client
	with _client_lock:
		if _client is None:
			settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
			_client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
	return _client


def get_collection(name: str, metadata: dict[str, str] | None = None) -> Any:
	"""Return a cached collection by name, creating it on demand."""

	if name in _collections:
		return _collections[name]
	client = get_persistent_client()
	collection = client.get_or_create_collection(
		name=name,
		metadata=metadata or DEFAULT_COLLECTION_METADATA,
	)
	_collections[name] = collection
	return collection


def get_repo_chunks_collection() -> Any:
	return get_collection(REPO_CHUNKS_COLLECTION.name, REPO_CHUNKS_COLLECTION.metadata)


def get_code_chunks_collection() -> Any:
	return get_collection(CODE_CHUNKS_COLLECTION.name, CODE_CHUNKS_COLLECTION.metadata)


def get_doc_chunks_collection() -> Any:
	return get_collection(DOC_CHUNKS_COLLECTION.name, DOC_CHUNKS_COLLECTION.metadata)


def clear_collection_cache() -> None:
	"""Drop cached collection handles without deleting any persisted data."""

	_collections.clear()


def reset_client() -> None:
	"""Reset the singleton client and cached collection handles."""

	global _client
	with _client_lock:
		_client = None
		_collections.clear()

