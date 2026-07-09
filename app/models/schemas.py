"""Shared data contracts for the CLI and the service layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Self
import json


class SerializableModel:
	"""Minimal Pydantic-like helper with predictable serialization."""

	def model_dump(self) -> dict[str, Any]:
		return _serialize(self)

	def to_dict(self) -> dict[str, Any]:
		return self.model_dump()

	def model_dump_json(self) -> str:
		return json.dumps(self.model_dump(), ensure_ascii=False)

	@classmethod
	def model_validate(cls, data: Any) -> Self:
		if isinstance(data, cls):
			return data
		if not isinstance(data, Mapping):
			raise TypeError(f"{cls.__name__} requires a mapping or {cls.__name__} instance")
		return cls(**dict(data))  # type: ignore[misc]

	@classmethod
	def model_validate_json(cls, payload: str) -> Self:
		return cls.model_validate(json.loads(payload))

	def copy(self, update: Mapping[str, Any] | None = None) -> Self:
		payload = self.model_dump()
		if update:
			payload.update(dict(update))
		return type(self).model_validate(payload)

	def model_copy(self, update: Mapping[str, Any] | None = None) -> Self:
		return self.copy(update=update)


def _serialize(value: Any) -> Any:
	if isinstance(value, SerializableModel):
		return {field.name: _serialize(getattr(value, field.name)) for field in fields(value)}
	if isinstance(value, Enum):
		return value.value
	if isinstance(value, Path):
		return str(value)
	if isinstance(value, dict):
		return {str(key): _serialize(item) for key, item in value.items()}
	if isinstance(value, list):
		return [_serialize(item) for item in value]
	if isinstance(value, tuple):
		return [_serialize(item) for item in value]
	if isinstance(value, set):
		return [_serialize(item) for item in sorted(value, key=str)]
	return value


def _require_text(value: Any, field_name: str) -> str:
	if value is None:
		raise ValueError(f"{field_name} is required")
	text = str(value).strip()
	if not text:
		raise ValueError(f"{field_name} cannot be empty")
	return text


def _require_int(value: Any, field_name: str, *, minimum: int | None = None) -> int:
	try:
		number = int(value)
	except (TypeError, ValueError) as error:
		raise ValueError(f"{field_name} must be an integer") from error
	if minimum is not None and number < minimum:
		raise ValueError(f"{field_name} must be greater than or equal to {minimum}")
	return number


def _optional_int(value: Any, field_name: str, *, minimum: int | None = None) -> int | None:
	if value is None:
		return None
	return _require_int(value, field_name, minimum=minimum)


def _optional_float(value: Any, field_name: str) -> float | None:
	if value is None:
		return None
	try:
		return float(value)
	except (TypeError, ValueError) as error:
		raise ValueError(f"{field_name} must be a number") from error


class ChunkType(str, Enum):
	CODE = "code"
	DOC = "doc"


@dataclass(slots=True)
class SourceLocation(SerializableModel):
	file_path: str
	start_line: int
	end_line: int

	def __post_init__(self) -> None:
		self.file_path = _require_text(self.file_path, "file_path")
		self.start_line = _require_int(self.start_line, "start_line", minimum=1)
		self.end_line = _require_int(self.end_line, "end_line", minimum=self.start_line)


@dataclass(slots=True)
class ChunkMetadata(SourceLocation):
	symbol_name: str | None = None
	chunk_type: ChunkType = ChunkType.CODE
	language: str | None = None
	repository_url: str | None = None
	chunk_id: str | None = None

	def __post_init__(self) -> None:
		super().__post_init__()
		if self.symbol_name is not None:
			self.symbol_name = _require_text(self.symbol_name, "symbol_name")
		if not isinstance(self.chunk_type, ChunkType):
			self.chunk_type = ChunkType(str(self.chunk_type))
		if self.language is not None:
			self.language = _require_text(self.language, "language")
		if self.repository_url is not None:
			self.repository_url = _require_text(self.repository_url, "repository_url")
		if self.chunk_id is not None:
			self.chunk_id = _require_text(self.chunk_id, "chunk_id")


@dataclass(slots=True)
class ChunkDocument(SerializableModel):
	content: str
	metadata: ChunkMetadata
	chunk_id: str | None = None
	score: float | None = None

	def __post_init__(self) -> None:
		self.content = _require_text(self.content, "content")
		if not isinstance(self.metadata, ChunkMetadata):
			self.metadata = ChunkMetadata.model_validate(self.metadata)
		if self.chunk_id is not None:
			self.chunk_id = _require_text(self.chunk_id, "chunk_id")
		self.score = _optional_float(self.score, "score")


@dataclass(slots=True)
class QueryRequest(SerializableModel):
	question: str
	top_k: int = 5
	file_path: str | None = None
	language: str | None = None
	symbol_name: str | None = None
	chunk_type: ChunkType | None = None
	collection_name: str | None = None
	include_docs: bool = True

	def __post_init__(self) -> None:
		self.question = _require_text(self.question, "question")
		self.top_k = _require_int(self.top_k, "top_k", minimum=1)
		if self.file_path is not None:
			self.file_path = _require_text(self.file_path, "file_path")
		if self.language is not None:
			self.language = _require_text(self.language, "language")
		if self.symbol_name is not None:
			self.symbol_name = _require_text(self.symbol_name, "symbol_name")
		if self.chunk_type is not None and not isinstance(self.chunk_type, ChunkType):
			self.chunk_type = ChunkType(str(self.chunk_type))
		if self.collection_name is not None:
			self.collection_name = _require_text(self.collection_name, "collection_name")


@dataclass(slots=True)
class RetrievedChunk(SerializableModel):
	content: str
	metadata: ChunkMetadata
	score: float | None = None
	chunk_id: str | None = None

	def __post_init__(self) -> None:
		self.content = _require_text(self.content, "content")
		if not isinstance(self.metadata, ChunkMetadata):
			self.metadata = ChunkMetadata.model_validate(self.metadata)
		self.score = _optional_float(self.score, "score")
		if self.chunk_id is not None:
			self.chunk_id = _require_text(self.chunk_id, "chunk_id")


@dataclass(slots=True)
class QueryResponse(SerializableModel):
	answer: str
	sources: list[SourceLocation] = field(default_factory=list)
	retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
	question: str | None = None

	def __post_init__(self) -> None:
		self.answer = _require_text(self.answer, "answer")
		self.sources = [
			source if isinstance(source, SourceLocation) else SourceLocation.model_validate(source)
			for source in self.sources
		]
		self.retrieved_chunks = [
			chunk if isinstance(chunk, RetrievedChunk) else RetrievedChunk.model_validate(chunk)
			for chunk in self.retrieved_chunks
		]
		if self.question is not None:
			self.question = _require_text(self.question, "question")


@dataclass(slots=True)
class IngestRequest(SerializableModel):
	source: str
	collection_name: str | None = None
	force: bool = False
	branch: str | None = None
	include_hidden_files: bool = False
	allow_binary_files: bool = False
	max_files: int | None = None

	def __post_init__(self) -> None:
		self.source = _require_text(self.source, "source")
		if self.collection_name is not None:
			self.collection_name = _require_text(self.collection_name, "collection_name")
		if self.branch is not None:
			self.branch = _require_text(self.branch, "branch")
		self.max_files = _optional_int(self.max_files, "max_files", minimum=1)


@dataclass(slots=True)
class IngestResult(SerializableModel):
	source: str
	repository_path: str
	files_scanned: int
	files_indexed: int
	chunks_created: int
	chunks_upserted: int
	skipped_files: list[str] = field(default_factory=list)
	warnings: list[str] = field(default_factory=list)
	collection_name: str | None = None

	def __post_init__(self) -> None:
		self.source = _require_text(self.source, "source")
		self.repository_path = _require_text(self.repository_path, "repository_path")
		self.files_scanned = _require_int(self.files_scanned, "files_scanned", minimum=0)
		self.files_indexed = _require_int(self.files_indexed, "files_indexed", minimum=0)
		self.chunks_created = _require_int(self.chunks_created, "chunks_created", minimum=0)
		self.chunks_upserted = _require_int(self.chunks_upserted, "chunks_upserted", minimum=0)
		self.skipped_files = [str(item) for item in self.skipped_files]
		self.warnings = [str(item) for item in self.warnings]
		if self.collection_name is not None:
			self.collection_name = _require_text(self.collection_name, "collection_name")


@dataclass(slots=True)
class DocumentGenerationRequest(SerializableModel):
	file_path: str
	collection_name: str | None = None
	output_path: str | None = None
	overwrite: bool = False

	def __post_init__(self) -> None:
		self.file_path = _require_text(self.file_path, "file_path")
		if self.collection_name is not None:
			self.collection_name = _require_text(self.collection_name, "collection_name")
		if self.output_path is not None:
			self.output_path = _require_text(self.output_path, "output_path")


@dataclass(slots=True)
class DocumentGenerationResult(SerializableModel):
	file_path: str
	output_path: str | None
	document: str
	sources: list[SourceLocation] = field(default_factory=list)
	title: str | None = None

	def __post_init__(self) -> None:
		self.file_path = _require_text(self.file_path, "file_path")
		if self.output_path is not None:
			self.output_path = _require_text(self.output_path, "output_path")
		self.document = _require_text(self.document, "document")
		self.sources = [
			source if isinstance(source, SourceLocation) else SourceLocation.model_validate(source)
			for source in self.sources
		]
		if self.title is not None:
			self.title = _require_text(self.title, "title")


@dataclass(slots=True)
class RepositoryFileInfo(SerializableModel):
	file_path: str
	extension: str | None = None
	language: str | None = None
	is_binary: bool = False
	size_bytes: int = 0
	line_count: int | None = None
	chunk_count: int = 0
	skipped_reason: str | None = None

	def __post_init__(self) -> None:
		self.file_path = _require_text(self.file_path, "file_path")
		if self.extension is not None:
			self.extension = _require_text(self.extension, "extension")
		if self.language is not None:
			self.language = _require_text(self.language, "language")
		self.size_bytes = _require_int(self.size_bytes, "size_bytes", minimum=0)
		self.line_count = _optional_int(self.line_count, "line_count", minimum=0)
		self.chunk_count = _require_int(self.chunk_count, "chunk_count", minimum=0)
		if self.skipped_reason is not None:
			self.skipped_reason = _require_text(self.skipped_reason, "skipped_reason")


@dataclass(slots=True)
class RepositoryFileRecord(SerializableModel):
	file_path: str
	relative_path: str
	content: str
	info: RepositoryFileInfo

	def __post_init__(self) -> None:
		self.file_path = _require_text(self.file_path, "file_path")
		self.relative_path = _require_text(self.relative_path, "relative_path")
		self.content = _require_text(self.content, "content")
		if not isinstance(self.info, RepositoryFileInfo):
			self.info = RepositoryFileInfo.model_validate(self.info)


@dataclass(slots=True)
class RepositoryLoadResult(SerializableModel):
	repository_path: str
	files: list[RepositoryFileRecord] = field(default_factory=list)
	skipped_files: list[RepositoryFileInfo] = field(default_factory=list)

	def __post_init__(self) -> None:
		self.repository_path = _require_text(self.repository_path, "repository_path")
		self.files = [
			file_record if isinstance(file_record, RepositoryFileRecord) else RepositoryFileRecord.model_validate(file_record)
			for file_record in self.files
		]
		self.skipped_files = [
			skipped if isinstance(skipped, RepositoryFileInfo) else RepositoryFileInfo.model_validate(skipped)
			for skipped in self.skipped_files
		]


@dataclass(slots=True)
class ChunkWriteResult(SerializableModel):
	collection_name: str
	chunk_ids: list[str]
	chunks: list[ChunkDocument]

	def __post_init__(self) -> None:
		self.collection_name = _require_text(self.collection_name, "collection_name")
		self.chunk_ids = [_require_text(chunk_id, "chunk_id") for chunk_id in self.chunk_ids]
		self.chunks = [chunk if isinstance(chunk, ChunkDocument) else ChunkDocument.model_validate(chunk) for chunk in self.chunks]


__all__ = [
	"ChunkDocument",
	"ChunkMetadata",
	"ChunkType",
	"ChunkWriteResult",
	"DocumentGenerationRequest",
	"DocumentGenerationResult",
	"IngestRequest",
	"IngestResult",
	"QueryRequest",
	"QueryResponse",
	"RepositoryFileInfo",
	"RepositoryFileRecord",
	"RepositoryLoadResult",
	"RetrievedChunk",
	"SerializableModel",
	"SourceLocation",
]
