"""Application settings and environment loading.

The repository is intentionally dependency-light in this workspace, so the
settings object is implemented with the standard library while still exposing
the same ergonomics expected from a settings container.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
import os


EmbeddingProvider = Literal["sentence-transformers", "openai"]
LLMProvider = Literal["anthropic", "openai"]

DEFAULT_COLLECTION_NAME = "repo_chunks"
DEFAULT_CODE_COLLECTION_NAME = "repo_code_chunks"
DEFAULT_DOC_COLLECTION_NAME = "repo_doc_chunks"


def _project_root() -> Path:
	return Path(__file__).resolve().parents[2]


def _get_env_text(name: str, default: str | None = None) -> str | None:
	value = os.getenv(name)
	if value is None or value == "":
		return default
	return value


def _get_env_int(name: str, default: int) -> int:
	value = _get_env_text(name)
	if value is None:
		return default
	try:
		return int(value)
	except ValueError as error:  # pragma: no cover - defensive validation
		raise ValueError(f"Environment variable {name} must be an integer") from error


def _get_env_bool(name: str, default: bool) -> bool:
	value = _get_env_text(name)
	if value is None:
		return default
	normalized = value.strip().lower()
	if normalized in {"1", "true", "yes", "on"}:
		return True
	if normalized in {"0", "false", "no", "off"}:
		return False
	raise ValueError(f"Environment variable {name} must be a boolean value")


def _resolve_path(path_value: str | Path | None, root: Path) -> Path:
	candidate = Path(path_value) if path_value is not None else Path.cwd()
	if not candidate.is_absolute():
		candidate = root / candidate
	return candidate.resolve()


def _normalize_optional_path(path_value: str | Path | None, root: Path) -> Path | None:
	if path_value is None or str(path_value).strip() == "":
		return None
	return _resolve_path(path_value, root)


def _validate_choice(name: str, value: str, allowed: tuple[str, ...]) -> str:
	if value not in allowed:
		allowed_values = ", ".join(allowed)
		raise ValueError(f"{name} must be one of: {allowed_values}")
	return value


@dataclass(slots=True)
class AppSettings:
	"""Runtime settings for the repository backend."""

	project_root: Path = field(default_factory=_project_root)
	chroma_persist_dir: Path = field(default_factory=lambda: Path("chroma_data"))
	repo_cache_dir: Path = field(default_factory=lambda: Path(".repo_cache"))
	generated_docs_dir: Path = field(default_factory=lambda: Path("docs"))
	embedding_provider: EmbeddingProvider = "sentence-transformers"
	embedding_model: str = "all-MiniLM-L6-v2"
	llm_provider: LLMProvider = "anthropic"
	llm_model: str = "claude-sonnet-4-6"
	anthropic_api_key: str | None = None
	openai_api_key: str | None = None
	github_token: str | None = None
	collection_name: str = DEFAULT_COLLECTION_NAME
	code_collection_name: str = DEFAULT_CODE_COLLECTION_NAME
	doc_collection_name: str = DEFAULT_DOC_COLLECTION_NAME
	query_top_k: int = 5
	max_context_chunks: int = 8
	chunk_size: int = 1200
	chunk_overlap: int = 150
	max_file_bytes: int = 1_000_000
	include_hidden_files: bool = False
	allow_binary_files: bool = False
	force_doc_generation_overwrite: bool = False

	def __post_init__(self) -> None:
		self.project_root = _resolve_path(self.project_root, self.project_root)
		self.chroma_persist_dir = _resolve_path(self.chroma_persist_dir, self.project_root)
		self.repo_cache_dir = _resolve_path(self.repo_cache_dir, self.project_root)
		self.generated_docs_dir = _resolve_path(self.generated_docs_dir, self.project_root)
		self.embedding_provider = _validate_choice(
			"embedding_provider",
			self.embedding_provider,
			("sentence-transformers", "openai"),
		)
		self.llm_provider = _validate_choice(
			"llm_provider",
			self.llm_provider,
			("anthropic", "openai"),
		)
		if self.query_top_k < 1:
			raise ValueError("query_top_k must be greater than zero")
		if self.max_context_chunks < 1:
			raise ValueError("max_context_chunks must be greater than zero")
		if self.chunk_size < 1:
			raise ValueError("chunk_size must be greater than zero")
		if self.chunk_overlap < 0:
			raise ValueError("chunk_overlap cannot be negative")
		if self.max_file_bytes < 1:
			raise ValueError("max_file_bytes must be greater than zero")

	def ensure_directories(self) -> None:
		"""Create the configured directories if they do not already exist."""

		self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
		self.repo_cache_dir.mkdir(parents=True, exist_ok=True)
		self.generated_docs_dir.mkdir(parents=True, exist_ok=True)

	def to_dict(self) -> dict[str, Any]:
		data = asdict(self)
		for key in ("project_root", "chroma_persist_dir", "repo_cache_dir", "generated_docs_dir"):
			data[key] = str(data[key])
		return data

	model_dump = to_dict


def _build_settings_from_env() -> AppSettings:
	root = _project_root()
	return AppSettings(
		project_root=root,
		chroma_persist_dir=_get_env_text("CHROMA_PERSIST_DIR", "chroma_data") or "chroma_data",
		repo_cache_dir=_get_env_text("REPO_CACHE_DIR", ".repo_cache") or ".repo_cache",
		generated_docs_dir=_get_env_text("GENERATED_DOCS_DIR", "docs") or "docs",
		embedding_provider=(
			_get_env_text("EMBEDDING_PROVIDER", "sentence-transformers") or "sentence-transformers"
		),
		embedding_model=_get_env_text("EMBEDDING_MODEL", "all-MiniLM-L6-v2") or "all-MiniLM-L6-v2",
		llm_provider=_get_env_text("LLM_PROVIDER", "anthropic") or "anthropic",
		llm_model=_get_env_text("LLM_MODEL", "claude-sonnet-4-6") or "claude-sonnet-4-6",
		anthropic_api_key=_get_env_text("ANTHROPIC_API_KEY"),
		openai_api_key=_get_env_text("OPENAI_API_KEY"),
		github_token=_get_env_text("GITHUB_TOKEN"),
		collection_name=_get_env_text("CHROMA_COLLECTION_NAME", DEFAULT_COLLECTION_NAME)
		or DEFAULT_COLLECTION_NAME,
		code_collection_name=_get_env_text("CHROMA_CODE_COLLECTION_NAME", DEFAULT_CODE_COLLECTION_NAME)
		or DEFAULT_CODE_COLLECTION_NAME,
		doc_collection_name=_get_env_text("CHROMA_DOC_COLLECTION_NAME", DEFAULT_DOC_COLLECTION_NAME)
		or DEFAULT_DOC_COLLECTION_NAME,
		query_top_k=_get_env_int("QUERY_TOP_K", 5),
		max_context_chunks=_get_env_int("MAX_CONTEXT_CHUNKS", 8),
		chunk_size=_get_env_int("CHUNK_SIZE", 1200),
		chunk_overlap=_get_env_int("CHUNK_OVERLAP", 150),
		max_file_bytes=_get_env_int("MAX_FILE_BYTES", 1_000_000),
		include_hidden_files=_get_env_bool("INCLUDE_HIDDEN_FILES", False),
		allow_binary_files=_get_env_bool("ALLOW_BINARY_FILES", False),
		force_doc_generation_overwrite=_get_env_bool("FORCE_DOC_GENERATION_OVERWRITE", False),
	)


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
	"""Return the cached settings instance."""

	settings = _build_settings_from_env()
	settings.ensure_directories()
	return settings


def refresh_settings() -> AppSettings:
	"""Clear the settings cache and rebuild the instance from the environment."""

	get_settings.cache_clear()
	return get_settings()


settings = get_settings()

