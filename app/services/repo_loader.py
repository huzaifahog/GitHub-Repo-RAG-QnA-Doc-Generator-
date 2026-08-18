"""Repository discovery, cloning, and text loading utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from shutil import which
from subprocess import CalledProcessError, run
from typing import Iterator
from urllib.parse import urlparse
import re
import shutil

from app.core.config import settings
from app.models.schemas import RepositoryFileInfo, RepositoryFileRecord, RepositoryLoadResult


REMOTE_SOURCE_RE = re.compile(r"^(?:https?://|ssh://|git@|git://)", re.IGNORECASE)
DEFAULT_SKIP_DIRS = {
	".git",
	".hg",
	".svn",
	"__pycache__",
	".mypy_cache",
	".pytest_cache",
	".ruff_cache",
	".venv",
	"venv",
	"node_modules",
	"build",
	"dist",
	".idea",
	".vscode",
	".repo_cache",
	"chroma_data",
	"docs",
}


@dataclass(frozen=True, slots=True)
class RepositoryResolution:
	source: str
	path: Path
	cloned: bool = False


def is_remote_source(source: str) -> bool:
	return bool(REMOTE_SOURCE_RE.match(source.strip()))


def _slug_from_source(source: str) -> str:
	parsed = urlparse(source)
	candidate = parsed.path if parsed.scheme else source
	candidate = candidate.rstrip("/").replace("\\", "/")
	slug = Path(candidate).name or "repository"
	if slug.endswith(".git"):
		slug = slug[:-4]
	return slug or "repository"


def _clone_url_with_token(source: str, token: str | None) -> str:
	if not token:
		return source
	parsed = urlparse(source)
	if parsed.scheme not in {"http", "https"} or not parsed.netloc:
		return source
	if "@" in parsed.netloc:
		return source
	auth_prefix = f"{token}@"
	netloc = auth_prefix + parsed.netloc
	return parsed._replace(netloc=netloc).geturl()


def clone_repository(
	source: str,
	destination: Path | None = None,
	*,
	branch: str | None = None,
	token: str | None = None,
) -> Path:
	"""Clone a repository into the local cache and return the checkout path."""

	if which("git") is None:
		raise RuntimeError("git is required to clone remote repositories")
	settings.repo_cache_dir.mkdir(parents=True, exist_ok=True)
	clone_root = destination or settings.repo_cache_dir / _slug_from_source(source)
	clone_root.parent.mkdir(parents=True, exist_ok=True)
	if clone_root.exists() and any(clone_root.iterdir()):
		return clone_root.resolve()

	clone_url = _clone_url_with_token(source, token or settings.github_token)
	command = ["git", "clone", "--depth", "1"]
	if branch:
		command.extend(["--branch", branch])
	command.extend([clone_url, str(clone_root)])
	result = run(command, capture_output=True, text=True)
	if result.returncode != 0:
		raise CalledProcessError(result.returncode, command, output=result.stdout, stderr=result.stderr)
	return clone_root.resolve()


def resolve_repository_source(
	source: str | Path,
	*,
	branch: str | None = None,
	token: str | None = None,
	clone_destination: Path | None = None,
) -> RepositoryResolution:
	source_text = str(source).strip()
	if is_remote_source(source_text):
		cloned_path = clone_repository(source_text, destination=clone_destination, branch=branch, token=token)
		return RepositoryResolution(source=source_text, path=cloned_path, cloned=True)

	path = Path(source_text).expanduser().resolve()
	if not path.exists():
		raise FileNotFoundError(f"Repository path does not exist: {path}")
	if not path.is_dir():
		raise NotADirectoryError(f"Repository path is not a directory: {path}")
	return RepositoryResolution(source=source_text, path=path, cloned=False)


def _is_hidden(path: Path, root: Path) -> bool:
	relative_parts = path.relative_to(root).parts
	return any(part.startswith(".") for part in relative_parts)


def _looks_binary(sample: bytes) -> bool:
	if not sample:
		return False
	if b"\x00" in sample:
		return True
	non_text = sum(byte < 9 or (13 < byte < 32) or byte == 127 for byte in sample)
	return (non_text / len(sample)) > 0.30


def _read_text_file(path: Path) -> tuple[str | None, str | None]:
	sample = path.read_bytes()[:4096]
	if _looks_binary(sample):
		return None, "binary file"

	for encoding in ("utf-8", "utf-8-sig", "latin-1"):
		try:
			return path.read_text(encoding=encoding), None
		except UnicodeDecodeError:
			continue
		except OSError as error:
			return None, str(error)

	return path.read_text(encoding="utf-8", errors="replace"), None


def iter_repository_files(
	repository_path: Path,
	*,
	include_hidden: bool | None = None,
	allow_binary: bool | None = None,
	max_file_bytes: int | None = None,
) -> Iterator[RepositoryFileRecord | RepositoryFileInfo]:
	include_hidden = settings.include_hidden_files if include_hidden is None else include_hidden
	allow_binary = settings.allow_binary_files if allow_binary is None else allow_binary
	max_file_bytes = settings.max_file_bytes if max_file_bytes is None else max_file_bytes

	for file_path in sorted(repository_path.rglob("*")):
		if not file_path.is_file():
			continue
		if any(part in DEFAULT_SKIP_DIRS for part in file_path.parts):
			continue
		if not include_hidden and _is_hidden(file_path, repository_path):
			continue

		relative_path = file_path.relative_to(repository_path).as_posix()
		size_bytes = file_path.stat().st_size
		extension = file_path.suffix.lower() or None
		info = RepositoryFileInfo(
			file_path=str(file_path),
			extension=extension,
			language=None,
			is_binary=False,
			size_bytes=size_bytes,
			line_count=None,
			chunk_count=0,
		)

		if size_bytes > max_file_bytes:
			skipped_info = RepositoryFileInfo(
				file_path=str(file_path),
				extension=extension,
				language=None,
				is_binary=False,
				size_bytes=size_bytes,
				line_count=None,
				chunk_count=0,
				skipped_reason=f"file exceeds max_file_bytes={max_file_bytes}",
			)
			yield skipped_info
			continue

		content, skipped_reason = _read_text_file(file_path)
		if skipped_reason is not None and not allow_binary:
			skipped_info = RepositoryFileInfo(
				file_path=str(file_path),
				extension=extension,
				language=None,
				is_binary=True,
				size_bytes=size_bytes,
				line_count=None,
				chunk_count=0,
				skipped_reason=skipped_reason,
			)
			yield skipped_info
			continue

		if content is None:
			skipped_info = RepositoryFileInfo(
				file_path=str(file_path),
				extension=extension,
				language=None,
				is_binary=True,
				size_bytes=size_bytes,
				line_count=None,
				chunk_count=0,
				skipped_reason=skipped_reason or "unreadable file",
			)
			yield skipped_info
			continue
		if not content.strip():
			skipped_info = RepositoryFileInfo(
				file_path=str(file_path),
				extension=extension,
				language=None,
				is_binary=False,
				size_bytes=size_bytes,
				line_count=0,
				chunk_count=0,
				skipped_reason="empty file",
			)
			yield skipped_info
			continue

		line_count = len(content.splitlines())
		info = RepositoryFileInfo(
			file_path=str(file_path),
			extension=extension,
			language=None,
			is_binary=False,
			size_bytes=size_bytes,
			line_count=line_count,
			chunk_count=0,
		)
		yield RepositoryFileRecord(
			file_path=str(file_path),
			relative_path=relative_path,
			content=content,
			info=info,
		)


def load_repository(
	source: str | Path,
	*,
	branch: str | None = None,
	token: str | None = None,
	include_hidden: bool | None = None,
	allow_binary: bool | None = None,
	max_file_bytes: int | None = None,
	clone_destination: Path | None = None,
) -> RepositoryLoadResult:
	"""Resolve a repository source and load readable files from it."""

	resolved = resolve_repository_source(
		source,
		branch=branch,
		token=token,
		clone_destination=clone_destination,
	)
	files: list[RepositoryFileRecord] = []
	skipped_files: list[RepositoryFileInfo] = []
	for record in iter_repository_files(
		resolved.path,
		include_hidden=include_hidden,
		allow_binary=allow_binary,
		max_file_bytes=max_file_bytes,
	):
		if isinstance(record, RepositoryFileRecord):
			files.append(record)
		else:
			skipped_files.append(record)
	return RepositoryLoadResult(
		repository_path=str(resolved.path),
		files=files,
		skipped_files=skipped_files,
	)


def delete_cloned_repository(path: Path) -> None:
	"""Remove a cloned repository checkout from the cache."""

	if path.exists():
		shutil.rmtree(path)

