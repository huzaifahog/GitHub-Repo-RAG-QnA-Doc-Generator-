"""Chunk repository content into code and document-friendly slices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable, Iterator

from tree_sitter_language_pack import get_parser

from app.core.config import settings
from app.models.schemas import ChunkDocument, ChunkMetadata, ChunkType, RepositoryFileRecord


EXTENSION_LANGUAGE_MAP: dict[str, str] = {
	".py": "python",
	".js": "javascript",
	".jsx": "javascript",
	".mjs": "javascript",
	".cjs": "javascript",
	".ts": "typescript",
	".tsx": "typescript",
	".go": "go",
	".java": "java",
	".kt": "kotlin",
	".kts": "kotlin",
	".rb": "ruby",
	".rs": "rust",
	".c": "c",
	".h": "c",
	".cc": "cpp",
	".cpp": "cpp",
	".cxx": "cpp",
	".hpp": "cpp",
	".cs": "c_sharp",
	".php": "php",
	".swift": "swift",
	".scala": "scala",
	".lua": "lua",
	".sh": "bash",
	".bash": "bash",
	".yml": "yaml",
	".yaml": "yaml",
	".toml": "toml",
	".json": "json",
}

DOC_EXTENSIONS = {".md", ".rst", ".txt", ".adoc", ".asciidoc"}
CODE_NODE_TYPES = {"function_definition", "class_definition"}
DECORATED_NODE_TYPE = "decorated_definition"
HEADER_RE = re.compile(r"^(#{1,6})\s+(?P<title>.+?)\s*$")
RST_UNDERLINE_RE = re.compile(r"^(?P<char>[=\-~^`:'\"*#+<>])\1{2,}$")


@dataclass(frozen=True, slots=True)
class ChunkingContext:
	chunk_size: int = settings.chunk_size
	chunk_overlap: int = settings.chunk_overlap


def detect_language(file_path: str | Path) -> str | None:
	suffix = Path(file_path).suffix.lower()
	return EXTENSION_LANGUAGE_MAP.get(suffix)


def is_document_file(file_path: str | Path) -> bool:
	return Path(file_path).suffix.lower() in DOC_EXTENSIONS


def _line_slices(text: str) -> list[str]:
	return text.splitlines()


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
	return "\n".join(lines[start_line : end_line + 1]).rstrip()


def _resolve_definition_node(node: object) -> object:
	current = node
	while getattr(current, "type", None) == DECORATED_NODE_TYPE:
		named_children = list(getattr(current, "named_children", []))
		if not named_children:
			break
		current = named_children[-1]
	return current


def _node_name(node: object, source_text: str) -> str | None:
	name_node = getattr(node, "child_by_field_name", lambda *_: None)("name")
	if name_node is not None:
		text = source_text[name_node.start_byte : name_node.end_byte].strip()
		if text:
			return text
	line_text = source_text[node.start_byte : node.end_byte].splitlines()[0].strip()
	function_match = re.search(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)", line_text)
	if function_match:
		return function_match.group(1)
	class_match = re.search(r"\bclass\s+([A-Za-z_][A-Za-z0-9_]*)", line_text)
	if class_match:
		return class_match.group(1)
	return None


def _chunk_metadata(
	*,
	file_path: str,
	start_line: int,
	end_line: int,
	symbol_name: str | None,
	chunk_type: ChunkType,
	language: str | None,
) -> ChunkMetadata:
	return ChunkMetadata(
		file_path=file_path,
		start_line=start_line,
		end_line=end_line,
		symbol_name=symbol_name,
		chunk_type=chunk_type,
		language=language,
	)


def _normalize_chunk_text(text: str) -> str:
	return text.strip("\n").rstrip()


def _split_fixed_width(text: str, *, chunk_size: int, chunk_overlap: int) -> list[str]:
	if not text.strip():
		return []
	if len(text) <= chunk_size:
		return [_normalize_chunk_text(text)]
	if chunk_overlap >= chunk_size:
		chunk_overlap = max(0, chunk_size // 4)
	chunks: list[str] = []
	start = 0
	step = max(1, chunk_size - chunk_overlap)
	while start < len(text):
		end = min(len(text), start + chunk_size)
		piece = _normalize_chunk_text(text[start:end])
		if piece:
			chunks.append(piece)
		if end >= len(text):
			break
		start += step
	return chunks


def _split_document_body(text: str, *, chunk_size: int, chunk_overlap: int) -> list[str]:
	if len(text) <= chunk_size:
		return [_normalize_chunk_text(text)] if text.strip() else []

	paragraphs = [segment for segment in text.split("\n\n") if segment.strip()]
	if len(paragraphs) > 1:
		chunks: list[str] = []
		current = ""
		for paragraph in paragraphs:
			candidate = paragraph if not current else f"{current}\n\n{paragraph}"
			if len(candidate) <= chunk_size:
				current = candidate
				continue
			if current:
				chunks.extend(_split_fixed_width(current, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
			current = paragraph
		if current:
			chunks.extend(_split_fixed_width(current, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
		return chunks

	return _split_fixed_width(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _detect_rst_section(lines: list[str], index: int) -> tuple[str, int] | None:
	if index + 1 >= len(lines):
		return None
	title = lines[index].strip()
	underline = lines[index + 1].strip()
	if not title or not underline:
		return None
	if len(underline) < len(title):
		return None
	if RST_UNDERLINE_RE.match(underline) and len(set(underline)) == 1:
		return title, index + 2
	return None


def _iter_document_sections(file_path: str, text: str) -> Iterator[tuple[str, int, int, str]]:
	lines = _line_slices(text)
	current_title: str | None = None
	current_start = 0
	intro_start = 0
	index = 0
	while index < len(lines):
		line = lines[index]
		markdown_match = HEADER_RE.match(line)
		rst_match = _detect_rst_section(lines, index)
		if markdown_match or rst_match:
			header_title = markdown_match.group("title").strip() if markdown_match else rst_match[0]
			header_start = index if markdown_match else index
			header_end = index + 1 if markdown_match else rst_match[1] - 1
			if current_title is None and header_start > intro_start:
				intro = _slice_lines(lines, intro_start, header_start - 1)
				if intro.strip():
					yield Path(file_path).stem, intro_start + 1, header_start, intro
			if current_title is not None and header_start > current_start:
				body = _slice_lines(lines, current_start, header_start - 1)
				if body.strip():
					yield current_title, current_start + 1, header_start, body
			current_title = header_title
			current_start = header_end + 1
			intro_start = current_start
			index = header_end + 1
			continue
		index += 1

	if current_title is not None and current_start < len(lines):
		body = _slice_lines(lines, current_start, len(lines) - 1)
		if body.strip():
			yield current_title, current_start + 1, len(lines), body
	elif text.strip():
		yield Path(file_path).stem, 1, max(1, len(lines)), text.strip()


def _chunk_document_file(file_path: str, content: str, context: ChunkingContext) -> list[ChunkDocument]:
	chunks: list[ChunkDocument] = []
	sections = list(_iter_document_sections(file_path, content))
	if not sections:
		sections = [(Path(file_path).stem, 1, max(1, len(content.splitlines())), content)]

	for title, start_line, end_line, section_text in sections:
		section_text = _normalize_chunk_text(section_text)
		if not section_text:
			continue
		section_chunks = _split_document_body(
			section_text,
			chunk_size=context.chunk_size,
			chunk_overlap=context.chunk_overlap,
		)
		line_count = max(1, end_line - start_line + 1)
		for chunk_index, chunk_text in enumerate(section_chunks, start=1):
			chunk_start = start_line
			chunk_end = end_line
			chunks.append(
				ChunkDocument(
					content=chunk_text,
					metadata=_chunk_metadata(
						file_path=file_path,
						start_line=chunk_start,
						end_line=chunk_end,
						symbol_name=title,
						chunk_type=ChunkType.DOC,
						language=None,
					),
				)
			)
	return chunks


def _collect_code_spans(source_text: str, parser_language: str) -> list[tuple[int, int, str | None, str]]:
	parser = get_parser(parser_language)
	tree = parser.parse(source_text.encode("utf-8"))
	root = tree.root_node
	lines = _line_slices(source_text)
	spans: list[tuple[int, int, str | None, str]] = []
	for child in root.children:
		resolved = _resolve_definition_node(child)
		node_type = getattr(resolved, "type", None)
		if node_type in CODE_NODE_TYPES:
			start_line = resolved.start_point[0] + 1
			end_line = resolved.end_point[0] + 1
			symbol_name = _node_name(resolved, source_text)
			chunk_text = _slice_lines(lines, start_line - 1, end_line - 1)
			spans.append((start_line, end_line, symbol_name, chunk_text))
		elif not spans:
			continue
	if not spans:
		return []
	return spans


def _chunk_code_file(file_path: str, content: str, language: str, context: ChunkingContext) -> list[ChunkDocument]:
	lines = _line_slices(content)
	try:
		spans = _collect_code_spans(content, language)
	except Exception:
		spans = []

	if not spans:
		return _chunk_document_file(file_path, content, context)

	chunks: list[ChunkDocument] = []
	consumed_until = 0
	for start_line, end_line, symbol_name, chunk_text in spans:
		if start_line - 1 > consumed_until:
			prefix_text = _slice_lines(lines, consumed_until, start_line - 2)
			prefix_text = _normalize_chunk_text(prefix_text)
			if prefix_text:
				chunks.append(
					ChunkDocument(
						content=prefix_text,
						metadata=_chunk_metadata(
							file_path=file_path,
							start_line=consumed_until + 1,
							end_line=start_line - 1,
							symbol_name=None,
							chunk_type=ChunkType.CODE,
							language=language,
						),
					)
				)
		chunk_text = _normalize_chunk_text(chunk_text)
		if chunk_text:
			chunks.append(
				ChunkDocument(
					content=chunk_text,
					metadata=_chunk_metadata(
						file_path=file_path,
						start_line=start_line,
						end_line=end_line,
						symbol_name=symbol_name,
						chunk_type=ChunkType.CODE,
						language=language,
					),
				)
			)
		consumed_until = max(consumed_until, end_line)

	if consumed_until < len(lines):
		suffix_text = _slice_lines(lines, consumed_until, len(lines) - 1)
		suffix_text = _normalize_chunk_text(suffix_text)
		if suffix_text:
			chunks.append(
				ChunkDocument(
					content=suffix_text,
					metadata=_chunk_metadata(
						file_path=file_path,
						start_line=consumed_until + 1,
						end_line=max(consumed_until + 1, len(lines)),
						symbol_name=None,
						chunk_type=ChunkType.CODE,
						language=language,
					),
				)
			)

	return chunks or _chunk_document_file(file_path, content, context)


def chunk_repository_file(
	file_record: RepositoryFileRecord,
	*,
	chunk_size: int | None = None,
	chunk_overlap: int | None = None,
) -> list[ChunkDocument]:
	context = ChunkingContext(
		chunk_size=chunk_size or settings.chunk_size,
		chunk_overlap=chunk_overlap or settings.chunk_overlap,
	)
	file_path = file_record.relative_path or file_record.file_path
	language = detect_language(file_path)
	suffix = Path(file_path).suffix.lower()
	if language is not None:
		return _chunk_code_file(file_path, file_record.content, language, context)
	if is_document_file(file_path) or suffix not in EXTENSION_LANGUAGE_MAP:
		return _chunk_document_file(file_path, file_record.content, context)
	return _chunk_document_file(file_path, file_record.content, context)


def chunk_repository_files(
	file_records: Iterable[RepositoryFileRecord],
	*,
	chunk_size: int | None = None,
	chunk_overlap: int | None = None,
) -> list[ChunkDocument]:
	chunks: list[ChunkDocument] = []
	for file_record in file_records:
		chunks.extend(
			chunk_repository_file(
				file_record,
				chunk_size=chunk_size,
				chunk_overlap=chunk_overlap,
			)
		)
	return chunks


def chunk_text_document(
	file_path: str,
	content: str,
	*,
	chunk_size: int | None = None,
	chunk_overlap: int | None = None,
) -> list[ChunkDocument]:
	context = ChunkingContext(
		chunk_size=chunk_size or settings.chunk_size,
		chunk_overlap=chunk_overlap or settings.chunk_overlap,
	)
	return _chunk_document_file(file_path, content, context)


__all__ = [
	"ChunkingContext",
	"chunk_repository_file",
	"chunk_repository_files",
	"chunk_text_document",
	"detect_language",
	"is_document_file",
]
