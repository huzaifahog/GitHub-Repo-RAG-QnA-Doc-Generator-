"""Command-line entrypoint for repository ingestion, query, and docs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from app.core.config import settings
from app.models.schemas import ChunkType, DocumentGenerationRequest, IngestRequest, IngestResult, QueryRequest, RepositoryLoadResult
from app.services.chunker import chunk_repository_files
from app.services.generator import get_generator
from app.services.repo_loader import load_repository
from app.services.retriever import get_retriever


def _chunk_type_value(value: str | None) -> ChunkType | None:
	if value is None:
		return None
	return ChunkType(value)


def _build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(prog="repo-rag-qna", description="Repository RAG QnA and documentation generator")
	subparsers = parser.add_subparsers(dest="command", required=True)

	ingest_parser = subparsers.add_parser("ingest", help="Load a repository and index its chunks")
	ingest_parser.add_argument("--path", required=True, help="Local repository path or remote git URL")
	ingest_parser.add_argument("--branch", default=None, help="Branch to clone when ingesting a remote repository")
	ingest_parser.add_argument("--include-hidden", action="store_true", help="Include hidden files")
	ingest_parser.add_argument("--allow-binary", action="store_true", help="Attempt to index binary files")
	ingest_parser.add_argument("--max-files", type=int, default=None, help="Optional file limit")

	query_parser = subparsers.add_parser("query", help="Ask a grounded question about the indexed repository")
	query_parser.add_argument("question", help="Question to answer")
	query_parser.add_argument("--file-path", default=None, help="Restrict retrieval to a specific file path")
	query_parser.add_argument("--language", default=None, help="Restrict retrieval to a language")
	query_parser.add_argument("--symbol-name", default=None, help="Restrict retrieval to a symbol name")
	query_parser.add_argument("--chunk-type", choices=[member.value for member in ChunkType], default=None, help="Restrict retrieval to code or doc chunks")
	query_parser.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve")
	query_parser.add_argument("--no-docs", action="store_true", help="Exclude document chunks from retrieval")

	docs_parser = subparsers.add_parser("generate-docs", help="Generate markdown docs for a file")
	docs_parser.add_argument("--file", required=True, help="Repository-relative file path to document")
	docs_parser.add_argument("--output-path", default=None, help="Output markdown path")
	docs_parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing output file")

	return parser


def _format_sources(sources: Iterable[object]) -> str:
	lines = ["Sources:"]
	for source in sources:
		file_path = getattr(source, "file_path", "")
		start_line = getattr(source, "start_line", "")
		end_line = getattr(source, "end_line", "")
		lines.append(f"- {file_path}:{start_line}-{end_line}")
	return "\n".join(lines)


def _print_query_result(response: object) -> None:
	answer = getattr(response, "answer", "")
	sources = getattr(response, "sources", [])
	print(answer.strip())
	if sources:
		print()
		print(_format_sources(sources))


def _print_ingest_result(result: object) -> None:
	print(f"Indexed repository: {getattr(result, 'repository_path', '')}")
	print(f"Files scanned: {getattr(result, 'files_scanned', 0)}")
	print(f"Files indexed: {getattr(result, 'files_indexed', 0)}")
	print(f"Chunks created: {getattr(result, 'chunks_created', 0)}")
	print(f"Chunks upserted: {getattr(result, 'chunks_upserted', 0)}")
	skipped_files = getattr(result, "skipped_files", [])
	warnings = getattr(result, "warnings", [])
	if skipped_files:
		print("Skipped files:")
		for skipped in skipped_files:
			print(f"- {skipped}")
	if warnings:
		print("Warnings:")
		for warning in warnings:
			print(f"- {warning}")


def _print_document_result(result: object) -> None:
	print(f"Documentation written to: {getattr(result, 'output_path', '')}")
	sources = getattr(result, "sources", [])
	if sources:
		print()
		print(_format_sources(sources))


def _handle_ingest(args: argparse.Namespace) -> int:
	ingest_request = IngestRequest(
		source=args.path,
		force=True,
		branch=args.branch,
		include_hidden_files=args.include_hidden,
		allow_binary_files=args.allow_binary,
		max_files=args.max_files,
	)
	load_result: RepositoryLoadResult = load_repository(
		ingest_request.source,
		branch=ingest_request.branch,
		include_hidden=ingest_request.include_hidden_files,
		allow_binary=ingest_request.allow_binary_files,
		max_file_bytes=settings.max_file_bytes,
	)
	chunks = chunk_repository_files(load_result.files, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
	retriever = get_retriever()
	chunk_ids = retriever.index_chunks(chunks)
	result = IngestResult(
		source=ingest_request.source,
		repository_path=load_result.repository_path,
		files_scanned=len(load_result.files) + len(load_result.skipped_files),
		files_indexed=len(load_result.files),
		chunks_created=len(chunks),
		chunks_upserted=len(chunk_ids),
		skipped_files=[item.file_path for item in load_result.skipped_files],
		warnings=[item.skipped_reason or "" for item in load_result.skipped_files if item.skipped_reason],
		collection_name=settings.collection_name,
	)
	_print_ingest_result(result)
	return 0


def _handle_query(args: argparse.Namespace) -> int:
	request = QueryRequest(
		question=args.question,
		top_k=args.top_k or settings.query_top_k,
		file_path=args.file_path,
		language=args.language,
		symbol_name=args.symbol_name,
		chunk_type=_chunk_type_value(args.chunk_type),
		include_docs=not args.no_docs,
	)
	response = get_generator().answer_question(request)
	_print_query_result(response)
	return 0


def _handle_generate_docs(args: argparse.Namespace) -> int:
	request = DocumentGenerationRequest(
		file_path=args.file,
		output_path=args.output_path,
		overwrite=args.overwrite,
	)
	result = get_generator().generate_document(request)
	_print_document_result(result)
	return 0


def main(argv: list[str] | None = None) -> int:
	parser = _build_parser()
	args = parser.parse_args(argv)
	if args.command == "ingest":
		return _handle_ingest(args)
	if args.command == "query":
		return _handle_query(args)
	if args.command == "generate-docs":
		return _handle_generate_docs(args)
	parser.error(f"Unknown command: {args.command}")
	return 2


if __name__ == "__main__":
	raise SystemExit(main())

