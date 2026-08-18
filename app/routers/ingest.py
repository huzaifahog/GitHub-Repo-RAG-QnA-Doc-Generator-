"""FastAPI ingestion router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.models.schemas import IngestRequest, IngestResult
from app.services.chunker import chunk_repository_files
from app.services.repo_loader import load_repository
from app.services.retriever import get_retriever

router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post("", response_model=IngestResult)
def ingest_repository(payload: IngestRequest) -> IngestResult:
	try:
		load_result = load_repository(
			payload.source,
			branch=payload.branch,
			include_hidden=payload.include_hidden_files,
			allow_binary=payload.allow_binary_files,
			max_file_bytes=settings.max_file_bytes,
		)
		chunks = chunk_repository_files(
			load_result.files,
			chunk_size=settings.chunk_size,
			chunk_overlap=settings.chunk_overlap,
		)
		retriever = get_retriever()
		chunk_ids = retriever.index_chunks(chunks)
		return IngestResult(
			source=payload.source,
			repository_path=load_result.repository_path,
			files_scanned=len(load_result.files) + len(load_result.skipped_files),
			files_indexed=len(load_result.files),
			chunks_created=len(chunks),
			chunks_upserted=len(chunk_ids),
			skipped_files=[item.file_path for item in load_result.skipped_files],
			warnings=[item.skipped_reason or "" for item in load_result.skipped_files if item.skipped_reason],
			collection_name=settings.collection_name,
		)
	except Exception as exc:  # pragma: no cover - surfaced to API caller
		raise HTTPException(status_code=500, detail=str(exc)) from exc
