"""FastAPI documentation router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.models.schemas import DocumentGenerationRequest, DocumentGenerationResult
from app.services.generator import get_generator

router = APIRouter(prefix="/docs", tags=["docs"])


@router.post("", response_model=DocumentGenerationResult)
def generate_document(payload: DocumentGenerationRequest) -> DocumentGenerationResult:
	try:
		return get_generator().generate_document(payload)
	except Exception as exc:  # pragma: no cover - surfaced to API caller
		raise HTTPException(status_code=500, detail=str(exc)) from exc
