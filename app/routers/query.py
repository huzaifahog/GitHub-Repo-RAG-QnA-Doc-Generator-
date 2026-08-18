"""FastAPI query router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.models.schemas import QueryRequest, QueryResponse
from app.services.generator import get_generator

router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
def ask_question(payload: QueryRequest) -> QueryResponse:
	try:
		return get_generator().answer_question(payload)
	except Exception as exc:  # pragma: no cover - surfaced to API caller
		raise HTTPException(status_code=500, detail=str(exc)) from exc
