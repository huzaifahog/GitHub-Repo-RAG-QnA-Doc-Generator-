"""FastAPI application entrypoint for the repository RAG backend."""

from __future__ import annotations

from fastapi import FastAPI

from app.routers.docs import router as docs_router
from app.routers.ingest import router as ingest_router
from app.routers.query import router as query_router

app = FastAPI(
    title="Repo RAG QnA & Doc Generator",
    description="Local repository indexing, retrieval, question answering, and documentation generation.",
    version="1.0.0",
)

app.include_router(ingest_router)
app.include_router(query_router)
app.include_router(docs_router)


@app.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}
