# GitHub Repo RAG QnA & Doc Generator

A lightweight backend-only repository indexing and retrieval system built for local use. It ingests a GitHub repository or a local repo, chunks code and documentation, stores embeddings in a local Chroma vector database, and exposes a question-answering workflow with source citations plus file-level documentation generation.

## Features

- Local repository ingestion from a path or Git URL
- Code chunking using tree-sitter with function/class boundaries
- Document chunking for Markdown and reStructuredText content
- Local ChromaDB persistence with sentence-transformers embeddings
- Query API with grounded citations
- Documentation generation for file-level summaries
- FastAPI app scaffold ready for extension
- CLI for ingestion, query, and docs generation

## Tech stack

- Python 3.11+
- ChromaDB
- LangChain / LangChain Core
- sentence-transformers
- tree-sitter / tree-sitter-language-pack
- FastAPI
- Typer
- Anthropic optional backend

## Project structure

```text
repo-rag-qna/
├── app/
│   ├── cli.py
│   ├── main.py
│   ├── core/
│   │   ├── chroma_client.py
│   │   └── config.py
│   ├── models/
│   │   └── schemas.py
│   ├── prompts/
│   │   ├── doc_prompt.py
│   │   └── qna_prompt.py
│   ├── routers/
│   │   ├── docs.py
│   │   ├── ingest.py
│   │   └── query.py
│   └── services/
│       ├── chunker.py
│       ├── embedder.py
│       ├── generator.py
│       ├── repo_loader.py
│       └── retriever.py
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── chroma_data/
```

## Local setup

1. Create a virtual environment:

```bash
python -m venv venv
```

2. Activate it:

```bash
# Windows PowerShell
.\venv\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install fastapi uvicorn
```

4. Configure environment variables in a local `.env` file:

```env
CHROMA_PERSIST_DIR=./chroma_data
REPO_CACHE_DIR=./.repo_cache
GENERATED_DOCS_DIR=./docs
EMBEDDING_PROVIDER=sentence-transformers
EMBEDDING_MODEL=all-MiniLM-L6-v2
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-6
ANTHROPIC_API_KEY=
OPENAI_API_KEY=
GITHUB_TOKEN=
QUERY_TOP_K=5
MAX_CONTEXT_CHUNKS=8
CHUNK_SIZE=1200
CHUNK_OVERLAP=150
MAX_FILE_BYTES=1000000
INCLUDE_HIDDEN_FILES=false
ALLOW_BINARY_FILES=false
FORCE_DOC_GENERATION_OVERWRITE=false
```

## CLI usage

### Ingest a repository

```bash
python -m app.cli ingest --path . --max-files 50
```

### Ask a question

```bash
python -m app.cli query "What is this project about?" --top-k 3
```

### Generate docs for a file

```bash
python -m app.cli generate-docs --file app/core/config.py --overwrite
```

## API usage

Start the API:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Available endpoints:

- `GET /health`
- `POST /ingest/`
- `POST /query/`
- `POST /docs/`

### Example query request

```json
{
  "question": "What is this project about?",
  "top_k": 3,
  "include_docs": true
}
```

## Notes

- The project is designed to work locally and stay dependency-light.
- Generated vector DB files, cache folders, and docs output are ignored by git and should not be checked into the repo.
- If an Anthropic key is not configured, the app falls back to a local repository-context answer path for offline testing.

## License

This project is provided as-is for local experimentation and repository analysis workflows.
