# Project: GitHub Repo RAG QnA & Doc Generator (Backend-only, CLI-driven)

## What this project does
Ingests a GitHub repository (code + docs), chunks it intelligently (code by
function/class, docs by section), embeds chunks into ChromaDB with precise
file path + line number metadata, and exposes:
1. A QnA CLI command that answers questions about the codebase, grounded
   with citations (file path + line numbers).
2. A doc-generation CLI command that auto-writes file-level documentation
   from retrieved context.

No frontend, no Docker for now. Everything runs and is tested from the
terminal. FastAPI structure is kept underneath so an API/frontend can be
bolted on later without a rewrite, but the primary interface right now is
the CLI.

---

## Stack
- **Language**: Python 3.11+
- **RAG orchestration**: LangChain
- **Vector store**: ChromaDB (persistent, local, on-disk — no server needed)
- **CLI**: Typer (thin wrapper calling the same service functions the API
  will eventually use)
- **API layer (scaffolded, not wired to a UI yet)**: FastAPI
- **Embeddings**: sentence-transformers (`all-MiniLM-L6-v2`) by default,
  swappable for OpenAI/Anthropic-compatible embeddings via env var
- **Parsing**: `tree-sitter` + `tree-sitter-language-pack` (multi-language
  function/class-level parsing — note: the older `tree-sitter-languages`
  package is deprecated/unmaintained, this project uses the maintained
  `tree-sitter-language-pack` fork instead)

---

## Architecture

```
repo-rag-qna/
├── app/
│   ├── cli.py                     # Typer entrypoint: ingest / query / generate-docs
│   ├── main.py                    # FastAPI app (scaffolded, optional to run for now)
│   ├── core/
│   │   ├── config.py              # env vars, settings (pydantic BaseSettings)
│   │   └── chroma_client.py       # singleton Chroma persistent client + collection getters
│   ├── routers/                   # FastAPI routers (thin, mirror CLI commands)
│   │   ├── ingest.py
│   │   ├── query.py
│   │   └── docs.py
│   ├── services/
│   │   ├── repo_loader.py         # clone repo, walk file tree, filter by ext
│   │   ├── chunker.py             # code chunker (AST/tree-sitter) + doc chunker
│   │   ├── embedder.py            # embedding wrapper (LangChain Embeddings interface)
│   │   ├── retriever.py           # similarity + metadata-filtered retrieval
│   │   └── generator.py           # LLM call for QnA answers + doc generation
│   ├── models/
│   │   └── schemas.py             # Pydantic request/response models (shared by CLI + API)
│   └── prompts/
│       ├── qna_prompt.py          # grounded QnA prompt template
│       └── doc_prompt.py          # doc-generation prompt template
├── chroma_data/                   # persisted vector store (gitignored)
├── requirements.txt
├── .env
└── .github/copilot-instructions.md
```

---

## CLI usage (target interface)
```bash
# Ingest a repo (clone if URL, or point at local path)
python -m app.cli ingest --path ./some-repo

# Ask a question, grounded with file:line citations
python -m app.cli query "How does the retriever filter by file path?"

# Generate docs for a specific file
python -m app.cli generate-docs --file src/utils/parser.py
```
Output for `query` should print the answer, then a `Sources:` block listing
`file_path:start_line-end_line` for every cited chunk — no separate JSON
parsing needed to read it in the terminal.

---

## Data flow

**Ingestion**
`repo path/URL -> repo_loader (clone or read local + walk) -> chunker
(function/class-level code chunks, header-level doc chunks) -> embedder ->
ChromaDB (metadata: file_path, start_line, end_line, symbol_name, chunk_type)`

**QnA**
`CLI question -> retriever (similarity search + optional metadata filter,
e.g. by file or language) -> top-k chunks -> qna_prompt template -> LLM ->
answer with inline citations mapped back to file_path:start_line-end_line ->
printed to terminal`

**Doc generation**
`file_path -> retriever (filter by that file_path) -> all related chunks ->
doc_prompt template -> LLM -> markdown doc written to /docs/<file>.md`

---

## Chunking strategy (core of the project — be precise)
- Code: parse with `tree-sitter`, using `tree_sitter_language_pack` to get
  the language/parser for a given file extension:
  `from tree_sitter_language_pack import get_language, get_parser`.
  Split at function/class boundaries using the parser's syntax tree — never
  split mid-function. Store `start_line`/`end_line` from the parser's node
  positions (`node.start_point[0]`, `node.end_point[0]`), not estimated.
- Maintain a small `extension -> language name` map in `chunker.py`
  (e.g. `.py -> "python"`, `.js -> "javascript"`, `.go -> "go"`) so new
  languages can be added by extending one dict, not rewriting logic.
- Files with unsupported/unmapped extensions fall back to the doc chunker
  (treated as plain text) rather than failing the whole ingestion.
- Docs (`.md`, `.rst`): split by header hierarchy (H1/H2 sections), fallback
  to recursive character splitting (LangChain `RecursiveCharacterTextSplitter`)
  for unstructured text.
- Every chunk gets metadata: `file_path`, `start_line`, `end_line`,
  `symbol_name` (function/class name or section header), `chunk_type`
  (`"code"` | `"doc"`).

## Citation contract
Every QnA answer (CLI or eventual API) returns:
```json
{
  "answer": "...",
  "sources": [
    {"file_path": "src/utils/parser.py", "start_line": 42, "end_line": 58}
  ]
}
```
CLI formats this as human-readable text; API returns raw JSON.

---

## Coding conventions for Copilot
- Type hints everywhere, Pydantic models for all structured I/O.
- Business logic lives in `services/` — CLI commands and FastAPI routers
  are both thin wrappers around the same service functions. Never duplicate
  logic between `cli.py` and `routers/`.
- Use LangChain's `Embeddings` and `VectorStore` interfaces, not raw Chroma
  calls, so the embedding backend stays swappable.
- Prompts live in `prompts/` as separate template files, not inlined in
  service functions.
- Don't scaffold frontend or Docker files — out of scope right now.
- When generating code, don't re-explain the architecture back to me —
  just write code matching the structure above. Ask only if genuinely
  ambiguous.

---

## Environment variables (.env)
```
CHROMA_PERSIST_DIR=./chroma_data
EMBEDDING_PROVIDER=sentence-transformers   # or "openai"
EMBEDDING_MODEL=all-MiniLM-L6-v2
LLM_PROVIDER=anthropic                     # or "openai"
LLM_MODEL=claude-sonnet-4-6
ANTHROPIC_API_KEY=
GITHUB_TOKEN=                              # only needed for cloning private repos
```

---

## Not yet in scope (don't build unless asked)
- Frontend (Next.js or otherwise)
- Docker / docker-compose
- Multi-repo support
- Auth/user accounts
- Streaming responses
