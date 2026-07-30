# Autonomous HR Intelligence Agent

A local-first HR assistant that routes each question to policy retrieval (RAG), safe text-to-SQL, or both. It uses LangGraph for orchestration, SQLite for structured HR data, optional ChromaDB vector search, and Streamlit for the chat interface.

The default workflow is fully usable without an LLM API, ChromaDB, or an internet connection: routing and SQL generation are deterministic, while policy retrieval falls back to local dense/BM25 search.

## Features

- Three-way routing: `RAG_ROUTE`, `SQL_ROUTE`, and `HYBRID_ROUTE`
- Hybrid policy retrieval with dense search, BM25 fusion, metadata filters, relative-threshold reranking, and a local fallback
- Deterministic hashing-vector embeddings when sentence-transformers is unavailable
- Read-only natural-language SQL for employees, candidates, positions, and policies
- SQL validation, mutation-keyword rejection, retry hooks, and a configurable row limit
- LangGraph workflow that preserves SQL results even when the RAG service is unavailable
- Streamlit chat history, route details, SQL inspection, results, and source citations
- Deterministic generator for 60 employees, 25 candidates, 12 positions, and 9 meaningful policy PDFs
- Offline evaluation dataset with 15 policy, SQL, and hybrid questions
- Docker Compose stack that initializes SQLite, starts ChromaDB, ingests policies, and launches the UI

## Architecture

```text
User question
    |
LangGraph router
    |-- RAG_ROUTE ----> ChromaDB or local dense/BM25 retrieval --|
    |-- SQL_ROUTE ----> validated read-only SQL -> SQLite --------|--> response
    `-- HYBRID_ROUTE -> both pipelines ---------------------------|
```

## Project structure

```text
src/
  agents/          Router and LangGraph workflow
  evaluation/      Validation dataset and deterministic metrics
  rag/             PDF ingestion, embeddings, retrieval, RAG helpers
  sql_engine/      Schema inspection and safe text-to-SQL
  tools/           RAG and SQL tool interfaces
  ui/app.py        Streamlit chat application
  cli.py           Installable CLI entry point
  config.py        Environment-backed settings
  data_generator.py
  database.py
main.py            Repository CLI wrapper
tests/             Unit and integration tests
```

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) for local setup, or Docker Desktop
- Optional: sentence-transformers for pretrained semantic embeddings
- Optional: Ollama for the standalone generative helper in `src.rag.rag`

No real employee data or API key is required.

## Local setup

```powershell
Copy-Item .env.example .env
uv sync --extra dev
uv run python -m src.data_generator
```

This creates the local SQLite database and nine policy PDFs. ChromaDB is optional because the application automatically uses local retrieval when the server is unavailable.

To enable the pretrained embedding model:

```powershell
uv sync --extra dev --extra semantic
```

Set `EMBEDDING_LOCAL_FILES_ONLY=false` for the first run if the model is not already cached and downloads are allowed. Otherwise the deterministic hashing-vector fallback is used.

On a restricted Windows machine where uv cannot access its global cache, choose a writable cache:

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD ".uv-cache"
uv sync --extra dev
```

## Run the application

```powershell
uv run streamlit run src/ui/app.py
```

Open `http://localhost:8501`.

CLI examples:

```powershell
uv run python main.py "How many employees work in each department?"
uv run python main.py "What is the remote work policy?" --json
uv run python main.py "Compare remote work policy with employee locations"
```

After installing the package, the equivalent command is:

```powershell
uv run hr-agent "Who has the highest salary?"
```

## Optional ChromaDB ingestion

```powershell
docker compose up -d chromadb
uv run python -m src.ingest
uv run python -m src.ingest --status
```

When ChromaDB cannot be reached, the retriever opens a short circuit breaker and immediately serves subsequent questions from the local policy store.

## Complete Docker stack

```powershell
docker compose up --build
```

The Compose workflow runs in this order:

1. ChromaDB becomes healthy.
2. `sqlite-init` generates the database and policy PDFs in the shared `data` volume.
3. `policy-ingest` indexes the policies.
4. Streamlit starts on `http://localhost:8501`.

The production image installs only core dependencies. Pretrained sentence-transformers are an optional local extra and are not required inside the default image.

## Tests and evaluation

```powershell
uv run pytest
uv run python -m src.evaluation.ragas_eval
uv build --no-build-isolation
docker compose config --quiet
```

The evaluation command writes `src/evaluation/results.json`. The metrics are deterministic local proxies, not paid hosted RAGAS judge calls.

### Latest verification

Verified on Windows with Python 3.12 on 2026-07-30:

| Check | Result |
|---|---|
| Unit and integration tests | 13 passed |
| Python bytecode compilation | Passed |
| SQL CLI smoke test | Passed; returned 60 employees |
| Offline RAG CLI smoke test | Passed; returned Remote Work Policy as the top source |
| Streamlit health endpoint | `200 ok` |
| Python source and wheel build | Passed |
| Docker Compose configuration | Passed |
| Evaluation, 15 questions | Faithfulness `1.000`, answer relevance `0.967`, context precision `1.000`, context recall `1.000` |

The full Docker image build was not marked as passed in this verification session because the local Docker daemon did not respond before the build timeout. The Compose file itself validates successfully, and the local Python application, CLI, RAG fallback, package build, and Streamlit server were all exercised successfully.

## Configuration

All supported variables are documented in `.env.example`.

| Variable | Default | Purpose |
|---|---|---|
| `DB_PATH` | `src/data/hr.db` | SQLite database path |
| `CHROMADB_HOST` | `localhost` | ChromaDB host |
| `CHROMADB_PORT` | `8000` | ChromaDB port |
| `CHROMADB_COLLECTION` | `hr_policies` | Policy collection |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Optional pretrained model |
| `EMBEDDING_LOCAL_FILES_ONLY` | `true` | Prevent implicit network downloads |
| `RAG_TOP_K` | `5` | Maximum initial policy results |
| `RAG_RE_RANK_THRESHOLD` | `0.5` | Relative reranking cutoff |
| `SQL_MAX_ROWS` | `100` | Maximum SQL rows returned |
| `SQL_MAX_RETRIES` | `2` | Optional correction retries |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Optional Ollama endpoint |

Never commit real API keys. If a key has ever been shared or printed, revoke it and create a replacement.

## Safety and limitations

- Generated SQL accepts only one `SELECT` or `WITH` statement.
- Mutation and administrative SQL keywords are rejected.
- SQL result sets are capped by `SQL_MAX_ROWS`.
- Policy and workforce records are synthetic and intended only for development.
- Heuristic text-to-SQL covers the bundled HR schema; complex free-form analytics may require an injected LLM generator.
- Local evaluation metrics are useful for regression testing but are not a substitute for human review or a production RAG evaluation service.
