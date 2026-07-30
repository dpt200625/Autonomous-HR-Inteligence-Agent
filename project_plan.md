# Plan: Autonomous HR Intelligence Agent - Multi-Phase Development Roadmap

## TL;DR
Build a production-grade multi-agent HR assistant that intelligently routes user queries between:
- **RAG Pipeline**: Semantic search over HR policies/documents (ChromaDB + HuggingFace embeddings)
- **Text-to-SQL Engine**: Dynamic SQL generation for employee/candidate data (SQLite)
- **LangGraph Orchestration**: Stateful agentic routing with self-refinement loops
- **Evaluation & UI**: RAGAS metrics + Streamlit chat interface

The implementation follows 4 phases designed for portfolio impact: modular components, clear separation of concerns, and production-ready patterns (error handling, logging, caching).

---

## Phase 1: Environment Setup & Data Preparation (Offline Pipeline)
**Goal**: Establish development infrastructure and prepare mock data for RAG/SQL pipelines.
**Deliverables**: `environment.py`, `data_generator.py`, `ingest.py` | Mock PDFs, SQLite DB, vector store

### 1.1 Project Structure & Dependencies
- Initialize project with core dependencies in `pyproject.toml`:
  - **LLM/Agent Framework**: `langchain`, `langgraph`, `langchain-community`, `langchain-openai`
  - **Vector Store & Embedding**: `chromadb`, `huggingface-hub`, `sentence-transformers`
  - **Database**: `sqlite3` (stdlib), `sqlalchemy`
  - **Data Processing**: `pandas`, `numpy`
  - **Document Processing**: `pypdf`, `python-dotenv`
  - **Evaluation**: `ragas`, `datasets`
  - **UI**: `streamlit`, `streamlit-chat`
  - **Utilities**: `pydantic`, `pydantic-settings`, `python-logging-loki` (optional for monitoring)
- Create directory structure:
  ```
  src/
    ├── data/              # Data artifacts (PDFs, SQLite DB, embeddings)
    ├── config.py          # Settings & environment variables
    ├── ingest.py          # PDF chunking, embedding pipeline
    ├── database.py        # SQLite schema, sample data generator
    ├── rag/
    │   ├── retriever.py   # Hybrid search, re-ranking
    │   └── prompts.py     # RAG-specific prompts
    ├── sql_engine/
    │   ├── schema_mapper.py
    │   └── text_to_sql.py # LLM-based SQL generation with correction
    ├── agents/
    │   ├── router.py      # Query routing logic
    │   └── graph.py       # LangGraph state machine
    ├── tools/
    │   ├── sql_tool.py    # Tool wrapper for SQL execution
    │   └── rag_tool.py    # Tool wrapper for RAG retrieval
    ├── evaluation/
    │   └── ragas_eval.py  # RAGAS evaluation script
    ├── ui/
    │   └── app.py         # Streamlit interface
    └── main.py            # Entry point orchestrator
  ```

### 1.2 Generate Mock HR Data
- **PDF Policies** (`data_generator.py`):
  - Create 5-10 mock PDFs covering: Leave Policy, Benefits, Code of Conduct, Remote Work Guidelines, Compensation Policy
  - Use `reportlab` or simple text-to-PDF for generation (e.g., 2-3 KB per doc)
  - Save to `src/data/policies/` directory
  
- **SQLite Database** (`database.py`):
  - Create schema with tables:
    - `employees` (id, name, email, department, salary, hire_date, skills)
    - `candidates` (id, name, email, skills, years_experience, applied_date)
    - `positions` (id, title, department, salary_min, salary_max, requirements)
  - Seed with 50-100 realistic mock records (use `faker` library)
  - Save to `src/data/hr.db`

### 1.3 Document Chunking & Embedding Pipeline
- **`ingest.py`** implementation:
  - Load PDFs using `pypdf` or `pydantic_ai` document parsers
  - Implement semantic chunking (overlap-aware, ~512 tokens/chunk)
  - Use HuggingFace `sentence-transformers` (`all-MiniLM-L6-v2` for speed/quality balance)
  - Generate embeddings for all chunks
  - Store in ChromaDB with metadata (source doc, chunk_id, page_num)
  - Include caching mechanism to avoid re-computing embeddings
  
- **Configuration** (`config.py`):
  - Define settings via Pydantic: LLM API keys, model names, embedding model, chunk size, overlap
  - Load from `.env` file (provide `.env.example`)
  - Include development/production modes

### 1.4 Verification
- [ ] `pytest` passes on `data_generator.py` (verify mock data generation)
- [ ] SQLite DB has 50+ employees, 20+ candidates, 10+ positions
- [ ] ChromaDB has 50+ vector entries (verify PDF ingestion)
- [ ] `.env.example` provided with all required keys documented

---

## Phase 2: Core Components Development
**Goal**: Build standalone, testable retrieval and SQL generation engines.
**Deliverables**: `rag/retriever.py`, `sql_engine/text_to_sql.py`, `tools/` wrappers

### 2.1 RAG Retrieval System
- **`rag/retriever.py`** - Hybrid Search with Re-ranking:
  - **Dense Retrieval**: Query embedding + ChromaDB vector search (top-50)
  - **Sparse Retrieval**: BM25 keyword matching on chunks (top-30) using `rank-bm25` library
  - **Hybrid Fusion**: Combine dense + sparse via RRF (Reciprocal Rank Fusion)
  - **Re-ranking**: Use cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to re-score top-20
  - **Metadata Filtering**: Support filtering by document source, date range
  - Output: Top-5 most relevant chunks with scores and metadata
  
- **`rag/prompts.py`** - RAG-specific prompts:
  - System prompt for RAG-based context synthesis
  - Few-shot examples for policy Q&A
  - Instruction for handling ambiguous queries ("ask for clarification")

### 2.2 Text-to-SQL Engine
- **`sql_engine/schema_mapper.py`**:
  - Extract SQLite schema (tables, columns, types, relationships)
  - Create a structured representation (e.g., JSON schema)
  - Generate schema documentation string for LLM context
  
- **`sql_engine/text_to_sql.py`** - LLM-based SQL generation with self-correction:
  - System prompt: "You are an expert SQL engineer. Generate syntactically correct SQLite queries only."
  - Include schema context in prompt
  - Add few-shot examples (5-10) of natural language → SQL mappings
  - Implement error correction loop:
    - Try executing query
    - On error, send error message back to LLM for correction (max 2 attempts)
    - Return corrected query or error message to user
  - Output: SQL query string + confidence score

### 2.3 Tool Wrappers for LangChain Integration
- **`tools/rag_tool.py`**:
  - Wrap `rag/retriever.py` as a LangChain Tool
  - Input: `query: str`, `top_k: int = 5`
  - Output: `List[Document]` with content and metadata
  - Include error handling (empty results, embedding failures)
  
- **`tools/sql_tool.py`**:
  - Wrap `sql_engine/text_to_sql.py` as a LangChain Tool
  - Input: `natural_language_query: str`
  - Output: SQL results (formatted table or JSON)
  - Include connection pooling and query timeout (10s)
  - Log all executed queries for audit

### 2.4 Verification
- [ ] Unit tests pass for `retriever.py` (test hybrid search, re-ranking quality)
- [ ] Unit tests pass for `text_to_sql.py` (test query generation, error correction)
- [ ] Tool wrappers integrate without errors into LangChain framework
- [ ] Manual Q&A testing: 5+ policy questions via RAG, 5+ data queries via SQL

---

## Phase 3: Agentic Orchestration (LangGraph)
**Goal**: Build the intelligent router and state machine for multi-step reasoning.
**Deliverables**: `agents/router.py`, `agents/graph.py`, `agents/prompts.py`

### 3.1 Router Agent (Intent Classification)
- **`agents/prompts.py`** - Router system prompt:
  ```
  You are an HR assistant router. Classify the user query into ONE category:
  - "RAG_ROUTE": Policy questions (leave, benefits, handbook, rules, etc.)
  - "SQL_ROUTE": Data queries (employee stats, candidate info, salary ranges, etc.)
  - "HYBRID_ROUTE": Queries needing both data AND policies (e.g., "salary increase policy for engineers in NYC")
  
  Respond ONLY with the exact route name. No explanation.
  ```
  - Alternative: Use a simpler zero-shot classifier without LLM (keyword-based heuristic)

- **`agents/router.py`** - Router logic:
  - Implement `route_query(question: str) -> str` function
  - Return one of: `"RAG_ROUTE"`, `"SQL_ROUTE"`, or `"HYBRID_ROUTE"`
  - Include fallback heuristics (keyword matching) if LLM fails
  - Log routing decision for metrics

### 3.2 LangGraph State Graph
- **`agents/graph.py`** - Core orchestration:
  - **State Definition** (Pydantic model):
    ```
    class AgentState(BaseModel):
        question: str
        route: str
        rag_results: Optional[List[Document]] = None
        sql_query: Optional[str] = None
        sql_results: Optional[str] = None
        final_answer: Optional[str] = None
        error: Optional[str] = None
        iteration: int = 0
    ```
  
  - **Nodes**:
    1. `route_node()`: Call router to determine path
    2. `rag_node()`: If RAG_ROUTE or HYBRID, retrieve documents
    3. `sql_node()`: If SQL_ROUTE or HYBRID, generate & execute SQL
    4. `hybrid_synthesis_node()`: If HYBRID, synthesize both results
    5. `generator_node()`: Generate final natural language response
    6. `error_handling_node()`: Catch and gracefully handle errors

  - **Conditional Edges**:
    - After `route_node`: Branch based on `state.route`
    - After `sql_node`: Branch on `state.iteration < 2` (retry on SQL error)
    - Converge all paths into `generator_node`
    - Error path: Capture exceptions → `error_handling_node` → `generator_node`

  - **Graph Structure** (pseudocode):
    ```
    START → route_node
    
    route_node → [RAG_ROUTE: rag_node, SQL_ROUTE: sql_node, HYBRID_ROUTE: rag_node + sql_node]
    
    rag_node → generator_node
    sql_node → (error?) → [Yes: sql_correction_node → sql_node, No: generator_node]
    generator_node → END
    ```

### 3.3 Self-Refinement Loop for SQL Errors
- **`agents/sql_correction.py`**:
  - On SQL execution error:
    - Extract error message from DB
    - Construct corrective prompt: "Previous query failed: {error}. Generate corrected query."
    - Re-invoke LLM for correction (increment `state.iteration`)
    - Max 2 iterations per query (fail-safe)
  - Log all corrections for quality metrics

### 3.4 Generator Node (Final Response)
- **`agents/graph.py` → `generator_node()` function**:
  - Combine retrieved documents (RAG) + SQL results + user question
  - Construct comprehensive prompt with all context
  - Use LLM to synthesize natural, professional response
  - Ensure response directly answers the user's question
  - Include source citations (reference policy docs or data sources)

### 3.5 Verification
- [ ] Graph compiles without errors
- [ ] Test routing on 10+ queries (verify 100% accurate classification)
- [ ] End-to-end test: RAG query → answer, SQL query → answer, HYBRID query → answer
- [ ] Error handling: Gracefully recover from LLM API failures, SQL errors, empty results
- [ ] State transitions logged and auditable

---

## Phase 4: Evaluation & UI (RAGAS & Streamlit)
**Goal**: Build evaluation metrics and user-facing chat interface.
**Deliverables**: `evaluation/ragas_eval.py`, `ui/app.py`

### 4.1 RAGAS Evaluation Framework
- **`evaluation/ragas_eval.py`**:
  - Create evaluation dataset:
    - 15-20 ground-truth Q&A pairs covering RAG, SQL, and HYBRID scenarios
    - Include expected answers (gold standard)
  - Implement RAGAS metrics:
    - **Faithfulness**: Are answers grounded in retrieved docs?
    - **Answer Relevance**: Does answer address the question?
    - **Context Precision**: Is retrieved context relevant?
    - **Context Recall**: Did retrieval capture all necessary info?
  - Run evaluation on sample queries
  - Generate report: average scores, per-query breakdown, failure analysis
  - Output: JSON report saved to `evaluation/results.json`

- **Baseline**: Target scores ≥ 0.7 for all metrics (demonstrates production readiness)

### 4.2 Streamlit Chat Interface
- **`ui/app.py`** - Multi-feature chat app:
  - **Chat Interface**:
    - Text input for user queries
    - Real-time message display (user query + bot response)
    - Preserve conversation history in session state
    - Display thinking/routing info (which route was chosen)
  
  - **Context Display**:
    - Show retrieved documents (if RAG_ROUTE)
    - Show SQL query & results table (if SQL_ROUTE)
    - Show sources/citations
  
  - **Sidebar**:
    - Model selection (gpt-4, gpt-3.5-turbo, Claude, etc.)
    - Temperature/top_p sliders
    - Clear conversation button
    - View evaluation metrics (link to `evaluation/results.json`)
  
  - **Error Handling**:
    - Display user-friendly error messages
    - Log detailed errors server-side

### 4.3 Verification
- [ ] RAGAS evaluation script runs without errors
- [ ] All 4 RAGAS metrics computed successfully
- [ ] Average scores ≥ 0.7
- [ ] Streamlit app launches: `streamlit run ui/app.py`
- [ ] Chat functionality tested with 10+ queries
- [ ] Conversation history persists
- [ ] Error scenarios gracefully handled (empty results, API failures)

---

## Cross-Cutting Concerns (All Phases)

### Logging & Monitoring
- Use `python logging` for structured logs
- Log levels: DEBUG (ingestion), INFO (routing, queries), ERROR (failures)
- Include timestamps, query IDs, execution times
- Optional: Structured JSON logging with `pythonjsonlogger`

### Error Handling
- Implement try-catch in all LLM calls (timeout, rate-limit, API errors)
- Graceful fallbacks (e.g., keyword-based routing if LLM fails)
- User-facing error messages (no stack traces)
- Error recovery: Retry with exponential backoff for transient failures

### Testing Strategy
- **Unit Tests**: `tests/test_rag.py`, `tests/test_sql.py`, `tests/test_router.py`
- **Integration Tests**: `tests/test_graph.py` (test state transitions)
- **E2E Tests**: `tests/test_e2e.py` (full conversation flows)
- Target: ≥ 80% code coverage

### Caching & Optimization
- Cache embeddings (avoid re-computing for same documents)
- Cache LLM responses for identical queries (within time window)
- DB connection pooling
- Batch processing for multiple queries

### Documentation
- README.md: Project overview, setup instructions, usage examples
- Docstrings: Clear function/class documentation (Google style)
- API.md: Tool definitions, router logic, graph structure
- RESULTS.md: Evaluation results, performance metrics

---

## Deliverable Files Summary

| Phase | File | Purpose |
|-------|------|---------|
| 1 | `config.py` | Settings management |
| 1 | `data_generator.py` | Mock PDF & SQLite generation |
| 1 | `ingest.py` | Embedding pipeline |
| 2 | `rag/retriever.py` | Hybrid search + re-ranking |
| 2 | `sql_engine/schema_mapper.py` | Schema extraction |
| 2 | `sql_engine/text_to_sql.py` | LLM-based SQL generation |
| 2 | `tools/rag_tool.py` | RAG tool wrapper |
| 2 | `tools/sql_tool.py` | SQL tool wrapper |
| 3 | `agents/router.py` | Query routing logic |
| 3 | `agents/graph.py` | LangGraph state machine |
| 3 | `agents/prompts.py` | System prompts |
| 4 | `evaluation/ragas_eval.py` | RAGAS evaluation |
| 4 | `ui/app.py` | Streamlit interface |
| — | `main.py` | Entry point orchestrator |
| — | `pyproject.toml` | Dependencies |
| — | `README.md` | Project documentation |

---

## Estimated Timeline & Dependencies

**Sequential Dependencies** (bottlenecks):
- Phase 1 → Phase 2 → Phase 3 → Phase 4 (each phase blocks the next)
- Within Phase 2: `schema_mapper.py` can start in parallel with `retriever.py`
- Within Phase 3: `router.py` independent of LangGraph graph structure

**Estimated Effort**:
- Phase 1: 4-6 hours (data setup, config)
- Phase 2: 6-8 hours (RAG + SQL engines, testing)
- Phase 3: 8-10 hours (LangGraph complexity, debugging state transitions)
- Phase 4: 4-5 hours (RAGAS + UI, mostly integration)
- **Total**: ~25-30 hours

---

## Success Criteria

- ✅ All 13+ core Python files implemented with clean code structure
- ✅ RAGAS evaluation metrics ≥ 0.7 on validation dataset
- ✅ Streamlit app runs without errors, supports 10+ concurrent queries
- ✅ GitHub repo: Well-organized, clear commit history, professional README
- ✅ All dependencies in `pyproject.toml`, reproducible environment
- ✅ >80% test coverage with passing unit/integration tests
- ✅ Documentation: API.md, setup guide, usage examples
- ✅ Portfolio-ready: Demonstrates full-stack GenAI development (embedding, retrieval, LLM orchestration, eval, UI)

---

## Decision Log

1. **LLM Provider**: Default to OpenAI (gpt-4) for production, but abstract provider via LangChain for flexibility
2. **Embedding Model**: `all-MiniLM-L6-v2` (balance speed/quality, runs locally)
3. **Vector Store**: ChromaDB (serverless, no separate infrastructure needed)
4. **SQL Database**: SQLite (zero-setup, file-based, sufficient for portfolio demo)
5. **Router Strategy**: Start with LLM-based (flexible), fallback to keyword heuristics
6. **Evaluation Metric**: RAGAS (industry standard for RAG eval)
7. **UI Framework**: Streamlit (rapid development, professional appearance, zero DevOps)

---

## Known Constraints & Mitigation

| Constraint | Mitigation |
|-----------|-----------|
| LLM API rate limits | Implement caching, batch queries, use smaller models |
| Token limit for context | Summarize long documents, prioritize top-K results |
| SQL injection risk | Use parameterized queries, validate input |
| Performance at scale | Index optimization, result pagination, caching |
| Complex multi-step reasoning | Limit max iterations in refinement loop, provide clear prompts |
