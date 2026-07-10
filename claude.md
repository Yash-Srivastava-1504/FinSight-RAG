# FinSight RAG — Complete Project Documentation

> A Financial Intelligence Engine built on Retrieval-Augmented Generation (RAG) over SEC EDGAR filings.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Architecture Diagram](#2-architecture-diagram)
3. [Technology Stack](#3-technology-stack)
4. [Directory Structure](#4-directory-structure)
5. [Module Deep-Dives](#5-module-deep-dives)
6. [Data Flow — End-to-End](#6-data-flow--end-to-end)
7. [API Reference](#7-api-reference)
8. [Configuration and Environment Variables](#8-configuration-and-environment-variables)
9. [Running the Project](#9-running-the-project)
10. [Known Issues and Gotchas](#10-known-issues-and-gotchas)
11. [Design Decisions and Tradeoffs](#11-design-decisions-and-tradeoffs)

---

## 1. Project Overview

**FinSight RAG** is a production-grade RAG system that lets users ask natural-language questions over SEC EDGAR 10-K and 10-Q filings (annual and quarterly financial reports). It returns cited, fact-checked answers in under 3 seconds.

### Key Capabilities

| Feature | Details |
|---|---|
| **Query Types** | FACTUAL, COMPARATIVE, TREND, RISK (auto-classified) |
| **Retrieval** | Hybrid: Dense (ChromaDB) + Sparse (BM25) + RRF + Cross-Encoder Re-ranking |
| **LLM** | Configurable: HuggingFace (Qwen 72B default), Anthropic Claude, OpenAI GPT-4o |
| **Hallucination Detection** | 3-layer: NLI (BART-MNLI) + Number Attribution + Self-Consistency; scored 0-100 |
| **Upload and Ask** | Users can upload PDF/TXT/HTML/CSV and query their own documents |
| **UI** | Streamlit dashboard with 5 pages; dark glassmorphism theme |
| **API** | FastAPI REST with SSE streaming, rate limiting, CORS, input sanitization |
| **Database** | PostgreSQL (async SQLAlchemy) for filing records and query logs |
| **Vector Store** | ChromaDB with separate collections for 10-K, 10-Q, and uploads |

---

## 2. Architecture Diagram

```
User (Browser)
    |
    v
Streamlit UI (ui/app.py)  <- port 8501
    |  HTTP/REST
    v
FastAPI Backend (api/main.py)  <- port 8000
    |
    |-> /api/v1/query        -> query.py router
    |-> /api/v1/query/stream -> SSE streaming
    |-> /api/v1/compare      -> compare.py router
    |-> /api/v1/ingest       -> ingest.py router
    |-> /api/v1/upload       -> upload.py router
    |-> /api/v1/filings      -> filings_health.py router
    |-> /api/v1/health       -> filings_health.py router
         |
         |-- QueryClassifier (llm/query_classifier.py)
         |       Rule-based -> LLM fallback (FACTUAL/COMPARATIVE/TREND/RISK)
         |
         |-- HybridRetriever (retrieval/hybrid_retriever.py)
         |       DenseRetriever     -> ChromaDB cosine search (top-20)
         |       BM25Retriever      -> BM25 keyword search (top-20)
         |       RRF Fusion         -> Merge and fuse results
         |       CrossEncoderReranker -> Re-rank to top-5
         |       apply_all_boosts   -> Financial keyword + recency + section boost
         |
         |-- FinSightChain (llm/chains.py)
         |       format_context()   -> Chunk -> readable context string
         |       Prompt Templates   -> FACTUAL/COMPARATIVE/TREND/RISK
         |       LLM (get_llm())    -> HuggingFace / Anthropic / OpenAI
         |
         |-- CompositeHallucinationScorer (hallucination/scorer.py)
                 NLI Scorer         -> BART-MNLI entailment check
                 Attribution Scorer -> Number cross-referencing
                 Consistency Scorer -> Multi-sample agreement

External Services:
    SEC EDGAR API  <- ingestion/edgar_client.py
    ChromaDB       <- embeddings/chroma_store.py  (./data/chromadb)
    PostgreSQL     <- db/connection.py
    HuggingFace    <- embeddings/minilm_embedder.py (all-MiniLM-L6-v2)
```

---

## 3. Technology Stack

| Layer | Technology | Details |
|---|---|---|
| LLM Framework | LangChain 0.3+ (LCEL) | Chains, prompt templates, output parsers |
| LLM Providers | HuggingFace (default), Anthropic, OpenAI | Switchable via LLM_PROVIDER env var |
| Default LLM | Qwen/Qwen2.5-72B-Instruct | Via HuggingFace Inference API |
| Embeddings | all-MiniLM-L6-v2 (384-dim) | Sentence-transformers; local inference |
| Vector DB | ChromaDB 0.5+ | 3 collections: 10-K, 10-Q, uploads |
| Sparse Search | rank_bm25 | Built at startup from all ChromaDB chunks |
| Re-ranking | cross-encoder/ms-marco-MiniLM-L-6-v2 | HuggingFace sentence-transformers |
| API | FastAPI + Uvicorn | Async, OpenAPI docs at /docs |
| UI | Streamlit 1.33+ | Multi-page, dark theme |
| Database | PostgreSQL (async SQLAlchemy 2.0) | SQLite fallback via aiosqlite |
| Hallucination NLI | facebook/bart-large-mnli | BART zero-shot classification |
| Document Parsing | BeautifulSoup4, pdfplumber, PyMuPDF | HTML/PDF/TXT/CSV |
| Rate Limiting | slowapi | 60 requests/min per IP |
| Chunking | LangChain RecursiveCharacterTextSplitter | 1000 chars, 200 overlap |

---

## 4. Directory Structure

```
FinSight-RAG/
|
|-- api/                        # FastAPI application
|   |-- main.py                 # App factory: CORS, rate limit, middleware, router registration
|   |-- schemas.py              # Pydantic request/response models
|   |-- routers/
|       |-- query.py            # POST /query, POST /query/stream
|       |-- compare.py          # POST /compare
|       |-- ingest.py           # POST /ingest
|       |-- upload.py           # POST /upload, POST /upload/query
|       |-- filings_health.py   # GET /filings, GET /health, GET /metrics
|
|-- llm/                        # LLM layer
|   |-- llm_client.py           # Factory: returns HuggingFace/Anthropic/OpenAI LLM
|   |-- prompts.py              # 4 prompt templates + format_context()
|   |-- chains.py               # FinSightChain: invoke() + stream()
|   |-- query_classifier.py     # Rule-based + LLM query classification
|   |-- compare_chain.py        # ComparisonEngine: parallel async retrieval
|   |-- delta_calculator.py     # Numeric delta/% change extraction from LLM output
|
|-- retrieval/                  # Retrieval pipeline
|   |-- hybrid_retriever.py     # HybridRetriever: orchestrates all 5 stages
|   |-- dense_retriever.py      # Dense retrieval via ChromaDB query
|   |-- bm25_retriever.py       # BM25 sparse retrieval (rank_bm25)
|   |-- rrf_fusion.py           # Reciprocal Rank Fusion merge algorithm
|   |-- cross_encoder.py        # CrossEncoderReranker (ms-marco-MiniLM)
|   |-- scoring.py              # Financial keyword + recency + section boosting
|
|-- embeddings/                 # Embedding + vector store layer
|   |-- chroma_store.py         # ChromaStore: 3 collections, HNSW cosine
|   |-- minilm_embedder.py      # Singleton embedder: all-MiniLM-L6-v2
|   |-- finbert_embedder.py     # Alternative: FinBERT (financial domain)
|   |-- indexer.py              # Indexer: calls embedder -> chroma_store.add_chunks()
|
|-- ingestion/                  # SEC EDGAR ingestion pipeline
|   |-- pipeline.py             # IngestionPipeline: orchestrates fetch->parse->chunk->index
|   |-- edgar_client.py         # EdgarClient: SEC EDGAR API + filing downloader
|   |-- parser.py               # FilingParser: HTML->sections (Item 1, 1A, 7, 8, etc.)
|   |-- chunker.py              # DocumentChunker: primary + child chunks with metadata
|   |-- upload_parser.py        # UploadParser: handles user-uploaded files
|
|-- hallucination/              # Hallucination detection
|   |-- scorer.py               # CompositeHallucinationScorer: NLI + attribution + consistency
|   |-- nli_scorer.py           # NLI entailment via BART-MNLI
|   |-- consistency_checker.py  # Self-consistency via multiple LLM samples
|
|-- db/                         # Database layer
|   |-- connection.py           # Async SQLAlchemy engine, session factory, create_tables()
|   |-- models.py               # Filing, QueryLog, HallucinationLog ORM models
|
|-- ui/
|   |-- app.py                  # Streamlit multi-page dashboard (579 lines)
|
|-- scripts/
|   |-- setup.py                # One-time setup: env, dirs, DB tables, ChromaDB collections
|   |-- ingest_demo.py          # CLI: ingest AAPL/MSFT/JPM for demo
|
|-- tests/                      # pytest tests
|   |-- evaluation/
|       |-- ragas_eval.py       # RAGAS evaluation on golden 50-question dataset
|
|-- data/
|   |-- raw/                    # Downloaded SEC filing HTML files
|   |-- chromadb/               # ChromaDB persistent storage (SQLite)
|
|-- .env                        # Local environment variables (never commit)
|-- .env.example                # Template for .env
|-- requirements.txt            # All Python dependencies
|-- pytest.ini                  # pytest configuration
```

---

## 5. Module Deep-Dives

### 5.1 `llm/prompts.py` — Prompt Templates

**CRITICAL FILE for answer quality.** Contains 4 `ChatPromptTemplate` instances and `format_context()`.

The SYSTEM_PREAMBLE has 8 strict rules (citation, no hallucination, exact numbers):
- FACTUAL_TEMPLATE: Single doc Q&A with source citations
- COMPARATIVE_TEMPLATE: Side-by-side metrics with % differences
- TREND_TEMPLATE: YoY % changes, trajectory, inflection points
- RISK_TEMPLATE: Risk categories, severity, mitigating factors

**`format_context(chunks, max_tokens=8000)`** — Formats retrieved chunks into a context string:
- Headers: `SOURCE [chunk_id] — TICKER FILING_TYPE FYyear | Section (relevance: X.XXX)`
- Truncates at max_tokens * 4 characters
- Used by both `chains.py` (invoke/stream) and `compare_chain.py`

**FIXED ISSUE**: Previously, the prompts instructed the LLM to include raw chunk IDs like
`[AAPL_2022_10K_item_8_fin_chunk_808_ab648a3f]` in the answer text. These ugly internal IDs
appeared verbatim in the user-facing response. The fix updated prompts to use readable source
labels (e.g., `[AAPL 10-K FY2022]`) and added regex stripping in `ui/app.py`.

### 5.2 `retrieval/hybrid_retriever.py` — 5-Stage Pipeline

```
Stage 1: Dense Retrieval (ChromaDB, top-20)
    all-MiniLM-L6-v2 -> cosine similarity -> metadata filter (ticker/year/section)
Stage 2: Sparse BM25 (top-20)
    BM25 index built at startup from ALL chunks in ChromaDB
Stage 3: RRF Fusion
    rrf_alpha=0.7 (env: RRF_ALPHA) -> merge dense + sparse rankings
Stage 4: Cross-Encoder Re-ranking (top-5)
    ms-marco-MiniLM-L-6-v2 -> query-document relevance scoring
    Graceful fallback: if cross-encoder fails -> use RRF results
Stage 5: Financial Boosting
    +boost for financial keywords in query
    +boost for recent years
    +boost for high-priority sections (item_7, item_8, item_1a)
```

IMPORTANT: The BM25 index is built ONCE at startup via `_get_services()` in `query.py` using
`lru_cache(maxsize=1)`. New ingestions require an API restart to refresh BM25.

### 5.3 `ingestion/chunker.py` — Chunk ID Format

Chunk IDs are generated by `_generate_chunk_id()`:

```python
base = f"{ticker}_{year}_{filing_type}_{section}_{chunk_index}"
hash_suffix = hashlib.md5(base.encode()).hexdigest()[:8]
return f"{ticker}_{year}_{filing_type.replace('-', '')}_{section[:10]}_chunk_{chunk_index}_{hash_suffix}"
```

Example: `AAPL_2022_10K_item_8_fin_chunk_808_ab648a3f`
- ticker = AAPL
- year = 2022
- filing_type = 10K (hyphens removed)
- section[:10] = item_8_fin (first 10 chars of section name)
- chunk_index = 808
- hash_suffix = ab648a3f (MD5 of base string)

Child chunks: `{parent_chunk_id}_child_{j}`

### 5.4 `hallucination/scorer.py` — Composite Score

CompositeHallucinationScorer.score(answer, source_chunks, query) returns:
- composite_score: 0-100
- confidence_level: "HIGH" | "MEDIUM" | "LOW"
- nli_score, attribution_score, consistency_score

Scoring weights:
- NLI (BART-MNLI): 40% weight
- Attribution: 40% weight
- Consistency: 20% weight

Thresholds:
- >= 80: HIGH (green badge)
- >= 60: MEDIUM (yellow badge)
- <  60: LOW (red badge, flagged for review)

### 5.5 `embeddings/chroma_store.py` — Collections

| Collection | Filing Type | HNSW Space |
|---|---|---|
| collection_10k | 10-K annual filings | cosine |
| collection_10q | 10-Q quarterly filings | cosine |
| collection_uploads | User-uploaded docs | cosine |

Metadata stored per chunk: ticker, year, filing_type, section, chunk_index, char_start,
char_end, parent_chunk_id, chunk_type, accession_number.

`get_all_chunks()` is called at startup to build BM25 index.
`query_uploads()` filters by session_id for isolation.

### 5.6 `api/routers/query.py` — Services Singleton

All expensive ML model initializations happen once via `@lru_cache(maxsize=1)` on `_get_services()`:
- ChromaStore instantiation
- HybridRetriever (loads dense + cross-encoder models)
- BM25 index build (fetches all chunks from ChromaDB)
- QueryClassifier (loads LLM)
- FinSightChain
- CompositeHallucinationScorer (loads BART-MNLI)

First request after startup will be slow (30-120 seconds for model loading). Subsequent requests are fast.

### 5.7 `db/connection.py` — Database

- Uses aiosqlite for async SQLite (lightweight local dev)
- Can be configured to use PostgreSQL via DATABASE_URL in .env
- create_tables() is called at FastAPI startup via lifespan event
- Session factory: async_sessionmaker with expire_on_commit=False

### 5.8 `ingestion/parser.py` — SEC Filing Sections

The FilingParser.parse_html() method extracts these named sections from 10-K/10-Q HTML:

| Section Key | Content |
|---|---|
| item_1_business | Business description |
| item_1a_risk_factors | Risk factors |
| item_7_mda | Management Discussion and Analysis |
| item_8_financial | Financial statements |
| item_9a_controls | Internal controls |

---

## 6. Data Flow — End-to-End

### 6.1 Ingestion Flow

```
CLI: python scripts/ingest_demo.py --tickers AAPL --years 2022
    |
    v
IngestionPipeline.run_single("AAPL", "10-K", [2022])
    |
    |--1-- EdgarClient.get_filings_metadata() -> SEC EDGAR submissions API
    |           https://data.sec.gov/submissions/CIK{cik}.json
    |
    |--2-- Deduplication check: is_already_ingested(accession_number)
    |
    |--3-- EdgarClient.download_filing() -> downloads HTML to ./data/raw/
    |
    |--4-- FilingParser.parse_html(file_path) -> extracts sections dict
    |           BeautifulSoup -> identifies Item headers -> splits text
    |
    |--5-- DocumentChunker.chunk_filing(meta, parsed) -> list[DocumentChunk]
    |           Primary chunks: 1000 chars, 200 overlap
    |           Child chunks: 256 chars (linked to parent via parent_chunk_id)
    |
    |--6-- Indexer.index_chunks(chunk_dicts, filing_type)
    |           MiniLM embedder.embed(texts) -> 384-dim vectors
    |           ChromaStore.add_chunks(chunks, embeddings, filing_type)
    |
    |--7-- IngestionPipeline.save_filing_record() -> PostgreSQL Filing record
```

### 6.2 Query Flow (POST /api/v1/query)

```
User Query: "What was Apple's deferred revenue in 2022?"
    |
    v
QueryClassifier.classify(query)
    -> query_type="FACTUAL", tickers=["AAPL"], years=[2022]
    |
    v
HybridRetriever.retrieve(query, tickers=["AAPL"], years=[2022])
    Dense: ChromaDB query with metadata filter {ticker: "AAPL", year: "2022"}
    Sparse: BM25 search (filtered by ticker/year in results)
    RRF Fusion: merge dense + sparse
    CrossEncoder: rerank top-20 -> top-5
    Financial boost: score adjustment
    -> chunks: list[dict] (top-5 most relevant)
    |
    v
format_context(chunks) -> context string with SOURCE headers
    |
    v
FACTUAL_TEMPLATE + LLM.invoke({context, question})
    -> answer: str (with readable [TICKER FILING_TYPE FYyear] source labels)
    |
    v
CompositeHallucinationScorer.score(answer, chunks, query)
    -> hallucination_score: 85.3, confidence_level: "HIGH"
    |
    v
QueryResponse {answer, sources, hallucination_score, confidence_level, ...}
    |
    v
UI: strips any residual [citation] brackets from answer, renders glass card
    Source Citations expander shows readable chip labels
```

---

## 7. API Reference

### POST `/api/v1/query`

Request:
```json
{
  "query": "string (3-2000 chars)",
  "tickers": ["AAPL", "MSFT"],
  "years": [2022, 2023],
  "filing_types": ["10-K"],
  "top_k": 5,
  "enable_hallucination_check": true
}
```

Response:
```json
{
  "answer": "string",
  "sources": [{"chunk_id": "...", "section": "...", "text": "...",
               "ticker": "AAPL", "year": 2022, "filing_type": "10-K",
               "relevance_score": 0.8234}],
  "hallucination_score": 85.3,
  "confidence_level": "HIGH",
  "query_type": "FACTUAL",
  "latency_ms": 1243,
  "query_id": "uuid"
}
```

### POST `/api/v1/query/stream`

Same request body. Returns SSE stream:
```
data: {"stage": "retrieval", "chunks": 5}
data: {"stage": "generation"}
data: {"token": " Apple"}
data: {"stage": "done"}
```

### POST `/api/v1/ingest`

```json
Request: {"ticker": "AAPL", "years": [2022, 2023], "filing_types": ["10-K"]}
Response: {"status": "ok", "ticker": "AAPL", "filings_processed": 2, "chunks_indexed": 4821, "errors": []}
```

### POST `/api/v1/upload`

Multipart form: file field. Supported: PDF, TXT, HTML, CSV (max 20 MB).

```json
Response: {"status": "ok", "session_id": "uuid", "filename": "report.pdf",
           "chunks_indexed": 123, "doc_preview": "first 300 chars..."}
```

### GET `/api/v1/health`

```json
{"status": "healthy", "chromadb": {"status": "healthy"},
 "llm": {"status": "healthy"}, "database": {"status": "healthy"}, "version": "1.0.0"}
```

---

## 8. Configuration and Environment Variables

Key variables in `.env` (see `.env.example` for full list):

| Variable | Default | Description |
|---|---|---|
| LLM_PROVIDER | huggingface | huggingface, anthropic, or openai |
| HF_MODEL_ID | Qwen/Qwen2.5-72B-Instruct | HuggingFace model ID |
| HUGGINGFACEHUB_API_TOKEN | (required) | Required for HuggingFace provider |
| ANTHROPIC_API_KEY | (required) | Required for Anthropic provider |
| ANTHROPIC_MODEL | claude-3-5-sonnet-20241022 | Anthropic model ID |
| OPENAI_API_KEY | (required) | Required for OpenAI provider |
| OPENAI_MODEL | gpt-4o-2024-11-20 | OpenAI model ID |
| DATABASE_URL | SQLite async | PostgreSQL connection string |
| CHROMADB_PERSIST_DIR | ./data/chromadb | ChromaDB storage path |
| RERANK_TOP_K | 5 | Final number of chunks to return |
| RRF_ALPHA | 0.7 | Weight: 0=sparse only, 1=dense only |
| ALLOWED_ORIGINS | http://localhost:8501,... | CORS allowed origins |
| LOG_LEVEL | info | Uvicorn log level |

---

## 9. Running the Project

```powershell
# Activate virtual environment (CRITICAL - always use .venv not venv)
.\.venv\Scripts\Activate.ps1

# Or run directly without activating:
.\.venv\Scripts\python scripts/setup.py
.\.venv\Scripts\python scripts/ingest_demo.py --tickers AAPL MSFT JPM --years 2022 2023
.\.venv\Scripts\uvicorn api.main:app --reload
.\.venv\Scripts\streamlit run ui/app.py
```

Startup Sequence (order matters):
1. Run setup.py once (creates DB tables + ChromaDB collections)
2. Ingest at least one filing with ingest_demo.py
3. Start uvicorn (API backend, port 8000)
4. Start streamlit (UI frontend, port 8501)

First Query Warning: The first query after uvicorn starts will be slow (30-120 seconds) because
ML models load lazily. Subsequent queries are fast (~1-3 seconds).

---

## 10. Known Issues and Gotchas

### Chunk IDs Showing in Answer Text (FIXED)
Previously the LLM was instructed to include raw internal IDs like
`[AAPL_2022_10K_item_8_fin_chunk_808_ab648a3f]` in answers. Fix: prompts now use readable
labels and ui/app.py strips any residual citation brackets before display.

### BM25 Index Not Updated After New Ingestion
The BM25 index is built once at startup via lru_cache. After ingesting new filings, the BM25
index won't include them until the API server restarts.
Workaround: Restart uvicorn after ingesting new documents.

### Virtual Environment Path
The venv is at `.venv/` (with a dot), NOT `venv/`. Running `./venv/Scripts/activate` fails.
Fix: Always use `.\.venv\Scripts\Activate.ps1` on Windows.

### First Request Latency
The first request triggers lazy loading of all ML models (MiniLM, cross-encoder, BART-MNLI).
This can take 30-120 seconds. All subsequent requests are fast.

---

## 11. Design Decisions and Tradeoffs

### Why Separate Collections per Filing Type?
10-K (annual) and 10-Q (quarterly) have different section structures. Separate collections allow
metadata filtering scoped to collection, targeted queries, and independent HNSW index tuning.

### Why Hybrid Retrieval (Dense + BM25)?
Dense-only fails on exact number queries (e.g., "$383.3 billion"). BM25-only fails on semantic
similarity (synonyms, paraphrases). RRF is better than simple score averaging for heterogeneous rankers.

### Why Child Chunks?
Child chunks (256 chars) are indexed for retrieval precision. When a child chunk is retrieved,
the parent (1024 chars) provides full context to the LLM. This implements the "small-to-big"
retrieval pattern.

### Why Lazy Service Loading?
`@lru_cache` on `_get_services()` prevents import-time model loading. Uvicorn starts in < 2
seconds; models load on first request. All requests share the same model instances (memory efficiency).

### Why format_context() Includes SOURCE Headers?
Provides LLM with chunk metadata inline with text. Enables citation accuracy. relevance_score in
header helps LLM weight information appropriately.

