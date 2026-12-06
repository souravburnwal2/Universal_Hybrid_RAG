# Enterprise Retail Hybrid Agentic Assistant

An enterprise-grade, multi-modal Agentic RAG & Analytics solution powered by **LangGraph**, **OpenAI** (`gpt-4o-mini` & `text-embedding-3-small`), **DuckDB** (in-process OLAP + BM25 FTS), **ChromaDB** (vector search), **FlashRank** (local CPU cross-encoder reranking), and **NeonDB PostgreSQL** (persistent multi-turn checkpointing).

---

## 🏛️ Architecture Overview

The system combines structured SQL analytics and unstructured document RAG in a single-pass concurrent pipeline:

- **Arbitrary Excel Ingestion**: Uses Rust **Calamine** (`python-calamine`) for fast parsing, auto-cleans headers and dirty currency/percentage strings, stores tables in **DuckDB** (`analytics.duckdb`) with `_table_catalog` metadata, and indexes free-text columns in **ChromaDB** (`excel_free_text`) + DuckDB BM25 FTS.
- **Arbitrary PDF Ingestion**: Uses **PyMuPDF** + **RapidOCR** (ONNX Runtime) with a two-step page classifier (digital text, digital tables, scanned/vector OCR, sparse) and structure-aware chunking (atomic Markdown tables, bullet binding, and document/section/page breadcrumbs) into **ChromaDB** (`retail_handbook`) and DuckDB `_pdf_catalog`.
- **Hybrid Search & Reranking**: Combines Dense vector similarity (`text-embedding-3-small`) + Lexical **BM25** (`rank_bm25`) via **Reciprocal Rank Fusion (RRF)**, followed by **FlashRank** (`ms-marco-TinyBERT-L-2-v2` ONNX cross-encoder) to prune context to the highest-relevance passages.
- **Typo-Resilient Schema Linking**: Dynamically ranks and injects only relevant table schema cards into the Planner prompt using multi-signal scoring + `difflib.SequenceMatcher` fuzzy matching.
- **Two-Tier Security & PII Engine**:
  - **Tier 1 (<1 ms)**: Deterministic regex scanner for greetings fast-track, profanity/abusive language (`INAPPROPRIATE_LANGUAGE`), prompt injection, and destructive SQL.
  - **Tier 2**: Semantic intent classifier (`VALID_BUSINESS_QUERY`, `PROMPT_INJECTION`, `OUT_OF_SCOPE`, `INAPPROPRIATE_LANGUAGE`) plus ephemeral PII tokenization/de-tokenization (`pii_engine.py`).
- **Persistent Multi-Turn Memory**: LangGraph `PostgresSaver` backed by **NeonDB** (`psycopg_pool` with pre-flight socket health checks, TCP keepalives, and fast DNS caching).
- **Observability & Evaluation**: Automatic **LangSmith** tracing (`LANGCHAIN_TRACING_V2`), **Confident AI / DeepEval** spans, and a 6-track 71-case Golden Benchmark suite (`eval_golden_data_automation/benchmark_runner.py`).

---

## 📁 Project Structure

```text
POC_1/
├── src/
│   ├── config.py                     # Pydantic Settings & LangSmith env propagation
│   ├── core/
│   │   ├── logging.py                # Dual loggers (bot activity & retrieval audit)
│   │   ├── observability.py          # DeepEval / Confident AI tracing integration
│   │   ├── hybrid_search.py          # Dense + BM25 + Reciprocal Rank Fusion (RRF)
│   │   └── reranker.py               # FlashRank (ms-marco-TinyBERT-L-2-v2) CPU reranker
│   ├── models/
│   │   └── schemas.py                # FinalAgentResponse, GuardrailResult, API models
│   ├── db/
│   │   ├── duckdb_client.py          # Thread-safe DuckDB read connection pool
│   │   ├── sqlite_client.py          # Legacy SQLite client & readiness check
│   │   ├── chroma_client.py          # ChromaDB persistent client & OpenAI embeddings
│   │   ├── excel_engine.py           # Calamine Excel ingestion & _table_catalog
│   │   ├── excel_vector_engine.py    # Free-text indexing, MMR, & DuckDB hydration
│   │   ├── pdf_engine.py             # PyMuPDF + RapidOCR + structure-aware chunking
│   │   ├── schema_linker.py          # Dynamic fuzzy schema linker
│   │   ├── postgres_checkpointer.py  # NeonDB PostgresSaver pool & DNS fallback
│   │   ├── validation.py             # SQLGlot AST read-only SQL sanitizer
│   │   └── ingest.py                 # Startup ingestion coordinator
│   ├── tools/
│   │   ├── duckdb_tools.py           # execute_duckdb_query
│   │   ├── chroma_tools.py           # search_policy_handbook (Hybrid + FlashRank)
│   │   ├── excel_vector_tools.py     # search_excel_free_text
│   │   └── batch_semantic_tools.py   # aggregate_free_text_semantics (Map-Reduce)
│   ├── agent/
│   │   ├── state.py                  # AgentState TypedDict
│   │   ├── prompts.py                # Planner & Synthesizer prompts
│   │   ├── guardrails.py             # Tier 1 & Tier 2 input guardrails
│   │   ├── pii_engine.py             # Ephemeral PII tokenization & redaction
│   │   ├── nodes.py                  # LangGraph nodes & concurrent tool execution
│   │   └── graph.py                  # Compiled StateGraph & SafeCompiledAgent
│   └── api/
│       └── routes.py                 # FastAPI REST & SSE streaming endpoints
├── eval_golden_data_automation/      # 6-Track Golden Benchmark runner
├── tests/                            # Unit & integration tests
├── Data/                             # Source Excel & PDF files
├── logs/                             # Runtime & retrieval audit logs
├── streamlit_app.py                  # Interactive Streamlit UI (Chat, Diagrams, Logs)
├── main.py                           # Unified entrypoint (CLI, FastAPI, Reindex)
├── requirements.txt                  # Production dependencies
├── .env.example                      # Environment variable template
└── README.md                         # Documentation
```

---

## 🚀 Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)
Copy `.env.example` to `.env` and fill in your credentials:
```env
# OpenAI Configuration (Primary)
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

# Optional Fallback / Groq Cloud
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant

# PostgreSQL Checkpointer (NeonDB)
DATABASE_URL=postgresql://user:password@ep-name.region.aws.neon.tech/neondb?sslmode=require
DATABASE_URL_POOLED=postgresql://user:password@ep-name-pooler.region.aws.neon.tech/neondb?sslmode=require

# DeepEval / Confident AI Observability
CONFIDENT_AI_API_KEY=your_confident_ai_api_key_here

# LangSmith Observability & Tracing (auto-enabled when API key is provided)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=retail-hybrid-rag
```

### 3. Run the Application

#### Option A: Streamlit Web UI (Recommended)
```bash
streamlit run streamlit_app.py
```

#### Option B: Production FastAPI REST API Server
```bash
python main.py --serve
```
Interactive Swagger docs are available at: **`http://localhost:8000/docs`**

#### Option C: Interactive Terminal CLI
```bash
python main.py
```

#### Option D: Force Reindex
```bash
python main.py --reindex
```

---

## 📡 API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/chat` | Synchronous Q&A returning structured `ChatResponse` (`summary`, `data`, `recommended_actions`). |
| `POST` | `/chat/stream` | Real-time Server-Sent Events (`text/event-stream`) streaming output chunks. |
| `POST` | `/upload/excel` | Upload `.xlsx` / `.xls` files for dynamic DuckDB + ChromaDB ingestion. |
| `POST` | `/upload/pdf` | Upload `.pdf` files for PyMuPDF/RapidOCR extraction and structure-aware chunking. |
| `GET` | `/health` | Readiness probe checking SQLite, DuckDB `_table_catalog`, and ChromaDB status. |
| `POST` | `/reindex` | Triggers asynchronous background re-indexing of `Data/`. |

### Example `POST /chat` Contract
**Request:**
```json
{
  "query": "What is the policy for defective electronics returns and what is total sales revenue?",
  "session_id": "session_123"
}
```

**Response:**
```json
{
  "success": true,
  "session_id": "session_123",
  "response": {
    "summary": "...",
    "data": {
      "total_revenue": 222141.95
    },
    "recommended_actions": [
      "Review return authorization SLAs for defective electronics."
    ]
  }
}
```

---

## 🧪 Running Tests & Benchmarks

```bash
# Run unit tests
python -m unittest discover -s tests

# Run the 6-track Golden Benchmark
python eval_golden_data_automation/benchmark_runner.py
```
