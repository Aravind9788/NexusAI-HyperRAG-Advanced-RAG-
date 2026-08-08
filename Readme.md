# Nexus Advanced RAG

[![Deployed on Azure](https://img.shields.io/badge/Deployed_on-Azure_VM-0089D6?style=for-the-badge&logo=microsoft-azure&logoColor=white)](https://www.mynexusai.tech)
[![Domain](https://img.shields.io/badge/Domain-.tech-4CAF50?style=for-the-badge)](https://www.mynexusai.tech)
[![Next.js](https://img.shields.io/badge/Next.js-16.2.6-black?style=for-the-badge&logo=next.js&logoColor=white)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-VectorDB-DC244C?style=for-the-badge)](https://qdrant.tech/)
[![Redis](https://img.shields.io/badge/Redis-Memory_Cache-DC382D?style=for-the-badge&logo=redis&logoColor=white)](https://redis.io/)

**Nexus** is a production-grade, multi-tenant Retrieval-Augmented Generation (RAG) platform built for precision and structural safety. It lets multiple users isolate their data into dedicated workspaces and query large document pools with zero cross-user leakage and rigorous anti-hallucination guardrails.

The core pipeline combines **LlamaParse agentic document parsing**, a **Hybrid Search Framework** (Qdrant dense vectors + BM25 lexical), **local Cross-Encoder Reranking** via FlashRank, **Redis-backed conversation memory**, and a **Deterministic Math Interceptor** — all enforced behind strict `user_id + session_id` tenant isolation.

🔗 **Live Platform:** [www.mynexusai.tech](https://www.mynexusai.tech)  
☁️ **Infrastructure:** Azure Virtual Machine · GitHub Student Developer Pack · Custom `.tech` domain

---

## Features

| | Feature | Description |
|---|---|---|
| 🔐 | **Multi-Tenant Isolation** | Every chunk is permanently scoped to a `user_id` + `session_id` compound index across Qdrant, BM25, and SQLite. Zero cross-user leakage by design. |
| 📄 | **LlamaParse Agentic Parsing** | Documents are uploaded to LlamaCloud and parsed at the `agentic` tier, producing structured markdown with accurate table, heading, and layout preservation. |
| 🧠 | **Hybrid Search** | Merges Qdrant dense vector embeddings (Azure `text-embedding-3-large`, 3072-dim) with BM25 lexical search to capture both semantic context and exact alphanumeric tokens. |
| ⚡ | **Cross-Encoder Reranking** | Local `FlashRank` model (`ms-marco-MiniLM-L-12-v2`) reranks all merged candidates by absolute contextual relevance, filtered at a configurable threshold (`>= 0.3`), keeping only the top 6. |
| ✍️ | **Query Rewriter** | Rewrites follow-up queries into standalone retrieval queries — resolving coreferences, fixing typos, expanding abbreviations — using the last 6 turns of history. Generates up to 3 semantic variants to maximise recall. |
| 🗂️ | **Markdown-Aware Chunking** | Three-stage chunker: heading-level section splitting → concept-level splitting → recursive size splitting with 200-token overlap. Preserves section titles and detects table vs. text content type per chunk. |
| 💾 | **Redis Conversation Memory** | Per-session dialogue history stored in Redis with configurable TTL and a max-history cap, enabling coherent multi-turn conversations without database overhead. |
| 👁️ | **Multimodal Vision Ingestion** | Image files (`.jpg`, `.png`, `.webp`, `.bmp`, `.tiff`) are automatically routed to a dedicated vision handler instead of the text pipeline. |
| 🧮 | **Deterministic Math Handler** | Intercepts computational queries and solves them via code execution, eliminating LLM arithmetic errors entirely. |
| 📎 | **Source Citations** | Every response includes structured source references: file name, page number, and chunk ID — traceable back to the exact document passage. |
| 🎨 | **Modern Frontend** | Next.js 16 (App Router), React 19, Tailwind CSS v4, Framer Motion, and Shadcn UI for real-time, responsive interactions. |

---

## Tech Stack

### Frontend

| Layer | Technology |
|---|---|
| Framework | Next.js `16.2.6` · React `19.2.4` |
| Data Fetching | TanStack React Query `^5.100.14` · Axios `^1.16.1` |
| UI & Animation | Tailwind CSS `^4` · Framer Motion `^12.40.0` · Radix UI · Lucide Icons |

### Backend

| Layer | Technology |
|---|---|
| API Server | FastAPI (async) with `CORSMiddleware` |
| Document Parsing | LlamaParse via LlamaCloud SDK (`agentic` tier, markdown output) |
| Vector Database | Qdrant (local disk mode) · Azure `text-embedding-3-large` (3072-dim) |
| Lexical Search | `bm25s` — pure Python BM25, per-session file-backed index |
| Conversation Memory | Redis · configurable TTL + max history cap |
| Session Metadata | SQLite with WAL mode, foreign key constraints, thread-write locking |
| Reranker | `FlashRank` (`ms-marco-MiniLM-L-12-v2`) — local Cross-Encoder inference |
| LLM | Azure OpenAI GPT-4o (`temperature=0`) |

---

## Architecture

### Ingestion Pipeline

```
File Upload
    │
    ├── Image? (.jpg .png .webp .bmp .tiff)
    │       └──► Vision Handler
    │               └── analyze_visual_document()
    │                       │
    │                       ▼
    │               [Metadata Enrichment]
    │               { user_id, session_id,
    │                 source_file, chunk_id }
    │
    └── Document? (.pdf .docx .txt ...)
            │
            ▼
    [LlamaParse — agentic tier]
    · Upload file to LlamaCloud
    · Parse to structured markdown pages
    · Each page → LangChain Document
    · Metadata: source_file, page_number,
                llama_file_id
            │
            ▼
    [MarkdownChunker — 3-stage]
    Stage 1: Split by markdown headings (H1–H6)
    Stage 2: Concept-level split within sections
             (numbered lists, named data structures)
    Stage 3: Recursive paragraph + sliding-window split
             max_chunk=1200 chars · overlap=200 · min=120
    · Tags each chunk: section_title, content_type
            │
            ▼
    [Metadata Enrichment — _attach_global_metadata()]
    · user_id, session_id (tenant isolation)
    · source_file, global_chunk_id
            │
            ├─────────────────────────────┐
            ▼                             ▼
    [Qdrant VectorDB]             [BM25 Lexical Index]
    · Azure embedding (3072-dim)  · bm25s tokenize + index
    · Upsert with deterministic   · Append-safe: reloads
      UUID point IDs                existing docs, rebuilds
    · Cosine similarity             corpus, saves to disk
            │                             │
            └──────────────┬──────────────┘
                           ▼
                 [SQLite Session Sync]
                 UPDATE doc_count,
                        chunk_count
```

### Query Pipeline

```
User Query
    │
    ▼
[Session Isolation Check]
· nexus_session_store.get_session_for_user()
· 404 if user_id / session_id mismatch
    │
    ▼
[Redis Memory — get last N turns]
· MEMORY_MAX_HISTORY_MESSAGES cap
· MEMORY_SESSION_TTL_SECONDS expiry
    │
    ▼
[Intent Classifier]
    ├── OUT_OF_SCOPE
    │       └──► "I couldn't find that in the uploaded documents."
    ├── ANSWER_TRANSFORM  ("summarize that", "make it shorter")
    │       └──► get_last_assistant_message() from Redis
    │            └──► Azure OpenAI  (no retrieval)
    └── RAG_QUERY
            │
            ▼
    [NexusQueryRewriter]
    ├── _is_simple_query()?  (≤4 words + clear keyword)
    │       └──► use as-is  (skip LLM call)
    └── Complex / follow-up query
            ▼
        rewrite_query()
        · Last 6 turns from Redis history
        · Typo fix, abbreviation expand,
          coreference resolution
        · temperature=0, max_tokens=120
            ▼
        expand_query_variants()
        · 3 semantic retrieval variants
        · Returns JSON array, markdown-fence stripped
        · Safety cap: max 4 variants total
            │
    ┌───────┴────────┐
    ▼                ▼
[Qdrant Dense]  [BM25 Lexical]
 Multi-query     Multi-query
 top_k=12        top_k=12
 WHERE           WHERE
 user_id AND     user_id AND
 session_id      session_id
    │                │
    └───────┬────────┘
            ▼
    [_merge_candidates()]
    · Unique key: (user_id, session_id, chunk_id)
    · Score: max(dense_score, bm25_score)
    · Best doc wins per key
            │
            ▼
    [FlashRank Cross-Encoder]
    · ms-marco-MiniLM-L-12-v2
    · Filter: score >= MIN_RERANK_SCORE (default 0.3)
    · Keep top 6 passing threshold
            │
            ▼
    [NexusContextBuilder]
    · Deduplicate by content fingerprint (first 500 chars)
    · Sort by rerank_score descending
    · Budget cap: 12,000 chars total
    · Format each chunk:
        [Source N] · File · Page · Chunk · Content
            │
            ▼
    [Math Interceptor]
    ├── Math detected ──► Deterministic Solver
    └── No math
            ▼
    [Azure OpenAI GPT-4o]
    · temperature=0
    · System: "Answer ONLY using the provided context.
               DO NOT use outside knowledge."
    · User: QUESTION + DOCUMENT CONTEXT
            │
            ▼
    [Response + Source Citations]
    { answer, sources: [{ source_file, page_number, chunk_id }] }
            │
            ▼
    [Redis Memory — append turn]
    · touch_session() → SQLite recency update
```

---

## Module Reference

### `parser.py` — LlamaParse Document Parser

Wraps the LlamaCloud SDK to parse documents at the `agentic` tier, producing accurate structured markdown.

- Uploads file to LlamaCloud via `client.files.create(purpose="parse")`
- Parses with `tier="agentic"`, `version="latest"`, `expand=["markdown"]`
- Splits result into one `Document` per markdown page with metadata: `source_file`, `page_number`, `llama_file_id`
- `parse_document()` is async — runs sync LlamaCloud calls in a thread via `asyncio.to_thread`

### `chunker.py` — Markdown-Aware Semantic Chunker

Three-stage chunking strategy that respects document structure:

| Stage | Method | What it does |
|---|---|---|
| 1 | `_split_markdown_sections()` | Splits on H1–H6 headings; preserves section title per chunk |
| 2 | `_split_concepts()` | Further splits within sections on numbered lists, lettered lists, and named data structures |
| 3 | `_recursive_split()` | Paragraph-aware split with sliding window; `max=1200`, `overlap=200`, `min=120` chars |

Each output chunk carries: `chunk_id`, `chunk_index`, `section_title`, `content_type` (`table` if `|` detected, else `text`).

### `vector_store.py` — Qdrant Multi-Tenant Vector Store

- **Embedding:** Azure `text-embedding-3-large`, 3072 dimensions, batched at 128 texts per call
- **Tenant filter:** Every search applies a Qdrant `must` filter on `user_id` AND `session_id`
- **Point IDs:** Deterministic `uuid5` from `user_id|session_id|source_file|chunk_id|chunk_index` — safe re-ingestion via upsert
- **Dimension guard:** On startup, checks existing collection dimension; recreates if mismatched
- **Lazy init:** `LazyNexusVectorStore` wrapper defers client construction to first use, with a thread lock for safety

### `bm25_store.py` — Session-Scoped BM25 Lexical Index

- Each session gets its own directory: `data/bm25_index/{user_id}__{session_id}/`
- **Append-safe indexing:** Loads existing `documents.json`, merges new docs, rebuilds full corpus, re-saves index — supports incremental file uploads to the same session
- **Search threshold:** `MIN_BM25_SCORE = 0.05` — filters near-zero matches
- Uses `bm25s.tokenize()` + `bm25s.BM25()` for fast pure-Python retrieval

### `hybrid_search.py` — Retrieval Orchestrator

Coordinates the full retrieval pipeline:

1. `rewrite_query()` → standalone query
2. `_dense_multi_query_search()` → Qdrant, scoped to tenant
3. `_bm25_multi_query_search()` → BM25 file index, scoped to tenant
4. `_merge_candidates()` → deduplicate by `(user_id, session_id, chunk_id)`, keep max score
5. `_rerank()` → FlashRank Cross-Encoder, threshold filter, top-6

Candidate pool per engine: `12`. Final output after reranking: `6`.

### `query_rewriter.py` — Query Rewriter

**`rewrite_query(query, chat_history)`**

| Condition | Action |
|---|---|
| Empty query | Raises `ValueError` |
| ≤4 words + simple keyword | Fast-path: returns as-is (no LLM call) |
| Complex or follow-up | LLM rewrite using last 6 history turns |

**`expand_query_variants(rewritten_query)`**

Generates 3 semantic variants as a JSON array. Handles raw JSON, markdown-fenced JSON, and malformed output gracefully. Always prepends the original rewritten query. Capped at 4 total.

### `context_builder.py` — Context Assembler

Prepares the final grounded context block passed to the LLM:

1. **Deduplicate** by content fingerprint (first 500 chars)
2. **Sort** by `rerank_score` descending
3. **Budget** — accumulates chunks until `max_chars=12000` is reached
4. **Format** each chunk as a labelled block with `[Source N]`, file, page, chunk ID, and content
5. **Returns** `{ context_text, sources, document_count, total_chars }`

### `pipeline.py` — End-to-End Ingestion Coordinator

`IngestionPipeline.process_file()` is the single async entrypoint for all uploads:

```
validate → route (vision / document) → parse → chunk
→ enrich metadata → store (Qdrant + BM25) → sync SQLite
```

Returns `{ chunks, source_file, parsed_blocks, chunk_count, dense_inserted, bm25_inserted }`.
Raises `IngestionError` with a clear message for any failure — no silent partial ingestion.

---

## Environment Variables

```env
# Azure OpenAI — LLM + Embeddings
AZURE_OPENAI_API_KEY="..."
AZURE_OPENAI_ENDPOINT="https://your-resource.cognitiveservices.azure.com/"
AZURE_OPENAI_API_VERSION="2024-02-15-preview"
AZURE_OPENAI_TEXT_DEPLOYMENT="gpt-4o"
AZURE_EMBEDDING_DEPLOYMENT="text-embedding-3-large"
AZURE_EMBEDDING_DIMENSION=3072

# LlamaParse
LLAMA_CLOUD_API_KEY="llx-..."

# Qdrant (local disk)
QDRANT_COLLECTION_NAME="nexus_documents"
QDRANT_PATH="data/qdrant_db"

# BM25
BM25_INDEX_PATH="data/bm25_index"

# SQLite Session Store
SESSION_DB_PATH="data/nexus_sessions.db"

# Redis — Conversation Memory
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0
MEMORY_SESSION_TTL_SECONDS=86400
MEMORY_MAX_HISTORY_MESSAGES=10

# Retrieval
MIN_RERANK_SCORE=0.30
```

---

## Local Setup

### Prerequisites

- Python `3.10+`
- Node.js `20.x+`
- Redis (`brew install redis` / `sudo apt install redis-server`)
- LlamaCloud API key — [cloud.llamaindex.ai](https://cloud.llamaindex.ai)
- Azure OpenAI resource with GPT-4o and `text-embedding-3-large` deployments

### 1. Clone

```bash
git clone https://github.com/Aravind9788/NexusAI-HyperRAG-Advanced-RAG-.git
cd nexus-advanced-rag
```

### 2. Backend

```bash
cd nexus/app
pip install -r ../requirements.txt
```

Create `nexus/app/.env` using the template in the [Environment Variables](#environment-variables) section above, then:

```bash
redis-server &          # start Redis
python main.py          # FastAPI on http://localhost:8000
```

### 3. Frontend

```bash
cd ../frontend
npm install
npm run dev             # Next.js on http://localhost:3000
```

---

## Cloud Deployment (Azure VM)

**DNS:** `www.mynexusai.tech` resolves via DNS A-record to the VM's public IP.

**Nginx reverse proxy:**

| Traffic | Routes to |
|---|---|
| Port `80` | Redirect → HTTPS |
| Port `443` | TLS (Certbot / Let's Encrypt, auto-renewed) |
| `/api/*` | FastAPI / Uvicorn on port `8000` |
| `/*` | Next.js production build on port `3000` |

**Process management:**
- Next.js → **PM2** (clustering + crash recovery)
- FastAPI → **systemd** service (boot persistence + daemon management)
- Redis → **systemd** service

---

## Key Design Decisions

**Why LlamaParse over open-source parsers?** Most PDF parsers lose table structure, column layout, and heading hierarchy. LlamaParse's `agentic` tier preserves these as clean markdown, which directly improves chunking accuracy and retrieval quality.

**Why hybrid search?** Dense embeddings capture semantic meaning but miss exact IDs, codes, and rare tokens. BM25 catches these precisely. Combining both — then letting the Cross-Encoder arbitrate — gives higher precision than either alone.

**Why a local Cross-Encoder (FlashRank) instead of a hosted reranker?** Zero latency overhead and no extra API cost. `ms-marco-MiniLM-L-12-v2` runs on-device in milliseconds and is well-calibrated: scores reliably fall in the `0.1–0.8` range, making the `0.3` threshold meaningful.

**Why Redis for conversation memory?** SQLite is synchronous and disk-bound. Redis handles per-session message history with sub-millisecond reads, configurable TTL for automatic expiry, and no schema management. It decouples ephemeral dialogue state from durable document storage.

**Why rewrite queries before retrieval?** Conversational queries are full of coreferences ("it", "that", "the one before") that vector databases cannot resolve. Rewriting into a standalone query — using the last 6 turns of Redis history — dramatically improves recall in multi-turn sessions. The fast-path check (`_is_simple_query`) bypasses the LLM for short, unambiguous queries to keep latency low.

**Why deterministic chunk IDs in Qdrant?** Point IDs are derived from `uuid5(user_id|session_id|source_file|chunk_id|chunk_index)`. Re-uploading the same file upserts in place rather than duplicating, keeping the vector store clean without a delete-and-reinsert cycle.

**Why `temperature=0` end-to-end?** Both the query rewriter and the final LLM generation run at zero temperature. The rewriter must be deterministic (same query, same rewrite). The generator must be grounded — creative variation is a hallucination vector in document Q&A.

---

## License

Distributed under the [MIT License](LICENSE).
