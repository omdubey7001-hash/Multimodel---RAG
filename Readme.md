# Enterprise Multimodal RAG System

An enterprise-grade **Retrieval-Augmented Generation (RAG)** platform supporting text document Q&A, multimodal (image) retrieval, natural language → SQL querying, conversational memory, and hallucination/confidence scoring — built with fully local, open-source models.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Folder Structure](#folder-structure)
4. [Models Used](#models-used)
5. [Retrieval Strategy](#retrieval-strategy)
6. [Multimodal RAG](#multimodal-rag)
7. [SQL Question Answering](#sql-question-answering)
8. [Memory & Evaluation](#memory--evaluation)
9. [API Endpoints](#api-endpoints)
10. [Streamlit UI](#streamlit-ui)
11. [Running the Project](#running-the-project)
12. [Hallucination Prevention](#hallucination-prevention)
13. [Production Notes](#production-notes)
14. [Project Timeline](#project-timeline)

---

## Overview

This system simulates a real enterprise GenAI platform capable of:

- ✔ Text Document Question Answering
- ✔ Image-based Retrieval (Multimodal RAG)
- ✔ Natural Language → SQL Querying
- ✔ Conversational Memory
- ✔ Hallucination Detection & Confidence Scoring
- ✔ Local LLM + Hybrid Retrieval

It demonstrates document intelligence, visual knowledge retrieval, structured data querying, and faithful answer generation — all running locally without external API dependency.

---

## Architecture

```
User → Streamlit UI → FastAPI → Multimodal Router → Hybrid Retriever → Generator → Evaluation → Response
```

### Core Pipeline Stages

1. Document Ingestion
2. Text Chunking (500–800 tokens, 100-token overlap)
3. Metadata Attachment (source + chunk ID)
4. Embedding Generation
5. Vector Indexing (FAISS)
6. Query-Time Hybrid Retrieval
7. LLM-based Answer Generation
8. Evaluation (Faithfulness + Confidence)

### Core Modules

- **Hybrid Retriever** — Semantic + Keyword + Rerank + MMR
- **Multimodal Router** — Text/Image input detection and routing
- **SQL Generator Pipeline** — Natural language to SQL
- **Memory Store** — Last 5 interactions
- **Evaluation Engine** — Faithfulness + confidence scoring

---

## Folder Structure

```
src/
│
├── deployment/
│   ├── api.py
│   ├── app.py
│   └── ui.py                    ← Streamlit UI
│
├── retriever/
│   ├── hybrid_retriever.py      # Text → Text retrieval
│   ├── text_to_image.py         # Text → Image retrieval
│   ├── image_to_image.py        # Image → Image retrieval
│   ├── image_to_text_rag.py     # Image → Caption → Text
│   ├── multimodal_router.py     # Final multimodal router
│   ├── query_engine.py
│   ├── reranker.py
│   └── mmr.py
│
├── embeddings/
│   ├── embedder.py              # Text embeddings (BGE)
│   └── clip_embedder.py         # Image & text embeddings (CLIP)
│
├── generator/
│   ├── query_generator.py
│   └── sql_generator.py
│
├── pipelines/
│   ├── ingest.py
│   ├── generate_metadata.py
│   ├── build_embeddings.py
│   ├── build_faiss.py
│   ├── image_ingest.py
│   └── sql_pipeline.py
│
├── memory/
│   └── memory_store.py
│
├── evaluation/
│   └── rag_eval.py
│
├── utils/
│   ├── schema_loader.py
│   ├── sql_validator.py
│   └── sql_executor.py
│
├── vectorstore/
│   ├── index.faiss              # Text FAISS index
│   ├── image.index              # Image FAISS index
│   ├── index_metadata.json
│   └── image_index_metadata.json
│
├── data/
│   ├── raw/
│   ├── chunks/
│   ├── cleaned/
│   ├── embeddings/
│   └── products.db
```

---

## Models Used

| Purpose            | Model / Tool                              |
|---------------------|--------------------------------------------|
| LLM (local)         | TinyLlama-1.1B-Chat-v1.0                   |
| Text Embeddings     | BAAI/bge-small-en                          |
| Keyword Search      | rank_bm25 (BM25)                           |
| Reranking           | cross-encoder/ms-marco-MiniLM-L-6-v2       |
| Image Embeddings    | openai/clip-vit-base-patch32 (CLIP)        |
| Image Captioning    | Salesforce/blip-image-captioning-base (BLIP)|
| Vector Database     | FAISS (Flat Inner Product / cosine)        |
| Relational Database | SQLite                                     |

---

## Retrieval Strategy

The final hybrid retrieval pipeline balances recall, precision, diversity, and traceability:

```
Semantic Retrieval (FAISS) + Keyword Retrieval (BM25)
        ↓
Merge & Deduplication (by source + chunk_id)
        ↓
Cross-Encoder Reranking (top-10 candidates)
        ↓
Max Marginal Relevance — MMR (λ = 0.7)
        ↓
Final Context for LLM
```

**Stages explained:**

- **Semantic Retrieval** — Dense vector similarity search via FAISS using BAAI/bge-small-en embeddings; CPU-friendly and strong for semantic matching.
- **Keyword Retrieval (BM25)** — Lexical fallback for exact matches such as section numbers, names, or codes (`src/retriever/hybrid_retriever.py`, class `KeywordRetriever`).
- **Merge & Deduplication** — Combines both retriever outputs and deduplicates using `(source, chunk_id)` as the unique key (`src/retriever/merge_utils.py`).
- **Cross-Encoder Reranking** — Jointly scores query + chunk pairs for higher precision than cosine similarity alone (`src/retriever/reranker.py`). Negative scores are expected; relative ranking matters, not absolute value.
- **MMR Selection** — `MMR = λ · relevance − (1 − λ) · redundancy`, reducing redundant context and improving section coverage (`src/retriever/mmr.py`).
- **Traceability** — Every chunk carries `source_file` and `chunk_id` metadata for auditability, required in regulated industries (banking, legal, insurance).

Run the full pipeline:
```bash
python -m src.retriever.hybrid_retriever
```

---

## Multimodal RAG

Supports four retrieval modes, dynamically routed by input type:

- 📄 Text → Text Retrieval
- 📄 Text → Image Retrieval
- 🖼 Image → Image Retrieval
- 🖼 Image → Text Retrieval (via captioning)

### High-Level Flow

```
User Input
   |
   ├── Text Input
   |     ├── Text → Text   (FAISS + BGE + BM25)
   |     └── Text → Image  (CLIP)
   |
   └── Image Input
         ├── Image → Image (CLIP)
         └── Image → Caption → Text (BLIP → BGE → FAISS)
```

### Image Embedding Pipeline
Converts all images to CLIP vector embeddings stored in FAISS:
```bash
python -m src.pipelines.image_ingest
```
Outputs: `image_embeddings.npy`, `image.index`, `image_index_metadata.json`

### Text → Image Retrieval
```bash
python -m src.retriever.text_to_image
```
Example query: `financial performance chart` → ranked image results with similarity score.

### Image → Image Retrieval
```bash
python -m src.retriever.image_to_image
```

### Image → Text Retrieval (Image RAG)
```
Image → Captioning (BLIP) → Generated Caption → BGE Embedding → Text FAISS Search
```
```bash
python -m src.retriever.image_to_text_rag
```

### Multimodal Router

| Input Type | Actions |
|-----------|---------|
| Text  | Text → Text retrieval + Text → Image retrieval |
| Image | Image → Image retrieval + Image → Caption → Text retrieval |

```bash
python -m src.retriever.multimodal_router
```

Each result includes `source_file`/`pdf_id`, `chunk_id`, `image_path`, and similarity score for full traceability.

---

## SQL Question Answering

Converts natural language into validated, executable SQL and summarizes results.

### Architecture
```
Text Query → LLM (SQL Generation) → SQL Validation → SQLite Execution → Result Summarization
```

### Database
- Source: `products-10000.csv` (10,000 rows) → `src/data/products.db` (SQLite)
- Import:
```bash
sqlite3 src/data/products.db
.mode csv
.import src/data/raw/products-10000.csv products
```

### Schema Loader (`src/utils/schema_loader.py`)
Automatically extracts table schema and supplies it to the LLM as context, e.g.:
```
products(Index, Name, Description, Brand, Category, Price, Currency, Stock, EAN, Color, Size, Availability, Internal ID)
```

### SQL Generator (`src/generator/sql_generator.py`)
- Model: TinyLlama-1.1B-Chat-v1.0 (lightweight, local, fast, no external API)
- Schema-aware, strict SQL-only output, no explanations

### Validation & Execution
- **Validation** (`src/utils/sql_validator.py`) — only `SELECT` permitted; blocks `DROP`, `DELETE`, `UPDATE`, `INSERT`; injection-safe via `sqlparse`
- **Execution** (`src/utils/sql_executor.py`) — read-only cursor execution with error handling for malformed SQL

### Pipeline (`src/pipelines/sql_pipeline.py`)
1. Accept user question
2. Load schema
3. Generate SQL via LLM
4. Validate SQL
5. Execute SQL
6. Print + summarize results

### Example
**Input:** `Show total products by category`

**Generated SQL:**
```sql
SELECT COUNT(*) AS TotalProducts, Category
FROM products
GROUP BY Category
ORDER BY TotalProducts DESC;
```

**Output:**
```
Clothing & Apparel — 320
Kitchen Appliances — 319
Team Sports — 316
...
```

---

## Memory & Evaluation

### Memory System (`src/memory/memory_store.py`)
- Stores the last 5 Q&A interactions
- Enhances context and injects chat history into prompts

### Evaluation System (`src/generator/query_generator.py`)
Implements:
- Context Match Score
- Faithfulness Score
- Hallucination Detection
- Confidence Score

---

## API Endpoints

### 1. Text RAG — `POST /ask`
Request:
```json
{ "question": "Gender Diversity" }
```
Response:
```json
{
  "answer": "...",
  "confidence": 0.87,
  "hallucination": false,
  "image": "http://127.0.0.1:8000/data/..."
}
```

### 2. Image RAG — `POST /ask-image`
Multipart upload: `file=<image>`

### 3. SQL QA — `POST /ask-sql`
Request:
```json
{ "question": "Show red products" }
```
Flow: `NL Question → SQL Generator → SQLite Execution → Result Summary`

---

## Streamlit UI

`src/deployment/ui.py` provides a chat-style interface for rapid prototyping and demos.

Features:
- ✔ Chat-like interface
- ✔ Mode switching (Text / Image / SQL)
- ✔ Image upload
- ✔ Retrieved image preview
- ✔ Confidence + hallucination display

Flow: `User Input → Streamlit → FastAPI API → Response Rendered`

---

## Running the Project

**1. Activate environment**
```bash
source .venv/bin/activate
```

**2. Start FastAPI backend**
```bash
uvicorn src.deployment.api:app --reload
```
Server: `http://127.0.0.1:8000`

**3. Start Streamlit UI**
```bash
streamlit run src/deployment/ui.py
```
Open: `http://localhost:8501`

**Static image serving:** FastAPI mounts the dataset image directory so generated answers can include public image URLs (`http://127.0.0.1:8000/data/<image_path>`).

---

## Hallucination Prevention

- Context-only answering prompts
- Hybrid retrieval (semantic + keyword)
- Cross-encoder reranking
- MMR diversity selection
- Faithfulness scoring
- Strict retriever/generator separation — the retriever only returns raw chunks, never final answers
- Full traceability via source document + chunk ID metadata

---

## Production Notes

Recommended improvements for production deployment:

- API key authentication
- Rate limiting
- Structured logging
- Redis memory backend
- Streaming responses

---

## Project Timeline

| Day | Milestone |
|-----|-----------|
| Day 1 | RAG architecture: ingestion, chunking, metadata, embeddings, FAISS indexing, semantic retriever |
| Day 2 | Hybrid retrieval, reranking, and MMR |
| Day 3 | Multimodal RAG: image embeddings, text↔image, image↔image, image↔text (BLIP captioning) |
| Day 4 | SQL Question Answering pipeline (NL → SQL → SQLite → summary) |
| Day 5 | Full deployment: FastAPI backend, Streamlit UI, memory, evaluation, hallucination/confidence scoring |

---

## Final Outcome

A fully local, enterprise-grade GenAI platform combining document intelligence, visual knowledge retrieval, structured data querying, and faithful, traceable answer generation.