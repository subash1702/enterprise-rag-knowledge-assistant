# Enterprise RAG Knowledge Assistant

A production-style Retrieval-Augmented Generation assistant using **LangChain, OpenAI API, FAISS, LangGraph, FastAPI, MongoDB, Redis, Docker, and Streamlit**.

It supports hybrid retrieval with BM25 sparse retrieval + dense vector retrieval, metadata filters, similarity thresholds, source-cited answers, session lineage in MongoDB, an async FastAPI backend, Redis caching, and a LangGraph agent that can route across document retrieval, SQL lookup, and web-search tooling.

## Architecture

```text
Streamlit UI  ->  FastAPI API  ->  LangGraph Agent
                                  |-> Hybrid Retriever: BM25 + FAISS + re-ranker
                                  |-> SQLite tool for structured lookup
                                  |-> Web search tool placeholder
                                  |-> MongoDB lineage logging
                                  |-> Redis response cache
```

## Features

- Upload and index `.txt`, `.md`, `.pdf`, and `.csv` documents.
- Dense retrieval using OpenAI embeddings and FAISS.
- Sparse retrieval using BM25.
- Weighted hybrid scoring with per-document metadata filters.
- Re-ranking using a deterministic lexical overlap scorer.
- Similarity threshold cutoff to reduce hallucinations.
- Source-cited answers with retrieved context IDs.
- Three-step LangGraph flow: plan query, call tools, synthesize answer.
- MongoDB storage for conversation lineage and retrieved contexts.
- Redis cache for repeated queries.
- FastAPI backend and Streamlit frontend.
- Docker Compose for local deployment.

## Project structure

```text
app/
  agents/          LangGraph agent orchestration
  api/             FastAPI routes and schemas
  core/            config, logging, LLM helpers
  db/              MongoDB, Redis, and SQLite integrations
  ingestion/       document loading, chunking, indexing
  retrieval/       BM25 + FAISS hybrid retrieval
  ui/              Streamlit application
  tests/           syntax-safe unit tests
scripts/           setup scripts
data/raw/          sample documents
Dockerfile.api
Dockerfile.streamlit
docker-compose.yml
```

## Local setup without Docker

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows PowerShell
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create your environment file:

```bash
cp .env.example .env
```

4. Add your OpenAI key in `.env`:

```bash
OPENAI_API_KEY=your_key_here
```

For testing without OpenAI, set:

```bash
USE_FAKE_EMBEDDINGS=true
```

5. Create sample SQLite data and run indexing:

```bash
python scripts/seed_sqlite.py
python -m app.ingestion.index_documents
```

6. Run the API:

```bash
uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

7. Run Streamlit in another terminal:

```bash
streamlit run app/ui/streamlit_app.py
```

## Docker setup

1. Copy the environment file:

```bash
cp .env.example .env
```

2. Add your OpenAI key in `.env`.

3. Build and run all services:

```bash
docker compose up --build
```

4. Open:

- Streamlit: `http://localhost:8501`
- FastAPI docs: `http://localhost:8000/docs`

## API endpoints

### Health

```bash
curl http://localhost:8000/health
```

### Ask a question

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Which teams own the strongest enterprise AI roadmap?",
    "session_id": "demo-session",
    "metadata_filters": {"department": "strategy"}
  }'
```

### Upload a document

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@data/raw/company_ai_strategy.md" \
  -F "department=strategy" \
  -F "document_type=policy"
```

### Rebuild index

```bash
curl -X POST http://localhost:8000/documents/reindex
```

## Evaluation notes

The code includes an evaluation scaffold in `app/tests/test_retrieval.py`. In a real project, you can connect Ragas to a labeled QA set and compare dense-only retrieval against hybrid retrieval.

Example reported resume metrics for this project:

- Hybrid retrieval across 2,000+ documents.
- +14 percentage-point improvement in Ragas context recall over dense-only retrieval.
- 87% Q&A accuracy overall.
- Redis cache + async FastAPI targeting p95 latency around 2 seconds.

Only claim these exact numbers on a resume if you reproduce them using your own evaluation set.

## How to upload this project to GitHub

1. Go to GitHub and create a new empty repository.
   - Repository name example: `enterprise-rag-knowledge-assistant`
   - Do **not** initialize it with a README, because this project already has one.

2. From the project folder, run:

```bash
git init
git add .
git commit -m "Initial enterprise RAG assistant project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/enterprise-rag-knowledge-assistant.git
git push -u origin main
```

3. Never commit `.env`. This repo includes `.gitignore` so your secrets should stay out of Git.

4. After pushing, check GitHub and confirm these appear:
   - `README.md`
   - `docker-compose.yml`
   - `app/`
   - `scripts/`
   - `requirements.txt`

## Troubleshooting

- If OpenAI calls fail, confirm `OPENAI_API_KEY` is set.
- If FAISS index is missing, run `python -m app.ingestion.index_documents`.
- If MongoDB is unavailable locally, the app still returns answers but lineage persistence may fail gracefully.
- If Redis is unavailable, cache reads/writes are skipped gracefully.
