# NeuralSearch — Enterprise Knowledge Engine

A full-stack RAG system showcasing **LLMs**, **dense vector search**, and **deep learning cross-encoder reranking** — visualized in real time.

## Architecture

```
User Query
    ↓
[Stage 1] Dense Vector Search (ChromaDB + BAAI/bge-small-en-v1.5)
          → top-20 candidates, cosine similarity scores
    ↓
[Stage 2] Cross-Encoder Reranking (BAAI/bge-reranker-base)
          → top-5 results, precise relevance scores
    ↓
[Stage 3] LLM Synthesis (GPT-4o-mini via OpenAI, or simulated)
          → Streamed answer with source citations
```

## Project Structure

```
knowledge-engine/
├── backend/
│   ├── main.py              # FastAPI server, SSE streaming
│   ├── data_generator.py    # Mock Slack, Notion, GitHub data
│   ├── vector_store.py      # ChromaDB + BGE embeddings
│   ├── retrieval.py         # Two-stage retrieval pipeline
│   ├── requirements.txt
│   ├── .env.example
│   └── start_server.bat     # Windows launcher
└── frontend/
    ├── index.html           # Three-tab UI
    ├── styles.css           # Dark theme design system
    └── app.js               # SSE handler, pipeline viz, charts
```

## Quick Start

### 1. Start the Backend

```powershell
cd backend

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies (~300MB for models)
pip install -r requirements.txt

# Optional: add OpenAI key for real LLM synthesis
copy .env.example .env
# Edit .env → set OPENAI_API_KEY=sk-...

# Launch server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Or just double-click **`start_server.bat`**.

### 2. Open the Frontend

Open `frontend/index.html` directly in Chrome/Edge.

> **CORS note**: The frontend fetches from `localhost:8000`. Make sure the backend is running first.

### 3. Seed the Knowledge Base

Click **"Seed KB"** in the top-right. This will:
- Download BGE embedding model (~130MB)  
- Download BGE reranker model (~280MB)
- Embed 20 mock documents (Slack, Notion, GitHub)
- Store them in ChromaDB

First run takes 2–5 minutes to download models. Subsequent runs are instant.

### 4. Ask Questions

Try queries like:
- *"How does our RAG pipeline handle latency optimization?"*
- *"What OAuth security vulnerabilities were found and fixed?"*
- *"Explain our QLoRA fine-tuning approach for Llama 3.1"*
- *"What deep learning models are in production?"*

## Data Sources

| Type | Count | Topics |
|------|-------|--------|
| Slack Threads | 7 | RAG latency, DB migration, LLM fine-tuning, OAuth security, K8s autoscaling, A/B testing, vector DB comparison |
| Notion Pages | 6 | ML platform architecture, incident runbook, model registry, API standards, product roadmap, observability |
| Git Commits | 7 | Cross-encoder reranker, OAuth PKCE fix, QLoRA training, EFS caching, DB migration, async embeddings, HyDE |

## Pipeline Visualization

The chat UI shows the full pipeline in real-time:

1. **Pipeline Flow Diagram** — animated nodes light up as each stage completes
2. **Score Comparison Charts** — side-by-side cosine similarity vs rerank scores for all candidates
3. **Latency Breakdown** — timing bars for each stage
4. **Retrieved Chunks** — cards with source badges, cosine and rerank scores
5. **LLM Response** — streaming markdown with source citations

## Models

| Model | Task | Size | Where |
|-------|------|------|-------|
| `BAAI/bge-small-en-v1.5` | Query & document embedding | ~130MB | HuggingFace |
| `BAAI/bge-reranker-base` | Cross-encoder reranking | ~280MB | HuggingFace |
| `gpt-4o-mini` | LLM synthesis | API | OpenAI |

Models are automatically downloaded on first use from HuggingFace Hub.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/seed` | POST | Seed mock data into vector store |
| `/api/stats` | GET | Vector store statistics |
| `/api/retrieve` | POST | Run retrieval without LLM |
| `/api/chat` | POST | Full RAG pipeline with SSE streaming |
| `/docs` | GET | FastAPI Swagger UI |

## Without OpenAI Key

The system works without an OpenAI key — it simulates streaming by displaying the top retrieved chunks with their relevance scores. Set `OPENAI_API_KEY` in `.env` for real GPT-4o-mini synthesis.

## Requirements

- Python 3.10+
- ~600MB disk space (models + ChromaDB)
- Internet connection for first model download
- Chrome/Edge browser (for the frontend)
- (Optional) NVIDIA GPU for faster reranking
