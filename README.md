# Semantic Duplicate Question Detection & Hybrid Retrieval System

An end-to-end NLP and information retrieval system for detecting semantically duplicate questions on the Quora Question Pairs dataset using **Bi-Encoder embeddings (`all-MiniLM-L6-v2`)**, **ChromaDB**, **BM25**, **Reciprocal Rank Fusion (RRF)**, and **Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`)**.

---

## Architecture

```
User Question(s)
    │
    ├──► [Pairwise Compare] (/api/compare)
    │       ├── Bi-Encoder Cosine Similarity (all-MiniLM-L6-v2)
    │       └── Cross-Encoder Probability (ms-marco-MiniLM-L-6-v2)
    │
    └──► [Corpus Search / Duplicate Check] (/api/predict, /api/search)
            ├── Dense Vector Search (ChromaDB) ──┐
            ├── Lexical Search (BM25 + NLTK)  ──┴──► Reciprocal Rank Fusion (RRF)
            │
            └──► Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)
                    └──► Duplicate Verdict, Confidence Score & Top Matches
```

---

## Project Structure

```
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI application & CORS setup
│   │   ├── config.py                # Pydantic settings & paths
│   │   ├── api/
│   │   │   ├── predict.py           # /api/predict and /api/compare
│   │   │   └── search.py            # /api/search and /api/stats
│   │   ├── services/
│   │   │   └── pipeline.py          # Unified lazy-loaded retrieval & reranking pipeline
│   │   ├── preprocessing/
│   │   │   └── text.py              # NLTK / spaCy text cleaning & lemmatization
│   │   ├── embeddings/
│   │   │   └── encoder.py           # SentenceTransformer Bi-Encoder wrapper
│   │   ├── retrieval/
│   │   │   ├── chroma.py            # ChromaDB vector retriever
│   │   │   ├── bm25.py              # BM25 lexical retriever
│   │   │   ├── hybrid.py            # Hybrid retriever (Vector + BM25)
│   │   │   └── rrf.py               # Reciprocal Rank Fusion
│   │   ├── reranking/
│   │   │   └── cross_encoder.py     # Cross-Encoder reranker with sigmoid scoring
│   │   └── evaluation/
│   │       └── metrics.py           # Classification & Retrieval metrics
│   ├── tests/
│   │   ├── test_core.py             # Unit tests (preprocessing, RRF, metrics)
│   │   └── test_api.py              # FastAPI endpoint integration tests
│   └── Dockerfile
│
├── frontend/
│   ├── src/App.jsx                  # React + Tailwind UI (Duplicate Search & Pairwise Compare)
│   ├── nginx.conf                   # Production reverse proxy for /api and /health
│   ├── vite.config.js               # Dev proxy to FastAPI backend
│   └── Dockerfile
│
├── scripts/
│   ├── build_embeddings.py          # Index unique questions into ChromaDB
│   ├── build_bm25.py                # Build & serialize BM25 index
│   └── evaluate.py                  # Offline classification & retrieval evaluation
│
├── notebooks/                       # EDA & baseline experiment notebooks
├── data/                            # Dataset (questions.csv) & BM25 index
├── models/                          # Offline evaluation results (evaluation_results.json)
├── docker-compose.yml
├── .env.example
└── requirements.txt
```

---

## Model Benchmarks

Evaluated on a 1,000-pair held-out sample from `data/questions.csv` via `scripts/evaluate.py` (results saved in [evaluation_results.json](models/evaluation_results.json)):

### Duplicate Classification

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| TF-IDF + Cosine | 61.2% | 48.1% | 81.3% | 60.4% | 74.1% |
| TF-IDF + Logistic Regression | 61.2% | 45.5% | 33.0% | 38.2% | 66.8% |
| Sentence Transformer (`all-MiniLM-L6-v2`) | **77.6%** | **63.2%** | **92.3%** | **75.0%** | **89.9%** |
| Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) | 74.4% | 60.8% | 83.5% | 70.4% | 83.7% |

### Retrieval & Reranking

| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR |
|----------|----------|----------|-----------|-----|
| BM25 | 93.0% | 100.0% | 100.0% | 96.1% |
| Dense Vector (Bi-Encoder) | 93.0% | 100.0% | 100.0% | 96.1% |
| Hybrid (Vector + BM25 + RRF) | **94.0%** | **100.0%** | **100.0%** | **96.6%** |
| Hybrid + Cross-Encoder | 93.0% | 99.0% | 100.0% | 95.8% |

---

## Getting Started

### Prerequisites

- Python 3.12+ (or 3.9+)
- Node.js 18+
- Or Docker & Docker Compose

### Option 1: Run Locally

1. **Install Python dependencies & NLTK data:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
   ```

2. **Build the Vector & BM25 indexes** (using `data/questions.csv`):
   ```bash
   python scripts/build_bm25.py --data_path data/questions.csv --max_questions 10000
   python scripts/build_embeddings.py --data_path data/questions.csv --max_questions 10000 --yes
   ```

3. **Start the FastAPI backend (`http://localhost:8000`):**
   ```bash
   cd backend
   uvicorn app.main:app --reload --port 8000
   ```

4. **Start the React frontend (`http://localhost:3000`):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

### Option 2: Run with Docker Compose

```bash
docker-compose up --build
```
- Frontend: `http://localhost:3000`
- Backend API & Swagger docs: `http://localhost:8000/docs`

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health check |
| `GET` | `/api/stats` | Indexed document counts, active models, and evaluation metrics |
| `POST` | `/api/predict` | Check if a question is a duplicate (`mode`: `hybrid` \| `vector` \| `bm25`, `rerank`: `bool`) |
| `POST` | `/api/compare` | Compare two questions directly (Bi-Encoder similarity + Cross-Encoder probability) |
| `POST` | `/api/search` | Retrieve top-K similar questions from the indexed corpus |

### Example: `POST /api/predict`
```json
{
  "question": "How can I learn Python quickly?",
  "top_k": 5,
  "mode": "hybrid",
  "rerank": true
}
```

### Example: `POST /api/compare`
```json
{
  "question1": "How can I learn Python quickly?",
  "question2": "What is the fastest way to learn Python programming?"
}
```

---

## Testing & Evaluation

```bash
# Run unit and API tests
pytest backend/tests -v

# Run offline evaluation benchmarks
python scripts/evaluate.py --data_path data/questions.csv --sample_size 1000
```

## License

MIT License
