# Semantic Duplicate Question Detection & Retrieval System

A comprehensive NLP system for detecting semantically duplicate questions using modern techniques including Sentence Transformers, vector databases, and cross-encoder reranking.

## 🎯 Project Overview

This system takes a user question and:
1. Preprocesses the text
2. Generates sentence embeddings
3. Performs vector search to retrieve similar questions
4. Reranks results using a Cross-Encoder
5. Classifies whether questions are duplicates
6. Returns confidence scores and top similar questions

## 🏗️ Architecture

```
User Question
    ↓
Preprocessing
    ↓
Sentence Embedding
    ↓
Vector Search (ChromaDB)
    ↓
Retrieve similar questions
    ↓
Cross-Encoder Reranking
    ↓
Duplicate Classification
    ↓
Confidence Score
    ↓
Top similar questions
```

## 📁 Project Structure

```
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI application
│   │   ├── config.py            # Configuration settings
│   │   ├── api/
│   │   │   ├── predict.py       # /predict endpoint
│   │   │   └── search.py        # /search endpoint
│   │   ├── preprocessing/
│   │   │   └── text.py          # Text preprocessing
│   │   ├── models/
│   │   ├── embeddings/
│   │   │   └── encoder.py       # Sentence encoder
│   │   ├── retrieval/
│   │   │   ├── chroma.py        # ChromaDB vector search
│   │   │   ├── bm25.py          # BM25 search
│   │   │   ├── hybrid.py        # Hybrid search
│   │   │   └── rrf.py           # Reciprocal Rank Fusion
│   │   ├── reranking/
│   │   │   └── cross_encoder.py # Cross-Encoder reranking
│   │   └── evaluation/
│   │       └── metrics.py       # Evaluation metrics
│   └── tests/
│
├── frontend/
│   └── src/                     # React + Vite frontend
│
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory Data Analysis
│   ├── 02_tfidf_baseline.ipynb  # TF-IDF baseline
│   ├── 03_ml_baseline.ipynb     # Traditional ML baseline
│   ├── 04_sentence_transformer.ipynb  # Sentence Transformer
│   └── 05_evaluation.ipynb      # Model evaluation
│
├── data/                         # Dataset storage
├── scripts/
│   ├── build_embeddings.py      # Build embeddings for ChromaDB
│   └── build_bm25.py            # Build BM25 index
│
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- Node.js 18+ (for frontend)
- 8GB+ RAM recommended

### Installation

1. Clone the repository
2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Download spaCy model:
```bash
python -m spacy download en_core_web_sm
```

4. Download NLTK data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

### Dataset

Download the Quora Question Pairs dataset from [Kaggle](https://www.kaggle.com/c/quora-question-pairs/data) and place it in the `data/` directory.

## 📊 Model Comparison

| Model | F1 | Recall | Precision |
|-------|----|--------|------------|
| TF-IDF + Cosine | — | — | — |
| TF-IDF + Logistic Regression | — | — | — |
| Sentence Transformer | — | — | — |
| Fine-tuned Sentence Transformer | — | — | — |
| Hybrid Search | — | — | — |
| Hybrid + Cross Encoder | — | — | — |

## 🔧 API Endpoints

### POST /predict

Check if a question is a duplicate.

**Request:**
```json
{
    "question": "How can I learn Java?"
}
```

**Response:**
```json
{
    "is_duplicate": true,
    "confidence": 0.94
}
```

### POST /search

Search for similar questions.

**Request:**
```json
{
    "question": "How can I learn Java?",
    "top_k": 5
}
```

**Response:**
```json
{
    "results": [
        {
            "question": "What is the best way to learn Java?",
            "score": 0.94
        }
    ]
}
```

## 📈 Evaluation Metrics

- **Classification**: Accuracy, Precision, Recall, F1, ROC-AUC
- **Retrieval**: MRR, Recall@K, Precision@K

## 🧪 Development

### Backend

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## 📝 Phases Completed

- [x] Phase 1: Problem understanding
- [x] Phase 2: Dataset exploration
- [x] Phase 3: TF-IDF baseline
- [x] Phase 4: Traditional ML baseline
- [ ] Phase 5: Word embeddings
- [x] Phase 6: Sentence Transformers
- [ ] Phase 7: Fine-tuning
- [x] Phase 8: Vector database
- [x] Phase 9: Semantic retrieval
- [x] Phase 10: Cross-Encoder reranking
- [x] Phase 11: Duplicate classification
- [x] Phase 12: Hybrid retrieval
- [x] Phase 13: FastAPI backend
- [x] Phase 14: React frontend
- [x] Phase 15: Evaluation
- [ ] Phase 16: Model comparison
- [ ] Phase 17: Error analysis
- [ ] Phase 18: Optimization

## 🤝 Contributing

This is a learning project. Follow the phased approach outlined in the project description.

## 📄 License

MIT License
