# Setup Guide

This guide will help you set up the Semantic Duplicate Question Detection & Retrieval System from scratch.

## Prerequisites

- Python 3.9 or higher
- Node.js 18 or higher
- 8GB+ RAM recommended
- Git

## Step 1: Clone the Repository

```bash
git clone <repository-url>
cd NLP_QUORAPAIR
```

## Step 2: Backend Setup

### 2.1 Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2.2 Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2.3 Download NLP Models

```bash
# Download spaCy model
python -m spacy download en_core_web_sm

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### 2.4 Download Dataset

1. Go to [Kaggle Quora Question Pairs](https://www.kaggle.com/c/quora-question-pairs/data)
2. Download the `train.csv` file
3. Place it in the `data/` directory

## Step 3: Run Notebooks (Optional)

If you want to train and evaluate models:

```bash
# Start Jupyter
jupyter notebook

# Run notebooks in order:
# 1. notebooks/01_eda.ipynb - Exploratory Data Analysis
# 2. notebooks/02_tfidf_baseline.ipynb - TF-IDF Baseline
# 3. notebooks/03_ml_baseline.ipynb - Traditional ML Baseline
# 4. notebooks/04_sentence_transformer.ipynb - Sentence Transformer
# 5. notebooks/05_evaluation.ipynb - Model Evaluation
```

## Step 4: Build Vector Database (Optional)

If you want to use the retrieval system:

```bash
# Build ChromaDB embeddings
python scripts/build_embeddings.py --data_path data/train.csv --collection_name questions

# Build BM25 index
python scripts/build_bm25.py --data_path data/train.csv
```

## Step 5: Frontend Setup

### 5.1 Install Node Dependencies

```bash
cd frontend
npm install
```

### 5.2 Start Frontend Development Server

```bash
npm run dev
```

The frontend will be available at `http://localhost:3000`

## Step 6: Start Backend Server

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

The backend API will be available at `http://localhost:8000`

## Step 7: Access the Application

1. Open your browser and go to `http://localhost:3000`
2. Enter a question to check if it's a duplicate
3. View similar questions and confidence scores

## API Endpoints

### POST /api/predict

Check if a question is a duplicate.

```bash
curl -X POST "http://localhost:8000/api/predict" \
  -H "Content-Type: application/json" \
  -d '{"question": "How can I learn Java?"}'
```

Response:
```json
{
  "is_duplicate": true,
  "confidence": 0.94,
  "similar_questions": [...]
}
```

### POST /api/search

Search for similar questions.

```bash
curl -X POST "http://localhost:8000/api/search" \
  -H "Content-Type: application/json" \
  -d '{"question": "How can I learn Java?", "top_k": 5}'
```

Response:
```json
{
  "query": "How can I learn Java?",
  "results": [...]
}
```

### GET /health

Health check endpoint.

```bash
curl "http://localhost:8000/health"
```

## Docker Setup (Alternative)

### Using Docker Compose

```bash
# Build and start all services
docker-compose up --build

# The backend will be available at http://localhost:8000
# The frontend will be available at http://localhost:3000
```

## Troubleshooting

### Issue: Module not found errors

**Solution:** Make sure you activated the virtual environment and installed all dependencies.

```bash
source venv/bin/activate
pip install -r requirements.txt
```

### Issue: spaCy model not found

**Solution:** Download the spaCy model.

```bash
python -m spacy download en_core_web_sm
```

### Issue: NLTK data not found

**Solution:** Download required NLTK data.

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### Issue: Port already in use

**Solution:** Change the port in the configuration or stop the process using the port.

```bash
# Find process using port 8000
lsof -i :8000

# Kill the process
kill -9 <PID>
```

### Issue: Frontend not connecting to backend

**Solution:** Make sure the backend is running on port 8000 and the frontend proxy is configured correctly in `vite.config.js`.

## Project Structure

```
NLP_QUORAPAIR/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI application
│   │   ├── config.py            # Configuration
│   │   ├── api/                 # API endpoints
│   │   ├── preprocessing/       # Text preprocessing
│   │   ├── embeddings/          # Sentence embeddings
│   │   ├── retrieval/           # Vector & BM25 retrieval
│   │   ├── reranking/           # Cross-encoder reranking
│   │   └── evaluation/          # Evaluation metrics
│   └── tests/
├── frontend/
│   ├── src/
│   │   ├── App.jsx              # Main React component
│   │   ├── main.jsx             # React entry point
│   │   └── index.css            # Tailwind CSS
│   ├── package.json
│   └── vite.config.js
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_tfidf_baseline.ipynb
│   ├── 03_ml_baseline.ipynb
│   ├── 04_sentence_transformer.ipynb
│   └── 05_evaluation.ipynb
├── scripts/
│   ├── build_embeddings.py
│   └── build_bm25.py
├── data/                        # Dataset storage
├── models/                      # Saved models
├── requirements.txt
├── README.md
└── SETUP.md
```

## Next Steps

1. **Run the EDA notebook** to understand the dataset
2. **Train baseline models** using the provided notebooks
3. **Build the vector database** for semantic search
4. **Start the API server** to use the endpoints
5. **Launch the frontend** for the web interface
6. **Evaluate models** and compare performance
7. **Optimize** based on your needs

## Support

For issues or questions, please refer to the main README.md or create an issue in the repository.
