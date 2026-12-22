from pathlib import Path
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings."""

    # API Settings
    API_TITLE: str = "Duplicate Question Detection API"
    API_VERSION: str = "1.0.0"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Model Settings
    SENTENCE_TRANSFORMER_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    CROSS_ENCODER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Storage & Index Settings
    CHROMA_PERSIST_DIRECTORY: str = str(BACKEND_DIR / "chroma_db")
    CHROMA_COLLECTION_NAME: str = "questions"
    DATA_PATH: str = str(PROJECT_ROOT / "data")
    BM25_INDEX_PATH: str = str(PROJECT_ROOT / "data" / "bm25_retriever.pkl")
    EVAL_RESULTS_PATH: str = str(PROJECT_ROOT / "models" / "evaluation_results.json")

    # Retrieval Settings
    DEFAULT_TOP_K: int = 20
    RERANK_TOP_K: int = 5
    DUPLICATE_THRESHOLD: float = 0.72
    RERANK_DUPLICATE_THRESHOLD: float = 0.50

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
