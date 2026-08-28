from pydantic_settings import BaseSettings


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
    
    # ChromaDB Settings
    CHROMA_PERSIST_DIRECTORY: str = "./chroma_db"
    CHROMA_COLLECTION_NAME: str = "questions"
    
    # Retrieval Settings
    DEFAULT_TOP_K: int = 20
    RERANK_TOP_K: int = 5
    DUPLICATE_THRESHOLD: float = 0.5
    
    # Data Settings
    DATA_PATH: str = "./data"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
