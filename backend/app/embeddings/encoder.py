from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import settings


class SentenceEncoder:
    """Sentence encoder using Sentence Transformers."""
    
    def __init__(self, model_name: str = None):
        """
        Initialize the sentence encoder.
        
        Args:
            model_name: Name of the Sentence Transformer model
        """
        self.model_name = model_name or settings.SENTENCE_TRANSFORMER_MODEL
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the Sentence Transformer model."""
        try:
            self.model = SentenceTransformer(self.model_name)
            print(f"Loaded model: {self.model_name}")
        except Exception as e:
            print(f"Error loading model {self.model_name}: {e}")
            raise
    
    def encode(self, text: Union[str, List[str]], 
               show_progress: bool = False) -> np.ndarray:
        """
        Encode text(s) into embeddings.
        
        Args:
            text: Single text or list of texts
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of embeddings
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        if isinstance(text, str):
            text = [text]
        
        embeddings = self.model.encode(
            text,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def encode_batch(self, texts: List[str], 
                     batch_size: int = 32,
                     show_progress: bool = True) -> np.ndarray:
        """
        Encode a batch of texts.
        
        Args:
            texts: List of texts to encode
            batch_size: Batch size for encoding
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of embeddings
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embeddings.
        
        Returns:
            Embedding dimension
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        return self.model.get_sentence_embedding_dimension()
