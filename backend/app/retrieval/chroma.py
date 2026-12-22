from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings
from app.embeddings.encoder import SentenceEncoder


class ChromaRetriever:
    """Vector search using ChromaDB."""
    
    def __init__(self, 
                 collection_name: str = None,
                 persist_directory: str = None,
                 encoder: SentenceEncoder = None):
        """
        Initialize ChromaDB retriever.
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist ChromaDB
            encoder: SentenceEncoder instance
        """
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.persist_directory = persist_directory or settings.CHROMA_PERSIST_DIRECTORY
        self.encoder = encoder or SentenceEncoder()
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, 
                     documents: List[str],
                     ids: List[str],
                     metadatas: Optional[List[Dict[str, Any]]] = None,
                     batch_size: int = 100) -> None:
        """
        Add documents to the collection.
        
        Args:
            documents: List of document texts
            ids: List of unique IDs for documents
            metadatas: Optional list of metadata dictionaries
            batch_size: Batch size for adding documents
        """
        if len(documents) != len(ids):
            raise ValueError("Documents and IDs must have the same length")
        
        if metadatas is not None and len(metadatas) != len(documents):
            raise ValueError("Metadatas must have the same length as documents")
        
        # Generate embeddings
        embeddings = self.encoder.encode_batch(documents, batch_size=batch_size)
        
        # Add to collection in batches
        for i in range(0, len(documents), batch_size):
            batch_end = min(i + batch_size, len(documents))
            
            batch_embeddings = embeddings[i:batch_end].tolist()
            batch_documents = documents[i:batch_end]
            batch_ids = ids[i:batch_end]
            batch_metadatas = metadatas[i:batch_end] if metadatas else None
            
            self.collection.add(
                embeddings=batch_embeddings,
                documents=batch_documents,
                ids=batch_ids,
                metadatas=batch_metadatas
            )
            
            print(f"Added {batch_end - i} documents to collection")
    
    def search(self, 
               query: str,
               top_k: int = 10,
               where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query: Query text
            top_k: Number of results to return
            where: Optional filter for metadata
            
        Returns:
            List of search results with scores
        """
        # Generate query embedding (encode returns shape (1, dim) for a single string)
        query_embedding = self.encoder.encode(query)[0].tolist()
        
        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where
        )
        
        # Format results
        formatted_results = []
        if results['ids'] and results['ids'][0]:
            for i, doc_id in enumerate(results['ids'][0]):
                formatted_results.append({
                    'id': doc_id,
                    'question': results['documents'][0][i],
                    'score': 1 - results['distances'][0][i],  # Convert distance to similarity
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else None
                })
        
        return formatted_results
    
    def get_collection_count(self) -> int:
        """
        Get the number of documents in the collection.
        
        Returns:
            Number of documents
        """
        return self.collection.count()
    
    def delete_collection(self) -> None:
        """Delete the collection."""
        self.client.delete_collection(name=self.collection_name)
        print(f"Deleted collection: {self.collection_name}")
