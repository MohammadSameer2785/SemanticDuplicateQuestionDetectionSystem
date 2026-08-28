"""
Script to build embeddings for ChromaDB from Quora dataset.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import pandas as pd
from tqdm import tqdm
from app.embeddings.encoder import SentenceEncoder
from app.retrieval.chroma import ChromaRetriever
from app.config import settings


def build_embeddings(data_path: str,
                   collection_name: str = None,
                   batch_size: int = 100):
    """
    Build embeddings and store in ChromaDB.
    
    Args:
        data_path: Path to Quora dataset CSV
        collection_name: Name for ChromaDB collection
        batch_size: Batch size for processing
    """
    # Load dataset
    print(f"Loading dataset from {data_path}")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} rows")
    
    # Get unique questions
    print("Extracting unique questions...")
    q1_questions = df[['question1']].rename(columns={'question1': 'question'})
    q2_questions = df[['question2']].rename(columns={'question2': 'question'})
    
    all_questions = pd.concat([q1_questions, q2_questions], ignore_index=True)
    all_questions = all_questions.drop_duplicates().reset_index(drop=True)
    
    print(f"Found {len(all_questions)} unique questions")
    
    # Initialize encoder and retriever
    encoder = SentenceEncoder()
    retriever = ChromaRetriever(collection_name=collection_name)
    
    # Clear existing collection if needed
    if retriever.get_collection_count() > 0:
        print(f"Collection already has {retriever.get_collection_count()} documents")
        response = input("Delete existing collection? (y/n): ")
        if response.lower() == 'y':
            retriever.delete_collection()
            retriever = ChromaRetriever(collection_name=collection_name)
    
    # Add documents to ChromaDB
    print("Building embeddings and adding to ChromaDB...")
    documents = all_questions['question'].tolist()
    ids = [f"q_{i}" for i in range(len(documents))]
    
    retriever.add_documents(
        documents=documents,
        ids=ids,
        batch_size=batch_size
    )
    
    print(f"Successfully added {retriever.get_collection_count()} documents to ChromaDB")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Build embeddings for ChromaDB")
    parser.add_argument("--data_path", type=str, required=True, help="Path to Quora dataset CSV")
    parser.add_argument("--collection_name", type=str, default=None, help="ChromaDB collection name")
    parser.add_argument("--batch_size", type=int, default=100, help="Batch size for processing")
    
    args = parser.parse_args()
    
    build_embeddings(
        data_path=args.data_path,
        collection_name=args.collection_name,
        batch_size=args.batch_size
    )
