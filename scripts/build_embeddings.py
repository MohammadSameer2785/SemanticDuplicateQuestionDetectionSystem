"""
Script to build embeddings for ChromaDB from Quora dataset.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import pandas as pd
from app.retrieval.chroma import ChromaRetriever


def build_embeddings(
    data_path: str,
    collection_name: str = None,
    batch_size: int = 256,
    max_questions: int = None,
    reset: bool = False,
):
    """Build embeddings and store in ChromaDB."""
    print(f"Loading dataset from {data_path}")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} rows")

    q1 = df["question1"].dropna().astype(str).str.strip()
    q2 = df["question2"].dropna().astype(str).str.strip()
    all_questions = pd.concat([q1, q2], ignore_index=True)
    all_questions = all_questions[all_questions != ""].drop_duplicates().reset_index(drop=True)

    if max_questions is not None and max_questions > 0:
        all_questions = all_questions.iloc[:max_questions]

    print(f"Indexing {len(all_questions)} unique questions into ChromaDB...")

    retriever = ChromaRetriever(collection_name=collection_name)

    if retriever.get_collection_count() > 0:
        print(f"Collection already has {retriever.get_collection_count()} documents")
        if reset:
            retriever.delete_collection()
            retriever = ChromaRetriever(collection_name=collection_name)
        else:
            response = input("Delete existing collection? (y/n): ")
            if response.lower() == "y":
                retriever.delete_collection()
                retriever = ChromaRetriever(collection_name=collection_name)

    documents = all_questions.tolist()
    ids = [f"q_{i}" for i in range(len(documents))]

    retriever.add_documents(
        documents=documents,
        ids=ids,
        batch_size=batch_size,
    )

    print(f"Successfully added {retriever.get_collection_count()} documents to ChromaDB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build embeddings for ChromaDB")
    parser.add_argument("--data_path", type=str, required=True, help="Path to Quora dataset CSV")
    parser.add_argument("--collection_name", type=str, default=None, help="ChromaDB collection name")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for processing")
    parser.add_argument("--max_questions", type=int, default=None, help="Max unique questions to index")
    parser.add_argument("--yes", action="store_true", help="Reset existing collection without prompting")

    args = parser.parse_args()
    build_embeddings(
        data_path=args.data_path,
        collection_name=args.collection_name,
        batch_size=args.batch_size,
        max_questions=args.max_questions,
        reset=args.yes,
    )
