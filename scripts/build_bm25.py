"""
Script to build BM25 index from Quora dataset.
"""
import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import pandas as pd
from app.config import settings
from app.preprocessing.text import TextPreprocessor
from app.retrieval.bm25 import BM25Retriever


def build_bm25_index(
    data_path: str,
    output_path: str = None,
    max_questions: int = None,
):
    """Build BM25 index and save to disk."""
    print(f"Loading dataset from {data_path}")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} rows")

    q1 = df["question1"].dropna().astype(str).str.strip()
    q2 = df["question2"].dropna().astype(str).str.strip()
    all_questions = pd.concat([q1, q2], ignore_index=True)
    all_questions = all_questions[all_questions != ""].drop_duplicates().reset_index(drop=True)

    if max_questions is not None and max_questions > 0:
        all_questions = all_questions.iloc[:max_questions]

    print(f"Indexing {len(all_questions)} unique questions with BM25...")

    preprocessor = TextPreprocessor()
    retriever = BM25Retriever(preprocessor=preprocessor)
    retriever.index_documents(all_questions.tolist())

    if output_path is None:
        output_path = settings.BM25_INDEX_PATH

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"Saving BM25 retriever to {output_path}")
    with open(output_path, "wb") as f:
        pickle.dump(retriever, f)

    print(f"Successfully saved BM25 retriever with {retriever.get_document_count()} documents")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build BM25 index")
    parser.add_argument("--data_path", type=str, required=True, help="Path to Quora dataset CSV")
    parser.add_argument("--output_path", type=str, default=None, help="Path to save BM25 retriever")
    parser.add_argument("--max_questions", type=int, default=None, help="Max unique questions to index")

    args = parser.parse_args()
    build_bm25_index(
        data_path=args.data_path,
        output_path=args.output_path,
        max_questions=args.max_questions,
    )
