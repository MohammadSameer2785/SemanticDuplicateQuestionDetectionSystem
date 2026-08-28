"""
Script to build BM25 index from Quora dataset.
"""
import pandas as pd
import pickle
from tqdm import tqdm
from app.preprocessing.text import TextPreprocessor
from app.retrieval.bm25 import BM25Retriever
from app.config import settings


def build_bm25_index(data_path: str,
                     output_path: str = None):
    """
    Build BM25 index and save to disk.
    
    Args:
        data_path: Path to Quora dataset CSV
        output_path: Path to save BM25 retriever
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
    
    # Initialize BM25 retriever
    preprocessor = TextPreprocessor()
    retriever = BM25Retriever(preprocessor=preprocessor)
    
    # Index documents
    print("Building BM25 index...")
    documents = all_questions['question'].tolist()
    retriever.index_documents(documents)
    
    # Save to disk
    if output_path is None:
        output_path = f"{settings.DATA_PATH}/bm25_retriever.pkl"
    
    print(f"Saving BM25 retriever to {output_path}")
    with open(output_path, 'wb') as f:
        pickle.dump(retriever, f)
    
    print(f"Successfully saved BM25 retriever with {retriever.get_document_count()} documents")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Build BM25 index")
    parser.add_argument("--data_path", type=str, required=True, help="Path to Quora dataset CSV")
    parser.add_argument("--output_path", type=str, default=None, help="Path to save BM25 retriever")
    
    args = parser.parse_args()
    
    build_bm25_index(
        data_path=args.data_path,
        output_path=args.output_path
    )
