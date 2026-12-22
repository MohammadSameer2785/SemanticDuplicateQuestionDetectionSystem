"""
End-to-end evaluation script for Classification and Retrieval pipelines
on the Quora Question Pairs dataset.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import paired_cosine_distances
from sklearn.model_selection import train_test_split

from app.config import settings
from app.embeddings.encoder import SentenceEncoder
from app.evaluation.metrics import ClassificationMetrics, RetrievalMetrics
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.rrf import reciprocal_rank_fusion


def evaluate_classification(df: pd.DataFrame, encoder: SentenceEncoder, reranker: CrossEncoderReranker):
    """Evaluate classification models on a held-out test split."""
    train_df, test_df = train_test_split(
        df, test_size=0.25, random_state=42, stratify=df["is_duplicate"]
    )
    y_train = train_df["is_duplicate"].astype(int).tolist()
    y_test = test_df["is_duplicate"].astype(int).tolist()

    q1_test = test_df["question1"].tolist()
    q2_test = test_df["question2"].tolist()

    results = {}

    # 1. TF-IDF + Cosine Similarity
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")
    vec.fit(train_df["question1"].tolist() + train_df["question2"].tolist())
    m1 = vec.transform(q1_test)
    m2 = vec.transform(q2_test)
    tfidf_sims = (1.0 - paired_cosine_distances(m1, m2)).tolist()
    tfidf_preds = [1 if s >= 0.45 else 0 for s in tfidf_sims]
    results["TF-IDF + Cosine"] = ClassificationMetrics.compute_metrics(y_test, tfidf_preds, tfidf_sims)

    # 2. TF-IDF + Logistic Regression
    m1_tr = vec.transform(train_df["question1"].tolist())
    m2_tr = vec.transform(train_df["question2"].tolist())
    x_train = np.abs(m1_tr - m2_tr)
    x_test = np.abs(m1 - m2)
    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    clf.fit(x_train, y_train)
    lr_probs = clf.predict_proba(x_test)[:, 1].tolist()
    lr_preds = clf.predict(x_test).tolist()
    results["TF-IDF + Logistic Regression"] = ClassificationMetrics.compute_metrics(y_test, lr_preds, lr_probs)

    # 3. Bi-Encoder (Sentence Transformer)
    e1 = encoder.encode_batch(q1_test, batch_size=64, show_progress=False)
    e2 = encoder.encode_batch(q2_test, batch_size=64, show_progress=False)
    norms = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    bi_sims = np.where(norms > 0, np.sum(e1 * e2, axis=1) / norms, 0.0).tolist()
    bi_preds = [1 if s >= 0.72 else 0 for s in bi_sims]
    results["Sentence Transformer (Bi-Encoder)"] = ClassificationMetrics.compute_metrics(y_test, bi_preds, bi_sims)

    # 4. Cross-Encoder
    ce_scores = [reranker.score_pair(a, b) for a, b in zip(q1_test, q2_test)]
    ce_preds = [1 if s >= 0.50 else 0 for s in ce_scores]
    results["Cross-Encoder Reranker"] = ClassificationMetrics.compute_metrics(y_test, ce_preds, ce_scores)

    # Round all values
    for model_name, metrics in results.items():
        results[model_name] = {k: round(float(v), 4) for k, v in metrics.items()}

    return results


def evaluate_retrieval(df: pd.DataFrame, encoder: SentenceEncoder, reranker: CrossEncoderReranker, num_queries: int = 100):
    """Evaluate retrieval (BM25, Vector, Hybrid RRF, Hybrid + Cross-Encoder) on duplicate pairs."""
    dup_df = df[df["is_duplicate"] == 1].head(num_queries).reset_index(drop=True)
    non_dup_pool = df[df["is_duplicate"] == 0]["question2"].head(400).tolist()

    corpus = dup_df["question2"].tolist() + non_dup_pool
    # Deduplicate while preserving index order
    seen = set()
    unique_corpus = []
    for q in corpus:
        if q not in seen:
            seen.add(q)
            unique_corpus.append(q)

    doc_to_id = {q: f"doc_{i}" for i, q in enumerate(unique_corpus)}
    corpus_embs = encoder.encode_batch(unique_corpus, batch_size=64, show_progress=False)
    corpus_norms = np.linalg.norm(corpus_embs, axis=1, keepdims=True)
    corpus_embs_norm = corpus_embs / np.maximum(corpus_norms, 1e-12)

    bm25 = BM25Retriever()
    bm25.index_documents(unique_corpus)

    bm25_queries, vec_queries, hybrid_queries, rerank_queries = [], [], [], []

    for _, row in dup_df.iterrows():
        q1 = row["question1"]
        target_id = doc_to_id[row["question2"]]
        relevant = {target_id}

        # Vector search
        q_emb = encoder.encode(q1)[0]
        q_norm = np.linalg.norm(q_emb)
        q_emb_norm = q_emb / (q_norm if q_norm > 0 else 1.0)
        sims = corpus_embs_norm @ q_emb_norm
        top_vec_idx = np.argsort(sims)[::-1][:20]
        vec_res = [
            {"id": f"doc_{idx}", "question": unique_corpus[idx], "score": float(sims[idx])}
            for idx in top_vec_idx
        ]

        # BM25 search
        bm25_res_raw = bm25.search(q1, top_k=20)
        bm25_res = [
            {"id": f"doc_{r['id']}", "question": r["question"], "score": r["score"]}
            for r in bm25_res_raw
        ]

        # Hybrid RRF
        hybrid_res = reciprocal_rank_fusion([vec_res, bm25_res], k=60, top_k=20)

        # Hybrid + Cross-Encoder
        rerank_res = reranker.rerank(q1, hybrid_res, top_k=10)

        bm25_queries.append({"relevant": relevant, "retrieved": [r["id"] for r in bm25_res[:10]]})
        vec_queries.append({"relevant": relevant, "retrieved": [r["id"] for r in vec_res[:10]]})
        hybrid_queries.append({"relevant": relevant, "retrieved": [r["id"] for r in hybrid_res[:10]]})
        rerank_queries.append({"relevant": relevant, "retrieved": [r["id"] for r in rerank_res[:10]]})

    retrieval_results = {
        "BM25": RetrievalMetrics.compute_retrieval_metrics(bm25_queries, k_values=[1, 5, 10]),
        "Dense Vector (Bi-Encoder)": RetrievalMetrics.compute_retrieval_metrics(vec_queries, k_values=[1, 5, 10]),
        "Hybrid (Vector + BM25 RRF)": RetrievalMetrics.compute_retrieval_metrics(hybrid_queries, k_values=[1, 5, 10]),
        "Hybrid + Cross-Encoder": RetrievalMetrics.compute_retrieval_metrics(rerank_queries, k_values=[1, 5, 10]),
    }

    for name, metrics in retrieval_results.items():
        retrieval_results[name] = {k: round(float(v), 4) for k, v in metrics.items()}

    return retrieval_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate classification and retrieval pipelines")
    parser.add_argument("--data_path", type=str, default=os.path.join(settings.DATA_PATH, "questions.csv"))
    parser.add_argument("--sample_size", type=int, default=1200, help="Number of pairs to sample for evaluation")
    parser.add_argument("--output_path", type=str, default=settings.EVAL_RESULTS_PATH)
    args = parser.parse_args()

    t0 = time.perf_counter()
    df = pd.read_csv(args.data_path).dropna(subset=["question1", "question2", "is_duplicate"])
    df["question1"] = df["question1"].astype(str)
    df["question2"] = df["question2"].astype(str)
    df["is_duplicate"] = df["is_duplicate"].astype(int)

    if args.sample_size and len(df) > args.sample_size:
        df = df.sample(n=args.sample_size, random_state=42).reset_index(drop=True)

    print(f"Evaluating on {len(df)} question pairs...")
    encoder = SentenceEncoder()
    reranker = CrossEncoderReranker()

    cls_results = evaluate_classification(df, encoder, reranker)
    ret_results = evaluate_retrieval(df, encoder, reranker, num_queries=min(100, int((df["is_duplicate"] == 1).sum())))

    output = {
        "sample_size": len(df),
        "bi_encoder_model": settings.SENTENCE_TRANSFORMER_MODEL,
        "cross_encoder_model": settings.CROSS_ENCODER_MODEL,
        "classification": cls_results,
        "retrieval": ret_results,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(json.dumps(output, indent=2))
    print(f"Saved evaluation results to {args.output_path}")


if __name__ == "__main__":
    main()
