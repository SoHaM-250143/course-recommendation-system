"""
Evaluator for Recommendation Models
- Precision@K
- Recall@K
- NDCG@K
"""

import numpy as np
import pandas as pd


def precision_at_k(recommended, relevant, k=5):
    """
    Compute Precision@K.

    Args:
        recommended (list): List of recommended course IDs
        relevant (list): List of relevant (ground truth) course IDs
        k (int): Top-K cutoff

    Returns:
        float: Precision@K
    """
    if not relevant:
        return 0.0
    rec_k = recommended[:k]
    hits = len(set(rec_k) & set(relevant))
    return hits / k


def recall_at_k(recommended, relevant, k=5):
    """
    Compute Recall@K.

    Args:
        recommended (list): List of recommended course IDs
        relevant (list): List of relevant (ground truth) course IDs
        k (int): Top-K cutoff

    Returns:
        float: Recall@K
    """
    if not relevant:
        return 0.0
    rec_k = recommended[:k]
    hits = len(set(rec_k) & set(relevant))
    return hits / len(relevant)


def ndcg_at_k(recommended, relevant, k=5):
    """
    Compute Normalized Discounted Cumulative Gain (NDCG@K).

    Args:
        recommended (list): Ranked recommended course IDs
        relevant (list): Relevant course IDs
        k (int): Top-K cutoff

    Returns:
        float: NDCG@K
    """
    if not relevant:
        return 0.0

    rec_k = recommended[:k]
    dcg = 0.0
    for i, rec in enumerate(rec_k):
        if rec in relevant:
            dcg += 1 / np.log2(i + 2)  # rank position starts at 1
    # Ideal DCG
    idcg = sum([1 / np.log2(i + 2) for i in range(min(len(relevant), k))])
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_model(model, interactions: pd.DataFrame, users: list, k=5):
    """
    Evaluate a recommendation model on multiple users.

    Args:
        model: Model with .recommend(user_id, top_n) method
        interactions (pd.DataFrame): User-course interactions ['user_id','course_id','action','rating']
        users (list): List of user IDs to evaluate
        k (int): Top-K cutoff

    Returns:
        dict: avg precision, recall, ndcg
    """
    precisions, recalls, ndcgs = [], [], []

    for user_id in users:
        # Get user history
        relevant = interactions[interactions["user_id"] == user_id]["course_id"].tolist()

        if not relevant:
            continue

        # Model recommendations
        recs_df = model.recommend(user_id, top_n=k)
        if recs_df.empty:
            continue
        recommended = recs_df["course_id"].tolist()

        # Compute metrics
        precisions.append(precision_at_k(recommended, relevant, k))
        recalls.append(recall_at_k(recommended, relevant, k))
        ndcgs.append(ndcg_at_k(recommended, relevant, k))

    return {
        "precision@k": np.mean(precisions) if precisions else 0,
        "recall@k": np.mean(recalls) if recalls else 0,
        "ndcg@k": np.mean(ndcgs) if ndcgs else 0
    }


# Quick test
if __name__ == "__main__":
    from preprocessing import load_datasets
    from ir_engine import IREngine

    courses, users, interactions = load_datasets()
    ir = IREngine(courses)

    # Just test with user IDs 101 and 102
    result = evaluate_model(ir, interactions, users=[101, 102], k=5)
    print("📊 Evaluation results (IR):", result)
