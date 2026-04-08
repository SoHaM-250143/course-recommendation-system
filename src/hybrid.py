"""
Hybrid Recommendation System
- Combines IR, Content-Based, and Collaborative Filtering
"""

import pandas as pd
import numpy as np


class HybridRecommender:
    def __init__(self, ir_model, content_model, cf_model, courses: pd.DataFrame):
        """
        Initialize Hybrid Recommender.

        Args:
            ir_model: IREngine instance
            content_model: ContentRecommender instance
            cf_model: CollaborativeRecommender instance
            courses (pd.DataFrame): Course dataset
        """
        self.ir_model = ir_model
        self.content_model = content_model
        self.cf_model = cf_model
        self.courses = courses.copy()

    def recommend(self, user_id: int, query: str = None, top_n: int = 5,
                  alpha: float = 0.35, beta: float = 0.25, gamma: float = 0.35, delta: float = 0.05):
        """
        Generate hybrid recommendations by combining IR + Content + CF + Popularity.

        Args:
            user_id (int): Target user
            query (str): Optional search query (for IR)
            top_n (int): Number of results to return
            alpha (float): Weight for IR score
            beta (float): Weight for Content-based score
            gamma (float): Weight for Collaborative Filtering score
            delta (float): Weight for popularity score

        Returns:
            pd.DataFrame: Top-N recommended courses
        """

        n_courses = len(self.courses)

        # Initialize score arrays
        ir_scores = np.zeros(n_courses)
        content_scores = np.zeros(n_courses)
        cf_scores = np.zeros(n_courses)
        popularity = self.courses["rating"].values

        # --- IR scores ---
        if query:
            ir_results = self.ir_model.search(query, top_n=n_courses)
            for _, row in ir_results.iterrows():
                idx = self.courses[self.courses["course_id"] == row["course_id"]].index[0]
                ir_scores[idx] = row["similarity"]

        # --- Content-based scores ---
        content_results = self.content_model.recommend(user_id, top_n=n_courses)
        for _, row in content_results.iterrows():
            idx = self.courses[self.courses["course_id"] == row["course_id"]].index[0]
            content_scores[idx] = row["similarity"]

        # --- Collaborative Filtering scores ---
        cf_results = self.cf_model.recommend(user_id, top_n=n_courses)
        for _, row in cf_results.iterrows():
            idx = self.courses[self.courses["course_id"] == row["course_id"]].index[0]
            cf_scores[idx] = row["score"]

        # --- Final score ---
        final_scores = alpha * ir_scores + beta * content_scores + gamma * cf_scores + delta * popularity

        # Get top-N recommendations
        top_idx = final_scores.argsort()[-top_n:][::-1]
        results = self.courses.iloc[top_idx][["course_id", "title", "rating"]]
        results["final_score"] = final_scores[top_idx]

        return results.reset_index(drop=True)


# Quick test
if __name__ == "__main__":
    from preprocessing import load_datasets
    from ir_engine import IREngine
    from content_based import ContentRecommender
    from collaborative import CollaborativeRecommender

    # Load data
    courses, users, interactions = load_datasets()

    # Build models
    ir = IREngine(courses)
    content = ContentRecommender(courses, interactions)
    cf = CollaborativeRecommender(courses, interactions)

    # Hybrid system
    hybrid = HybridRecommender(ir, content, cf, courses)

    print("🔀 Hybrid recommendations for user 101 (query='data science'):")
    print(hybrid.recommend(user_id=101, query="data science", top_n=5))
