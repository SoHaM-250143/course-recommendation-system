"""
Collaborative Filtering
- Recommend courses based on behavior of similar users
- Uses implicit ALS (Alternating Least Squares) model
"""

import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares


class CollaborativeRecommender:
    def __init__(self, courses: pd.DataFrame, interactions: pd.DataFrame, factors: int = 20):
        """
        Initialize Collaborative Filtering Recommender.

        Args:
            courses (pd.DataFrame): Course dataset with ['course_id','title','rating']
            interactions (pd.DataFrame): User-course interactions ['user_id','course_id','action','rating']
            factors (int): Number of latent factors for ALS
        """
        self.courses = courses.copy()
        self.interactions = interactions.copy()

        # Encode user_id and course_id into categorical codes
        self.interactions["user_idx"] = self.interactions["user_id"].astype("category").cat.codes
        self.interactions["course_idx"] = self.interactions["course_id"].astype("category").cat.codes

        self.user_map = dict(enumerate(self.interactions["user_id"].astype("category").cat.categories))
        self.course_map = dict(enumerate(self.interactions["course_id"].astype("category").cat.categories))

        # Build user-item matrix
        self.user_item_matrix = sp.coo_matrix(
            (self.interactions["rating"],
             (self.interactions["user_idx"], self.interactions["course_idx"]))
        )

        # Train ALS model
        self.model = AlternatingLeastSquares(factors=factors, regularization=0.1, iterations=20)
        self.model.fit(self.user_item_matrix.T)

    def recommend(self, user_id: int, top_n: int = 5):
        """
        Recommend courses for a given user using ALS collaborative filtering.

        Args:
            user_id (int): Target user
            top_n (int): Number of results

        Returns:
            pd.DataFrame: Top-N recommended courses
        """
        if user_id not in self.interactions["user_id"].unique():
            return pd.DataFrame(columns=["course_id", "title", "score"])

        # Map user_id to internal index
        user_idx = list(self.user_map.keys())[list(self.user_map.values()).index(user_id)]

        # Get recommendations
        recs = self.model.recommend(user_idx, self.user_item_matrix.tocsr()[user_idx], N=top_n)

        # Convert back to original course IDs
        rec_courses = []
        for course_idx, score in recs:
            course_id = self.course_map[course_idx]
            row = self.courses[self.courses["course_id"] == course_id].iloc[0]
            rec_courses.append({"course_id": course_id, "title": row["title"], "score": score})

        return pd.DataFrame(rec_courses)


# Quick test
if __name__ == "__main__":
    from preprocessing import load_datasets

    courses, users, interactions = load_datasets()
    cf = CollaborativeRecommender(courses, interactions)

    print("🤝 Collaborative filtering recommendations for user 102:")
    print(cf.recommend(102, top_n=5))
