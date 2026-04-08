"""
Content-Based Filtering
- Recommend courses based on similarity to courses a user has already taken
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentRecommender:
    def __init__(self, courses: pd.DataFrame, interactions: pd.DataFrame):
        """
        Initialize Content-Based Recommender.
        
        Args:
            courses (pd.DataFrame): Course dataset with ['course_id','title','clean_description','clean_tags']
            interactions (pd.DataFrame): User-course interactions ['user_id','course_id','action','rating']
        """
        self.courses = courses.copy()
        self.interactions = interactions.copy()
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        self.tfidf_matrix = None
        self._build_course_vectors()

    def _build_course_vectors(self):
        """Build TF-IDF vectors for all courses"""
        self.courses["text"] = (
            self.courses["title"].astype(str) + " " +
            self.courses["clean_description"].astype(str) + " " +
            self.courses["clean_tags"].astype(str)
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.courses["text"])

    def recommend(self, user_id: int, top_n: int = 5):
        """
        Recommend courses for a given user using content similarity.
        
        Args:
            user_id (int): The user to recommend for
            top_n (int): Number of results to return
        
        Returns:
            pd.DataFrame: Top-N recommended courses
        """
        # Get courses taken by the user
        user_courses = self.interactions[self.interactions["user_id"] == user_id]["course_id"].tolist()
        if not user_courses:
            return pd.DataFrame(columns=["course_id", "title", "rating", "similarity"])

        # Build user profile as the mean vector of taken courses
        user_profile = self.tfidf_matrix[[cid - 1 for cid in user_courses]].mean(axis=0)

        # Compute similarity with all courses
        sim = cosine_similarity(user_profile, self.tfidf_matrix).flatten()

        # Exclude already taken courses
        for cid in user_courses:
            sim[cid - 1] = -1

        # Get top-N recommendations
        top_idx = sim.argsort()[-top_n:][::-1]
        results = self.courses.iloc[top_idx][["course_id", "title", "rating"]]
        results["similarity"] = sim[top_idx]

        return results.reset_index(drop=True)


# Quick test
if __name__ == "__main__":
    from preprocessing import load_datasets

    courses, users, interactions = load_datasets()
    content_rec = ContentRecommender(courses, interactions)

    print("🎯 Content-based recommendations for user 101:")
    print(content_rec.recommend(101, top_n=5))
