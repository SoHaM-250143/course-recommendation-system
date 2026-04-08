"""
Information Retrieval Engine
- Build TF-IDF index of courses
- Search courses by query
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class IREngine:
    def __init__(self, courses: pd.DataFrame):
        """
        Initialize the IR engine with course dataset.
        
        Args:
            courses (pd.DataFrame): Must contain ['course_id','title','clean_description','clean_tags']
        """
        self.courses = courses.copy()
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        self.tfidf_matrix = None
        self._build_index()

    def _build_index(self):
        """Build TF-IDF index on course text"""
        self.courses["text"] = (
            self.courses["title"].astype(str) + " " +
            self.courses["clean_description"].astype(str) + " " +
            self.courses["clean_tags"].astype(str)
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.courses["text"])

    def search(self, query: str, top_n: int = 5):
        """
        Search for courses relevant to a query.
        
        Args:
            query (str): Search keywords
            top_n (int): Number of results to return
        
        Returns:
            pd.DataFrame: Top-N matching courses
        """
        query_vec = self.vectorizer.transform([query])
        sim = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_idx = sim.argsort()[-top_n:][::-1]
        results = self.courses.iloc[top_idx][["course_id", "title", "rating"]]
        results["similarity"] = sim[top_idx]
        return results.reset_index(drop=True)


# Quick test
if __name__ == "__main__":
    from preprocessing import load_datasets

    courses, users, interactions = load_datasets()
    ir = IREngine(courses)

    print("🔍 Example search for 'machine learning python':")
    print(ir.search("machine learning python", top_n=5))
