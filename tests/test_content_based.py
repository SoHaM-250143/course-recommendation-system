import pytest
from preprocessing import load_datasets
from content_based import ContentRecommender

def test_content_recommend():
    courses, users, interactions = load_datasets()
    content = ContentRecommender(courses, interactions)
    results = content.recommend(user_id=101, top_n=3)
    # Should return a DataFrame (not empty if user has history)
    assert isinstance(results, type(courses))
    if not results.empty:
        assert "title" in results.columns
