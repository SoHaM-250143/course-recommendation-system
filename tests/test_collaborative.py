import pytest
from preprocessing import load_datasets
from collaborative import CollaborativeRecommender

def test_cf_recommend():
    courses, users, interactions = load_datasets()
    cf = CollaborativeRecommender(courses, interactions)
    results = cf.recommend(user_id=102, top_n=3)
    # Ensure output is DataFrame
    assert isinstance(results, type(courses))
    if not results.empty:
        assert "title" in results.columns
        assert "score" in results.columns
