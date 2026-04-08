"""
Utility functions for Course Recommendation System
- Save & load models
- Normalize scores
- Pretty print results
"""

import joblib
import numpy as np
import pandas as pd


def save_model(model, path: str):
    """
    Save a trained model to file.
    
    Args:
        model: Trained model object
        path (str): File path to save
    """
    joblib.dump(model, path)
    print(f"✅ Model saved at {path}")


def load_model(path: str):
    """
    Load a trained model from file.
    
    Args:
        path (str): Path to saved model
    
    Returns:
        object: Loaded model
    """
    return joblib.load(path)


def normalize_scores(scores: np.ndarray):
    """
    Normalize scores between 0 and 1.
    
    Args:
        scores (np.ndarray): Raw score array
    
    Returns:
        np.ndarray: Normalized scores
    """
    if len(scores) == 0:
        return scores
    min_val, max_val = np.min(scores), np.max(scores)
    if max_val - min_val == 0:
        return np.zeros_like(scores)
    return (scores - min_val) / (max_val - min_val)


def print_recommendations(df: pd.DataFrame, top_n: int = 5):
    """
    Print top-N recommendations in a clean format.
    
    Args:
        df (pd.DataFrame): Recommendation results with ['course_id','title']
        top_n (int): Number of recommendations to display
    """
    print("\n📚 Top Recommendations:")
    for i, row in df.head(top_n).iterrows():
        print(f"{i+1}. {row['title']} (Course ID: {row['course_id']})")


# Quick test
if __name__ == "__main__":
    import numpy as np
    dummy_scores = np.array([10, 20, 30, 40, 50])
    print("Normalized:", normalize_scores(dummy_scores))

    # Fake recommendation DataFrame
    test_df = pd.DataFrame({
        "course_id": [1, 2, 3],
        "title": ["Intro to Python", "ML Basics", "Deep Learning"]
    })
    print_recommendations(test_df)
