"""
Preprocessing utilities for Course Recommendation System
- Clean text (lowercase, remove punctuation, stopwords)
- Load datasets (courses, users, interactions)
"""

import pandas as pd
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(text: str) -> str:
    """
    Cleans input text by:
    - Lowercasing
    - Removing punctuation & digits
    - Removing stopwords
    
    Args:
        text (str): Raw text
    
    Returns:
        str: Cleaned text
    """
    if pd.isna(text):
        return ""

    # Lowercase
    text = text.lower()

    # Remove special characters & digits
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove stopwords
    words = [w for w in text.split() if w not in ENGLISH_STOP_WORDS]

    return " ".join(words)


def load_datasets(course_path="data/courses.csv",
                  user_path="data/users.csv",
                  interaction_path="data/interactions.csv"):
    """
    Load datasets from CSV files.

    Args:
        course_path (str): Path to courses.csv
        user_path (str): Path to users.csv
        interaction_path (str): Path to interactions.csv

    Returns:
        tuple: (courses_df, users_df, interactions_df)
    """
    courses = pd.read_csv(course_path)
    users = pd.read_csv(user_path)
    interactions = pd.read_csv(interaction_path)

    # Clean course descriptions and tags
    courses["clean_description"] = courses["description"].apply(clean_text)
    courses["clean_tags"] = courses["tags"].apply(clean_text)

    return courses, users, interactions


if __name__ == "__main__":
    # Quick test
    courses, users, interactions = load_datasets()
    print("Courses:\n", courses.head())
    print("Users:\n", users.head())
    print("Interactions:\n", interactions.head())
