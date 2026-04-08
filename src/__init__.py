"""
Course Recommendation System - src package

This package contains modules for:
- Data preprocessing
- Information Retrieval (IR) engine
- Content-based filtering
- Collaborative filtering
- Hybrid recommendation system
- Evaluation utilities
"""

from .preprocessing import clean_text
from .ir_engine import search_courses
from .content_based import recommend_content
from .collaborative import recommend_cf
from .hybrid import hybrid_recommend
from .evaluator import evaluate_model

__all__ = [
    "clean_text",
    "search_courses",
    "recommend_content",
    "recommend_cf",
    "hybrid_recommend",
    "evaluate_model"
]
