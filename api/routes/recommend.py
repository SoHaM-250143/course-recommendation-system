from fastapi import APIRouter
from src.preprocessing import load_datasets
from src.content_based import ContentRecommender
from src.collaborative import CollaborativeRecommender
from src.ir_engine import IREngine
from src.hybrid import HybridRecommender

router = APIRouter()

courses, users, interactions = load_datasets()
ir = IREngine(courses)
content = ContentRecommender(courses, interactions)
cf = CollaborativeRecommender(courses, interactions)
hybrid = HybridRecommender(ir, content, cf, courses)

@router.get("/recommend")
def recommend(user_id: int, query: str = "", top_n: int = 5):
    results = hybrid.recommend(user_id=user_id, query=query, top_n=top_n)
    return results.to_dict(orient="records")
