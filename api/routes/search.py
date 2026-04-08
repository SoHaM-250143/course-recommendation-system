from fastapi import APIRouter
from src.ir_engine import IREngine
from src.preprocessing import load_datasets

router = APIRouter()

courses, users, interactions = load_datasets()
ir = IREngine(courses)

@router.get("/search")
def search(query: str, top_n: int = 5):
    results = ir.search(query, top_n=top_n)
    return results.to_dict(orient="records")
