import pytest
from preprocessing import load_datasets
from ir_engine import IREngine

def test_ir_search():
    courses, users, interactions = load_datasets()
    ir = IREngine(courses)
    results = ir.search("python", top_n=3)
    assert not results.empty
    assert "title" in results.columns
    assert results.shape[0] <= 3
