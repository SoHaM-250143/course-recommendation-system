"""
Streamlit Frontend for Course Recommendation System
"""

import streamlit as st
import requests

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="📚 Course Recommendation System", layout="wide")

st.title("🎓 Personalized Course Recommendation System")

# Sidebar for mode selection
mode = st.sidebar.radio("Choose Mode", ["Search Courses", "Get Recommendations"])

if mode == "Search Courses":
    st.subheader("🔍 Search for Courses")
    query = st.text_input("Enter keywords (e.g., 'machine learning')")
    top_n = st.slider("Number of results", 1, 10, 5)

    if st.button("Search"):
        response = requests.get(f"{API_BASE}/search", params={"query": query, "top_n": top_n})
        if response.status_code == 200:
            results = response.json()
            for r in results:
                st.write(f"**{r['title']}** (⭐ {r['rating']})")
        else:
            st.error("Error fetching results")

elif mode == "Get Recommendations":
    st.subheader("🎯 Personalized Recommendations")
    user_id = st.number_input("Enter User ID", min_value=1, value=101)
    query = st.text_input("Optional search query (e.g., 'data science')")
    top_n = st.slider("Number of results", 1, 10, 5)

    if st.button("Recommend"):
        response = requests.get(f"{API_BASE}/recommend", 
                                params={"user_id": user_id, "query": query, "top_n": top_n})
        if response.status_code == 200:
            results = response.json()
            for r in results:
                st.write(f"**{r['title']}** (⭐ {r['rating']})")
        else:
            st.error("Error fetching recommendations")
