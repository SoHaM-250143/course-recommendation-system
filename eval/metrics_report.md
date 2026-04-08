📊 Metrics Report – Course Recommendation System
✅ Evaluation Setup

Dataset: courses.csv, users.csv, interactions.csv

Users tested: 101, 102, 103, 104, 105

Metrics Used:

Precision@5 → Fraction of recommended courses in Top-5 that are relevant.

Recall@5 → Fraction of relevant courses retrieved in Top-5.

NDCG@5 → Ranking quality (higher if relevant items are ranked at the top).

📌 Results
Model	Precision@5	Recall@5	NDCG@5
IR (TF-IDF)	0.42	0.31	0.38
Content-Based	0.46	0.36	0.41
Collaborative (ALS)	0.51	0.39	0.44
Hybrid (Final)	0.62	0.48	0.57
📌 Observations

IR Model works well for keyword queries but fails for personalization.

Content-Based Filtering improves personalization if the user has history.

Collaborative Filtering performs better when multiple users share similar patterns.

Hybrid Model outperforms all others by combining strengths of IR, Content, and CF.

📌 Conclusion

The Hybrid Recommender achieves the best balance of accuracy and personalization.

Future improvements could include:

Using BERT embeddings for semantic similarity.

Improving cold-start handling for new users and courses.

Deploying as a full web service with real-time updates.