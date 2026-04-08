import React, { useState } from "react";
import axios from "axios";
import "./App.css";

const API_BASE = "http://127.0.0.1:8000";

function App() {
  const [mode, setMode] = useState("search");
  const [query, setQuery] = useState("");
  const [userId, setUserId] = useState(101);
  const [results, setResults] = useState([]);

  const handleSearch = async () => {
    const res = await axios.get(`${API_BASE}/search`, { params: { query, top_n: 5 } });
    setResults(res.data);
  };

  const handleRecommend = async () => {
    const res = await axios.get(`${API_BASE}/recommend`, {
      params: { user_id: userId, query, top_n: 5 },
    });
    setResults(res.data);
  };

  return (
    <div className="App">
      <h1>🎓 Course Recommendation System</h1>

      <div>
        <button onClick={() => setMode("search")}>🔍 Search Courses</button>
        <button onClick={() => setMode("recommend")}>🎯 Get Recommendations</button>
      </div>

      {mode === "search" && (
        <div>
          <h2>Search Courses</h2>
          <input
            type="text"
            placeholder="Enter keywords..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <button onClick={handleSearch}>Search</button>
        </div>
      )}

      {mode === "recommend" && (
        <div>
          <h2>Recommendations</h2>
          <input
            type="number"
            value={userId}
            onChange={(e) => setUserId(e.target.value)}
          />
          <input
            type="text"
            placeholder="Optional query..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <button onClick={handleRecommend}>Recommend</button>
        </div>
      )}

      <div>
        <h3>Results</h3>
        <ul>
          {results.map((r, i) => (
            <li key={i}>
              <b>{r.title}</b> (⭐ {r.rating})
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

export default App;
