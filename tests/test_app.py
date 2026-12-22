"""Synthetic data; Neo4j and the embedding model are replaced by fakes."""
import pandas as pd
from fastapi.testclient import TestClient
from app.api.main import app, get_engine
from app.embeddings.vector_store import Vectors
from app.evaluation.evaluate import run
from app.recommendation.engine import Engine

class FakeGraph:
    def related(self, seeds, exclude, limit=100):
        return [{"movie_id": m, "score": 1.0, "evidence": [{"type": "Genre", "name": "Drama", "seed": "M1"}]}
                for m in (4, 5) if m not in exclude]

def make(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path))
    cat = pd.DataFrame([{"movie_id": i, "title": f"M{i}", "release_year": 2000, "overview": "x", "poster_path": None,
        "genres": [{"name": "Drama"}], "keywords": [], "directors": [], "cast": [],
        "vote_average": 8, "vote_count": 100} for i in range(1, 7)])
    vectors = Vectors(lambda texts: [[1.0, len(t) / 100] for t in texts])
    vectors.build(cat)
    rows = [(u, m, r) for u in (1, 2, 3) for m, r in ((1, 5), (2, 4), (3, 1))] + [(2, 4, 5), (3, 4, 5)]
    return Engine(cat, pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"]), FakeGraph(), vectors)

def test_end_to_end(tmp_path, monkeypatch):
    engine = make(tmp_path, monkeypatch)
    app.dependency_overrides[get_engine] = lambda: engine
    api = TestClient(app)
    res = api.post("/recommendations/personalized", json={"user_id": 1}).json()["results"]
    assert res[0]["movie_id"] == 4 and not {1, 2, 3} & {r["movie_id"] for r in res}
    assert {e["source"] for e in res[0]["evidence"]} == {"graph", "semantic", "collaborative"}
    assert api.get("/movies/99").status_code == 404
    assert api.get("/stats").status_code == 200
    first = api.post("/chat", json={"message": "Recommend movies similar to M1"}).json()
    assert first["results"]
    why = api.post("/chat", json={"message": "Why?", "state": first["state"]}).json()
    assert len(why["results"]) == 1
    assert api.post("/chat", json={"message": "Compare M1 and M2"}).status_code == 200
    assert run(engine, pd.Series({1: {4}}), [0.4, 0.3, 0.3])["recall"] == 1
    app.dependency_overrides.clear()
