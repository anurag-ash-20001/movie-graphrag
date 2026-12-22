"""FastAPI routes. Recommendation logic lives in the engine."""
import logging
from functools import lru_cache
from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from neo4j.exceptions import Neo4jError, ServiceUnavailable
from pydantic import BaseModel, Field
from app.rag.chat import chat
from app.recommendation.engine import load_engine

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Movie GraphRAG")
engine = lru_cache(maxsize=1)(load_engine)

def get_engine():
    return engine()

class Req(BaseModel):
    k: int = Field(10, ge=1, le=50)
class Personal(Req):
    user_id: int | None = None
    ratings: dict[int, float] | None = None
class ById(Req):
    movie_id: int
class Explain(Personal):
    movie_id: int
    seed_movie_id: int | None = None
class Query(Req):
    query: str = Field(min_length=2, max_length=500)
class Chat(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    user_id: int | None = None
    state: dict | None = None
class Results(BaseModel):
    results: list[dict]

@app.exception_handler(KeyError)
def not_found(_, exc):
    return JSONResponse({"detail": str(exc)}, 404)

@app.exception_handler(ServiceUnavailable)
@app.exception_handler(Neo4jError)
def graph_down(_, exc):
    logging.error("Neo4j error: %s", exc)
    return JSONResponse({"detail": "Graph database error"}, 503)

def taste(e, r):
    return r.ratings or (e.profile(r.user_id) if r.user_id else {})

@app.post("/recommendations/personalized", response_model=Results)
def personalized(r: Personal, e=Depends(get_engine)):
    return {"results": e.recommend(taste(e, r), k=r.k, user_id=r.user_id)}

@app.post("/recommendations/similar", response_model=Results)
def similar(r: ById, e=Depends(get_engine)):
    e.movie(r.movie_id)
    return {"results": e.recommend(seeds=[r.movie_id], k=r.k)}

@app.post("/recommendations/explain", response_model=Results)
def explain(r: Explain, e=Depends(get_engine)):
    e.movie(r.movie_id)
    seeds = [r.seed_movie_id] if r.seed_movie_id else None
    return {"results": e.recommend(taste(e, r), seeds, k=1, user_id=r.user_id, only=r.movie_id)}

@app.post("/search/semantic", response_model=Results)
def semantic(r: Query, e=Depends(get_engine)):
    return {"results": e.recommend(query=r.query, k=r.k)}

@app.post("/search/graph", response_model=Results)
def graph(r: ById, e=Depends(get_engine)):
    e.movie(r.movie_id)
    return {"results": e.recommend(seeds=[r.movie_id], k=r.k, weights=[0, 1, 0])}

@app.post("/chat")
def talk(r: Chat, e=Depends(get_engine)):
    return chat(e, r.message, r.user_id, r.state)

@app.get("/movies/{movie_id}")
def movie(movie_id: int, e=Depends(get_engine)):
    return e.movie(movie_id)

@app.get("/movies/{movie_id}/similar", response_model=Results)
def movie_similar(movie_id: int, e=Depends(get_engine)):
    return similar(ById(movie_id=movie_id), e)

@app.get("/stats")
def stats(e=Depends(get_engine)):
    return {"movies": len(e.cat), "users": len(e.users), "ratings": len(e.ratings),
            "actors": len({a["id"] for c in e.cat["cast"] for a in c}),
            "directors": len({d["id"] for c in e.cat["directors"] for d in c}),
            "genres": e.cat["genres"].explode().dropna().map(lambda g: g["name"]).value_counts().to_dict()}

@app.get("/health")
def health():
    return {"status": "ok"}
