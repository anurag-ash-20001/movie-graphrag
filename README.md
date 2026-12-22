# Explainable Movie Recommendation System

A hybrid recommender that combines **collaborative filtering**, a **Neo4j knowledge graph** and **semantic search**, and shows the evidence behind each suggestion.

> **Status:** unit and API tests pass on synthetic data. The full pipeline has **not yet been verified** on the real dataset, a live Neo4j server or Docker. No accuracy results are claimed.

## 1. Problem

Many recommenders suggest a movie without saying why, and they handle requests such as "something like Inception, but more psychological" poorly. This project aims to recommend relevant movies, accept plain-language requests and explain each pick from recorded data.

## 2. Approach

| Method | What it finds | What it misses on its own |
|---|---|---|
| Collaborative filtering | Movies liked by users with similar ratings | Movies with few or no ratings |
| Knowledge graph | Shared directors, actors, genres, keywords | Similar themes worded differently |
| Semantic search | Descriptions close in meaning | Personal taste |

## 3. Architecture

```mermaid
flowchart TD
    A[Kaggle CSV files] --> B[Validate and clean]
    B --> C[Parquet]
    C --> D[(Neo4j graph)]
    C --> E[(ChromaDB vectors)]
    C --> F[Sparse rating matrix]
    D --> G[Hybrid ranker]
    E --> G
    F --> G
    G --> H[Diversity re-ranking]
    H --> I[Evidence and reasons]
    I --> J[FastAPI]
    J --> K[Streamlit UI]
    I -. optional rewording in chat .-> L[OpenAI or Ollama]
```

## 4. How it works

### 4.1 Data cleaning
- Reads `movies_metadata`, `credits`, `keywords`, `links` and `ratings`.
- Rejects invalid IDs, parses list columns safely and resolves duplicate movie IDs by keeping the most complete row.
- `ratings.movieId` is a MovieLens ID, not a TMDB ID, so ratings are joined through `links.csv`. Ambiguous or IMDb-conflicting mappings are dropped.
- Streams ratings in chunks, keeping the latest rating per user and movie.
- Writes `data_quality_report.json`.

### 4.2 Knowledge graph
**Nodes:** User, Movie, Actor, Director, Genre, Keyword, ProductionCompany, ProductionCountry, Language.

**Relationships:** `RATED`, `ACTED_IN`, `DIRECTED`, `HAS_GENRE`, `HAS_KEYWORD`, `PRODUCED_BY`, `PRODUCED_IN`, `ORIGINALLY_IN`.

Up to 10 cast members are kept per movie. Ratings are loaded for a sample of users (1 in 100 by default).

Graph candidates must share an actor, director or keyword with a reference movie. Shared genres then add to the score. A director counts 3, an actor 2, and a keyword or genre 1.

### 4.3 Collaborative filtering
User-based cosine similarity on mean-centred ratings. It uses up to 50 neighbours, needs at least 3 movies in common and a similarity above 0.1, and needs 2 neighbours to support a movie.

A simulated profile therefore needs at least 3 ratings, not all identical, for this signal to apply.

### 4.4 Semantic search
Each movie becomes one text document (title, overview, genres, keywords, director, cast), embedded with `all-MiniLM-L6-v2` and stored in ChromaDB.

### 4.5 Ranking
Each signal is min-max scaled, then combined:

    score = 0.4 × collaborative + 0.3 × graph + 0.3 × semantic

A missing signal contributes 0. These weights are starting values, not tuned results. A genre-overlap penalty then diversifies the list.

### 4.6 Explanations
Reasons are built from evidence only: shared graph entities, a text similarity value, and the number of similar users. The score breakdown is returned with every result.

### 4.7 Chat
Simple pattern rules handle recommendations, "similar to", comparisons, "why?", and "underrated". Unusual phrasing may fall back to semantic search. An LLM, if enabled, rewords the retrieved facts. Its wording is not automatically verified.

## 5. Setup with Docker

You need Docker with Compose and the [dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset). Suggested: 16 GB RAM and 15 GB free disk.

```bash
git clone https://github.com/anurag-ash-20001/movie-graphrag.git
cd movie-graphrag
cp .env.example .env          # set NEO4J_PASSWORD (8+ characters)
mkdir -p data/raw             # put the five CSV files here
docker compose build
docker compose run --rm api python -m scripts.ingest_data
docker compose run --rm api python -m scripts.build_all
docker compose up
```

| Service | Address |
|---|---|
| Web app | http://localhost:8501 |
| API docs | http://localhost:8000/docs |
| Neo4j browser | http://localhost:7474 |

### Without Docker
Use Python 3.11 and a running Neo4j 5 server.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export NEO4J_PASSWORD=your-password
python -m scripts.ingest_data
python -m scripts.build_all
uvicorn app.api.main:app
streamlit run app/frontend/streamlit_app.py   # second terminal, same environment
```

## 6. Configuration

| Variable | Default | Purpose |
|---|---|---|
| `NEO4J_URI` | `bolt://localhost:7687` | Graph server |
| `NEO4J_USERNAME` / `NEO4J_PASSWORD` | `neo4j` / none | Login |
| `RATING_USER_SAMPLE_MOD` | `100` | Load 1 in N users into Neo4j |
| `WEIGHTS` | `0.4,0.3,0.3` | Collaborative, graph, semantic |
| `MIN_OVERLAP` / `MIN_SIMILARITY` | `3` / `0.1` | Neighbour thresholds |
| `DIVERSITY` | `0.2` | Genre-overlap penalty |
| `EMBEDDING_MODEL` | MiniLM | Rebuild into an empty Chroma folder if changed |
| `CHROMA_PERSIST_DIRECTORY` | `data/chroma` | Vector store |
| `LLM_PROVIDER` | `none` | `none`, `openai` or `ollama` |
| `LLM_MODEL`, `OPENAI_API_KEY`, `OLLAMA_BASE_URL` | | LLM settings |

Never commit `.env`.

## 7. API

| Method | Path | Purpose |
|---|---|---|
| POST | `/recommendations/personalized` | By user ID or sample ratings |
| POST | `/recommendations/similar` | Movies like a given movie |
| POST | `/recommendations/explain` | Evidence for one movie, if it is a candidate |
| POST | `/search/semantic` | Natural-language search |
| POST | `/search/graph` | Graph-only neighbours |
| POST | `/chat` | Conversation with follow-ups |
| GET | `/movies/{movie_id}` | Movie details |
| GET | `/movies/{movie_id}/similar` | Similar movies |
| GET | `/stats` | Dashboard totals |
| GET | `/health` | Process is up (does not check Neo4j) |

```bash
curl -X POST http://localhost:8000/search/semantic \
  -H "Content-Type: application/json" \
  -d '{"query": "psychological thriller about dreams", "k": 5}'
```

## 8. Tests and evaluation

```bash
docker compose run --rm api python -m pytest -q
docker compose run --rm api python -m app.evaluation.evaluate
```

Ratings are split by time: 80% training, 10% validation, 10% test. Four weight settings are compared on validation. Collaborative, graph and hybrid models are then compared on test using Precision, Recall, NDCG and MAP at 10, plus diversity, novelty, popularity, coverage and latency. Results are saved in `data/evaluation/`.

## 9. Project structure

```
app/
  api/             FastAPI routes
  core/            Settings
  ingestion/       Loading and cleaning
  graph/           Neo4j load and queries
  embeddings/      ChromaDB store
  recommendation/  Ranking engine
  rag/             Chat and LLM
  evaluation/      Experiments
  frontend/        Streamlit app
scripts/           Ingest, build, download
tests/             Synthetic-data tests
docs/              Original architecture plan
```

## 10. Limitations and future work

- Not implemented: LangChain, rate limiting, authentication, Personalized PageRank, Jaccard graph scoring, text chunking, per-segment experiments, retrieval and explanation-faithfulness metrics.
- The architecture plan in `docs/` describes some features beyond the current code.
- "Underrated" and genre filters apply to retrieved candidates, not the whole catalogue, so they may return few results.
- Next: verify on real data, publish evaluation results and add LLM tool calling.

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| Missing file or column | Check file names in `data/raw/` |
| Neo4j login fails after a password change | `docker compose down -v` (deletes the graph), then rebuild |
| Process is killed | Give Docker more memory |
| First request is slow | Data is loading into memory |
