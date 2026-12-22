# Explainable Movie Recommender (CF + Graph + Vector)

## Need
Docker with Compose, a Kaggle account, and (suggested) 16 GB RAM and 15 GB free disk.

## Setup
1. Unzip and `cd movie-graphrag`.
2. `cp .env.example .env` and set NEO4J_PASSWORD (8+ characters).
3. Download https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset and put
   movies_metadata.csv, credits.csv, keywords.csv, links.csv, ratings.csv in `data/raw/`.
4. `docker compose build`
5. `docker compose run --rm api python -m scripts.ingest_data`
   Then read `data/processed/data_quality_report.json`.
6. `docker compose run --rm api python -m scripts.build_all` (loads Neo4j and Chroma; can take a long time).
7. `docker compose up`
   - UI: http://localhost:8501
   - API docs: http://localhost:8000/docs
   - Neo4j browser: http://localhost:7474

The first API request is slow while data loads into memory.

## Without Docker (Python 3.11)
Run Neo4j 5 yourself, then:

    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    export NEO4J_PASSWORD=...        # PowerShell: $env:NEO4J_PASSWORD="..."
    python -m scripts.ingest_data
    python -m scripts.build_all
    uvicorn app.api.main:app
    streamlit run app/frontend/streamlit_app.py   # second terminal

## LLM (optional)
Default `none` returns the retrieved facts as text.
- OpenAI: LLM_PROVIDER=openai, LLM_MODEL=<model name>, OPENAI_API_KEY=<key>
- Ollama: LLM_PROVIDER=ollama, LLM_MODEL=<pulled model>. Outside Docker use OLLAMA_BASE_URL=http://localhost:11434
  (on Linux with Docker, Ollama must listen on an address the containers can reach).
Restart the services after editing `.env`.

## Sample questions
- Recommend movies similar to Inception that explore psychological themes
- Suggest underrated science fiction movies
- Recommend movies based on my rating history (set a user ID)
- Compare Alien and Aliens
- Why?

## Tests and evaluation
    docker compose run --rm api python -m pytest -q
    docker compose run --rm api python -m app.evaluation.evaluate
Results go to `data/evaluation/`. Weights are picked on validation, then reported on test (seed 42, up to 200 users).
Put the chosen weights in WEIGHTS.

## Design
CSV -> cleaned Parquet -> Neo4j (relationships) + Chroma (text). Ranking = weighted min-max scores
(collaborative, graph, content) plus genre diversity re-ranking. Reasons are built from retrieved evidence only.
See docs/ARCHITECTURE.md (the full plan; see Limits for what differs).

## Limits
- Not implemented: LangChain, rate limiting, Personalized PageRank, Jaccard graph scoring,
  retrieval and explanation-faithfulness metrics, per-segment experiments, text chunking (one document per movie).
- LLM wording is not automatically verified against the facts; compare it with the evidence shown.
- Chat uses simple rules, so unusual phrasing may fall back to semantic search.
- No authentication: ports are bound to localhost only.
- Old poster paths may no longer load.

## Troubleshooting
- Missing file or column: check `data/raw/` names.
- Neo4j authentication failure after changing the password: `docker compose down -v` (deletes the graph), then rebuild it.
- Process killed: give Docker more memory.
