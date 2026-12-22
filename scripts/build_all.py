"""Catalog -> Neo4j -> Chroma. Run after scripts.ingest_data. Safe to re-run."""
import json
import os
import pandas as pd
from app.core.config import PROCESSED_DIR
from app.embeddings.vector_store import Vectors
from app.graph.neo4j_store import Graph
from app.ingestion.catalog import build_catalog

catalog = build_catalog()
saved = catalog.copy()
for c in ("genres", "keywords", "cast", "directors", "production_companies", "production_countries"):
    saved[c] = saved[c].map(json.dumps)
saved.to_parquet(PROCESSED_DIR / "catalog.parquet", index=False)
mod = int(os.getenv("RATING_USER_SAMPLE_MOD", "100"))
ratings = pd.read_parquet(PROCESSED_DIR / "ratings.parquet", columns=["user_id", "movie_id", "rating", "timestamp"],
                          filters=None)
ratings = ratings[(ratings["user_id"] % mod == 0) & ratings["movie_id"].isin(catalog["movie_id"])]
print(f"Loading {len(catalog)} movies and {len(ratings)} sampled ratings into Neo4j", flush=True)
Graph().load(catalog, ratings)
print("Building embeddings", flush=True)
Vectors().build(catalog)
print("Done")
