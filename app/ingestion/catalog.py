"""Join cleaned tables into one row per movie."""
import json
import pandas as pd
from app.core.config import PROCESSED_DIR

def items(v):
    return json.loads(v) if isinstance(v, str) else []

def build_catalog() -> pd.DataFrame:
    read = lambda n: pd.read_parquet(PROCESSED_DIR / f"{n}.parquet")
    m = read("movies").merge(read("credits"), on="id", how="left").merge(read("keywords"), on="id", how="left")
    m = m[m["title"].notna()].rename(columns={"id": "movie_id"})
    for c in ("genres", "keywords", "cast", "crew", "production_companies", "production_countries"):
        m[c] = m[c].map(items)
    m["cast"] = m["cast"].map(lambda x: sorted(x, key=lambda p: p.get("order", 999))[:10])
    m["directors"] = m.pop("crew").map(lambda x: [p for p in x if p.get("job") == "Director"])
    return m
