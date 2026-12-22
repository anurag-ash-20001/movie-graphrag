"""Schema-checked CSV loading. Everything is read as text so bad values stay visible."""
from pathlib import Path
import pandas as pd

SCHEMAS: dict[str, set[str]] = {
    "movies_metadata.csv": {"id", "imdb_id", "title", "original_title", "overview", "release_date",
        "runtime", "budget", "revenue", "popularity", "vote_average", "vote_count", "poster_path",
        "original_language", "genres", "production_companies", "production_countries"},
    "credits.csv": {"id", "cast", "crew"},
    "keywords.csv": {"id", "keywords"},
    "links.csv": {"movieId", "imdbId", "tmdbId"},
    "ratings.csv": {"userId", "movieId", "rating", "timestamp"},
}

def check_schema(path: Path) -> list[str]:
    """Return the header, raising if the file or a required column is absent."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    columns = list(pd.read_csv(path, nrows=0).columns)
    missing = SCHEMAS[path.name] - set(columns)
    if missing:
        raise ValueError(f"{path.name} lacks columns: {sorted(missing)}")
    return columns

def load_table(path: Path) -> pd.DataFrame:
    """Load a non-ratings table as strings."""
    check_schema(path)
    return pd.read_csv(path, dtype=str, low_memory=False)
