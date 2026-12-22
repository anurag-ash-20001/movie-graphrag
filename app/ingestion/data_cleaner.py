"""Validation, cleaning and quality statistics. Source files are never modified."""
import ast
import json
from pathlib import Path
from typing import Any
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from .data_loader import check_schema, load_table

JSON_COLUMNS = {"genres", "production_companies", "production_countries", "cast", "crew", "keywords"}
NUMERIC = ["runtime", "budget", "revenue", "popularity", "vote_average", "vote_count"]

def parse_list(value: Any) -> list[dict] | None:
    """Parse a JSON or Python-literal list of objects; None means missing or invalid."""
    if not isinstance(value, str):
        return None
    for parser in (json.loads, ast.literal_eval):
        try:
            result = parser(value)
        except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
            continue
        if isinstance(result, list) and all(isinstance(x, dict) for x in result):
            return result
    return None

def to_id(series: pd.Series) -> pd.Series:
    """Positive integer IDs; anything else (dates, fractions, text) becomes NA."""
    n = pd.to_numeric(series, errors="coerce")
    return n.where((n > 0) & (n % 1 == 0)).astype("Int64")

def clean_table(df: pd.DataFrame, name: str, report: dict) -> pd.DataFrame:
    """Drop invalid IDs, resolve duplicates and normalise list columns."""
    stats: dict[str, Any] = {"rows_in": len(df), "columns": list(df.columns),
        "missing": df.isna().sum().to_dict(), "exact_duplicates": int(df.duplicated().sum())}
    df = df.drop_duplicates().assign(id=lambda d: to_id(d["id"]))
    stats["invalid_ids"] = int(df["id"].isna().sum())
    df = df.dropna(subset=["id"]).copy()
    for col in JSON_COLUMNS & set(df.columns):
        parsed = df[col].map(parse_list)
        stats[f"invalid_{col}"] = int((parsed.isna() & df[col].notna()).sum())
        df[col] = parsed.map(lambda x: None if x is None else json.dumps(x))
    stats["conflicting_ids"] = int(df.loc[df["id"].duplicated(keep=False), "id"].nunique())
    # Keep the most complete row for each ID; ties keep the first in file order.
    order = df.notna().sum(axis=1).sort_values(ascending=False, kind="stable").index
    df = df.loc[order].drop_duplicates("id").sort_values("id")
    stats["rows_out"] = len(df)
    report[name] = stats
    return df

def clean_movies(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Type numeric and date fields."""
    df = clean_table(df, "movies_metadata", report)
    for col in NUMERIC:
        parsed = pd.to_numeric(df[col], errors="coerce")
        parsed = parsed.where(parsed >= 0)
        report["movies_metadata"][f"invalid_{col}"] = int((parsed.isna() & df[col].notna()).sum())
        df[col] = parsed
    # Zero means unknown for these fields.
    for col in ("runtime", "budget", "revenue"):
        df[col] = df[col].mask(df[col] == 0)
    dates = pd.to_datetime(df["release_date"], format="%Y-%m-%d", errors="coerce")
    report["movies_metadata"]["invalid_release_date"] = int((dates.isna() & df["release_date"].notna()).sum())
    df["release_date"] = dates.dt.strftime("%Y-%m-%d")
    df["release_year"] = dates.dt.year.astype("Int64")
    return df

def clean_links(df: pd.DataFrame, movies: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Keep only unambiguous MovieLens -> TMDB mappings that agree on IMDb ID."""
    out = pd.DataFrame({"movielens_id": to_id(df["movieId"]), "movie_id": to_id(df["tmdbId"]),
                        "imdb_num": to_id(df["imdbId"])})
    stats: dict[str, Any] = {"rows_in": len(out), "missing_or_invalid": int(out[["movielens_id", "movie_id"]].isna().any(axis=1).sum())}
    out = out.dropna(subset=["movielens_id", "movie_id"]).drop_duplicates()
    ambiguous = out["movie_id"].duplicated(keep=False) | out["movielens_id"].duplicated(keep=False)
    stats["ambiguous"] = int(ambiguous.sum())
    out = out[~ambiguous]
    out = out[out["movie_id"].isin(movies["id"])]
    stats["not_in_metadata"] = int((~ambiguous).sum() - len(out))
    meta = to_id(movies.set_index("id")["imdb_id"].str.removeprefix("tt"))
    other = out["movie_id"].map(meta).astype("Int64")
    conflict = (out["imdb_num"] != other).fillna(False).astype(bool)
    stats["imdb_conflicts"] = int(conflict.sum())
    stats["imdb_unverifiable"] = int((out["imdb_num"].isna() | other.isna()).sum())
    out = out[~conflict]
    stats["rows_out"] = len(out)
    report["links"] = stats
    return out[["movielens_id", "movie_id"]]

def clean_ratings(path: Path, links: pd.DataFrame, target: Path, chunk_size: int, report: dict) -> None:
    """Stream ratings to Parquet, keeping the latest rating per user and movie."""
    check_schema(path)
    mapping = links.set_index("movielens_id")["movie_id"]
    schema = pa.schema([("user_id", pa.int64()), ("movielens_id", pa.int64()), ("movie_id", pa.int64()),
                        ("rating", pa.float64()), ("timestamp", pa.int64())])
    stats = dict.fromkeys(["rows_in", "invalid", "duplicates", "unmapped", "rows_out"], 0)
    carry = pd.DataFrame()
    last_user = 0
    with pq.ParquetWriter(target, schema) as writer:
        def flush(block: pd.DataFrame) -> None:
            unique = block.sort_values("timestamp", kind="stable").drop_duplicates(["userId", "movieId"], keep="last")
            stats["duplicates"] += len(block) - len(unique)
            out = unique.assign(movie_id=unique["movieId"].map(mapping))
            stats["unmapped"] += int(out["movie_id"].isna().sum())
            out = out.dropna(subset=["movie_id"]).rename(columns={"userId": "user_id", "movieId": "movielens_id"})
            stats["rows_out"] += len(out)
            writer.write_table(pa.Table.from_pandas(out[schema.names], schema=schema, preserve_index=False))

        for chunk in pd.read_csv(path, chunksize=chunk_size, dtype=str):
            stats["rows_in"] += len(chunk)
            num = chunk[["userId", "movieId", "rating", "timestamp"]].apply(pd.to_numeric, errors="coerce")
            ok = (num.notna().all(axis=1) & num["rating"].between(0.5, 5) & (num["timestamp"] > 0)
                  & (num[["userId", "movieId"]] % 1 == 0).all(axis=1))
            stats["invalid"] += int((~ok).sum())
            num = num[ok].astype({"userId": "int64", "movieId": "int64", "timestamp": "int64"})
            if num.empty:
                continue
            if num["userId"].iloc[0] < last_user or not num["userId"].is_monotonic_increasing:
                raise ValueError("ratings.csv must be sorted by userId for streaming deduplication")
            last_user = num["userId"].iloc[-1]
            block = pd.concat([carry, num]) if len(carry) else num
            tail = block["userId"] == last_user  # this user may continue in the next chunk
            carry = block[tail]
            if (~tail).any():
                flush(block[~tail])
        if len(carry):
            flush(carry)
    report["ratings"] = stats
