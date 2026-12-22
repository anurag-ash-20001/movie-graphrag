"""Synthetic fixtures only; these are not real dataset records."""
import pandas as pd
from app.ingestion.data_cleaner import clean_links, clean_ratings, clean_table, parse_list

def test_parse_list():
    assert parse_list("[{'id': 1, 'name': \"O'Brien\"}]")[0]["name"] == "O'Brien"
    assert parse_list("[]") == []
    assert parse_list("__import__('os')") is None
    assert parse_list(float("nan")) is None

def test_ids_and_duplicates():
    report = {}
    df = pd.DataFrame({"id": ["1", "1", "1997-08-20", "2.5"], "keywords": [None, "[]", "[]", "[]"]})
    out = clean_table(df, "k", report)
    assert out["id"].tolist() == [1] and out["keywords"].tolist() == ["[]"]
    assert report["k"]["invalid_ids"] == 2

def test_links_reject_conflicts_and_ambiguity():
    movies = pd.DataFrame({"id": pd.array([10, 20, 30], dtype="Int64"),
                           "imdb_id": ["tt0000001", "tt0000002", None]})
    links = pd.DataFrame({"movieId": ["1", "2", "3", "4"], "imdbId": ["1", "9", "3", "3"],
                          "tmdbId": ["10", "20", "30", "30"]})
    assert clean_links(links, movies, {})["movielens_id"].tolist() == [1]

def test_ratings_dedup_across_chunks(tmp_path):
    path = tmp_path / "ratings.csv"
    path.write_text("userId,movieId,rating,timestamp\n1,1,3,100\n1,1,5,200\n1,2,4,100\n2,1,9,100\n2,1,2,100\n")
    links = pd.DataFrame({"movielens_id": [1], "movie_id": [10]})
    report = {}
    clean_ratings(path, links, tmp_path / "out.parquet", 1, report)
    out = pd.read_parquet(tmp_path / "out.parquet")
    assert out[["user_id", "movie_id", "rating"]].values.tolist() == [[1, 10, 5], [2, 10, 2]]
    assert report["ratings"] == {"rows_in": 5, "invalid": 1, "duplicates": 1, "unmapped": 1, "rows_out": 2}
