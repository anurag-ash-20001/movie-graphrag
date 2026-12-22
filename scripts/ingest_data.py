"""Phase 1: python -m scripts.ingest_data"""
import json
import logging
from app.core.config import CHUNK_SIZE, PROCESSED_DIR, RAW_DIR
from app.ingestion.data_cleaner import clean_links, clean_movies, clean_ratings, clean_table
from app.ingestion.data_loader import SCHEMAS, check_schema, load_table

def main() -> None:
    logging.basicConfig(level=logging.INFO)
    for name in SCHEMAS:
        check_schema(RAW_DIR / name)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    movies = clean_movies(load_table(RAW_DIR / "movies_metadata.csv"), report)
    movies.to_parquet(PROCESSED_DIR / "movies.parquet", index=False)
    for name in ("credits", "keywords"):
        df = clean_table(load_table(RAW_DIR / f"{name}.csv"), name, report)
        report[name]["ids_not_in_metadata"] = int((~df["id"].isin(movies["id"])).sum())
        report[name]["movies_without_row"] = int((~movies["id"].isin(df["id"])).sum())
        df[df["id"].isin(movies["id"])].to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)
    links = clean_links(load_table(RAW_DIR / "links.csv"), movies, report)
    links.to_parquet(PROCESSED_DIR / "links.parquet", index=False)
    clean_ratings(RAW_DIR / "ratings.csv", links, PROCESSED_DIR / "ratings.parquet", CHUNK_SIZE, report)
    text = json.dumps(report, indent=2, default=int)
    (PROCESSED_DIR / "data_quality_report.json").write_text(text)
    logging.info(text)

if __name__ == "__main__":
    main()
