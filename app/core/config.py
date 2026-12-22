"""Paths and limits, overridable through environment variables."""
import os
from pathlib import Path

RAW_DIR = Path(os.getenv("RAW_DATA_DIR", "data/raw"))
PROCESSED_DIR = Path(os.getenv("PROCESSED_DATA_DIR", "data/processed"))
CHUNK_SIZE = int(os.getenv("RATINGS_CHUNK_SIZE", "500000"))
