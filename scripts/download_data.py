"""Download with the Kaggle CLI (needs your Kaggle API token)."""
import subprocess
from app.core.config import RAW_DIR

RAW_DIR.mkdir(parents=True, exist_ok=True)
subprocess.run(["kaggle", "datasets", "download", "-d", "rounakbanik/the-movies-dataset",
                "-p", str(RAW_DIR), "--unzip"], check=True)
