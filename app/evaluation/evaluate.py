"""Global temporal split: train <80%, validation 80-90% (tuning), test >=90%."""
import time
import numpy as np
import pandas as pd
from app.core.config import PROCESSED_DIR
from app.recommendation.engine import Engine, load_engine

def run(engine, truth, weights, k=10, n=200):
    users = [u for u in truth.index if u in engine.users]
    users = np.random.default_rng(42).choice(users, min(n, len(users)), replace=False)
    pop = engine.ratings["movie_id"].value_counts()
    rows, seen = [], set()
    for u in users:
        start = time.perf_counter()
        recs = engine.recommend(engine.profile(u), k=k, user_id=u, weights=weights)
        ms = (time.perf_counter() - start) * 1000
        ids, rel = [r["movie_id"] for r in recs], truth[u]
        hit = np.array([i in rel for i in ids] + [False] * (k - len(ids)))
        disc = 1 / np.log2(np.arange(2, k + 2))
        ideal = min(len(rel), k)
        pairs = [1 - len(set(a["genres"]) & set(b["genres"])) / max(len(set(a["genres"]) | set(b["genres"])), 1)
                 for i, a in enumerate(recs) for b in recs[i + 1:]]
        seen.update(ids)
        rows.append({"precision": hit.sum() / k, "recall": hit.sum() / len(rel),
            "ndcg": disc[hit].sum() / disc[:ideal].sum(),
            "map": (np.cumsum(hit) / np.arange(1, k + 1))[hit].sum() / ideal,
            "diversity": np.mean(pairs) if pairs else 0,
            "novelty": np.mean([-np.log2((pop.get(i, 0) + 1) / (len(engine.users) + 1)) for i in ids] or [0]),
            "popularity": np.mean([pop.get(i, 0) for i in ids] or [0]), "latency_ms": ms})
    return {**pd.DataFrame(rows).mean().to_dict(), "coverage": len(seen) / len(engine.cat), "users": len(rows)}

def main():
    full = load_engine()
    r = pd.read_parquet(PROCESSED_DIR / "ratings.parquet")
    a, b = r["timestamp"].quantile([0.8, 0.9])
    engine = Engine(full.cat.reset_index(drop=True), r[r["timestamp"] < a], full.graph, full.vectors)
    truth = lambda lo, hi: r[(r["timestamp"] >= lo) & (r["timestamp"] < hi) & (r["rating"] >= 4)].groupby("user_id")["movie_id"].agg(set)
    val = truth(a, b)
    grid = [[0.4, 0.3, 0.3], [0.6, 0.2, 0.2], [0.2, 0.4, 0.4], [0.8, 0.1, 0.1]]
    tuned = {str(w): run(engine, val, w) for w in grid}
    pd.DataFrame(tuned).T.to_csv("data/evaluation/validation_weights.csv")
    best = grid[int(np.argmax([v["ndcg"] for v in tuned.values()]))]
    test = truth(b, np.inf)
    table = pd.DataFrame({name: run(engine, test, w) for name, w in
        [("collaborative", [1, 0, 0]), ("graph", [0, 1, 0]), (f"hybrid {best}", best)]}).T
    table.to_csv("data/evaluation/test_results.csv")
    print(table.to_string())

if __name__ == "__main__":
    main()
