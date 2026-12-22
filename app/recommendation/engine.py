"""Collaborative filtering, hybrid ranking, diversity and evidence-based reasons."""
import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

def normalise(s: dict) -> dict:
    if not s:
        return {}
    lo, hi = min(s.values()), max(s.values())
    return {k: (v - lo) / (hi - lo) if hi > lo else 1.0 for k, v in s.items()}

class Engine:
    def __init__(self, catalog, ratings, graph, vectors):
        self.cat = catalog.set_index("movie_id", drop=False)
        self.ratings = ratings.set_index("user_id").sort_index()
        self.graph, self.vectors = graph, vectors
        users, items = pd.Categorical(ratings["user_id"]), pd.Categorical(ratings["movie_id"])
        self.users, self.items = users.categories, items.categories
        centred = ratings["rating"] - ratings.groupby("user_id")["rating"].transform("mean")
        self.R = csr_matrix((centred, (users.codes, items.codes)), shape=(len(self.users), len(self.items)))
        self.B = self.R.copy()
        self.B.data[:] = 1
        self.norms = np.sqrt(np.asarray(self.R.multiply(self.R).sum(axis=1)).ravel())
        self.weights = [float(x) for x in os.getenv("WEIGHTS", "0.4,0.3,0.3").split(",")]
        self.min_overlap = int(os.getenv("MIN_OVERLAP", "3"))
        self.min_sim = float(os.getenv("MIN_SIMILARITY", "0.1"))
        self.diversity = float(os.getenv("DIVERSITY", "0.2"))

    def profile(self, user_id) -> dict:
        if user_id not in self.ratings.index:
            raise KeyError(f"Unknown user {user_id}")
        r = self.ratings.loc[[user_id]]
        return dict(zip(r["movie_id"].tolist(), r["rating"].tolist()))

    def cf(self, profile, user_id=None):
        if not profile:
            return {}, {}
        cols = self.items.get_indexer(list(profile))
        values = np.array(list(profile.values()), float)
        t, mask = np.zeros(len(self.items)), np.zeros(len(self.items))
        t[cols[cols >= 0]] = (values - values.mean())[cols >= 0]
        mask[cols[cols >= 0]] = 1
        denom = self.norms * np.linalg.norm(t)
        sims = np.divide(self.R @ t, denom, out=np.zeros_like(denom), where=denom > 0)
        sims[self.B @ mask < self.min_overlap] = 0
        if user_id in self.users:
            sims[self.users.get_loc(user_id)] = 0
        top = np.argsort(sims)[::-1][:50]
        top = top[sims[top] > self.min_sim]
        if not len(top):
            return {}, {}
        num, den = self.R[top].T @ sims[top], self.B[top].T @ sims[top]
        support = self.B[top].getnnz(axis=0)
        keep = np.where((support >= 2) & (num > 0))[0]
        return ({int(self.items[i]): num[i] / den[i] for i in keep},
                {int(self.items[i]): int(support[i]) for i in keep})

    def movie(self, movie_id) -> dict:
        if movie_id not in self.cat.index:
            raise KeyError(f"Unknown movie {movie_id}")
        r = self.cat.loc[movie_id]
        clean = lambda v: None if pd.isna(v) else v
        return {"movie_id": int(movie_id), "title": r["title"], "year": clean(r["release_year"]) and int(r["release_year"]),
                "overview": clean(r["overview"]), "poster_path": clean(r["poster_path"]),
                "genres": [g["name"] for g in r["genres"]], "directors": [d["name"] for d in r["directors"]],
                "cast": [a["name"] for a in r["cast"][:5]]}

    def find(self, title):
        t = self.cat["title"].str.lower()
        hits = self.cat[t == title.lower().strip()]
        if hits.empty:
            hits = self.cat[t.str.contains(title.lower().strip(), regex=False)]
        return None if hits.empty else int(hits.sort_values("vote_count", ascending=False).index[0])

    def recommend(self, profile=None, seeds=None, query=None, k=10, user_id=None,
                  weights=None, genre=None, underrated=False, only=None):
        profile, weights = profile or {}, weights or self.weights
        liked = sorted((m for m, r in profile.items() if r >= 4 and m in self.cat.index), key=lambda m: -profile[m])
        seeds = seeds or liked[:5]
        exclude = (set(profile) | set(seeds)) - {only}
        cf, support = self.cf(profile, user_id) if weights[0] else ({}, {})
        rows = self.graph.related(seeds, exclude) if seeds and weights[1] else []
        graph = {r["movie_id"]: r for r in rows}
        content = {}
        if weights[2]:
            if query:
                content = self.vectors.search(query)
            elif seeds:
                content = self.vectors.similar(seeds)
        parts = [normalise(cf), normalise({m: r["score"] for m, r in graph.items()}), normalise(content)]
        scores = {}
        for m in set().union(*parts) - exclude:
            if m not in self.cat.index or (only and m != only):
                continue
            row = self.cat.loc[m]
            if genre and genre not in [g["name"] for g in row["genres"]]:
                continue
            if underrated and not (row["vote_average"] >= 7 and 50 <= row["vote_count"] <= 1000):
                continue
            scores[m] = sum(w * p.get(m, 0) for w, p in zip(weights, parts))
        pool = sorted(scores, key=lambda m: (-scores[m], m))[:k * 5]
        sets = {m: {g["name"] for g in self.cat.loc[m]["genres"]} for m in pool}
        overlap = lambda a, b: len(sets[a] & sets[b]) / max(len(sets[a] | sets[b]), 1)
        chosen = []
        while pool and len(chosen) < k:
            best = max(pool, key=lambda m: scores[m] - self.diversity * max((overlap(m, c) for c in chosen), default=0))
            chosen.append(best)
            pool.remove(best)
        out = []
        for m in chosen:
            evidence, reasons, grouped = [], [], {}
            for e in graph.get(m, {}).get("evidence", []):
                evidence.append({"source": "graph", **e})
                grouped.setdefault((e["type"], e["seed"]), []).append(str(e["name"]))
            reasons += [f"Shares {t.lower()} {', '.join(n[:3])} with {s}." for (t, s), n in grouped.items()]
            if m in content:
                evidence.append({"source": "semantic", "similarity": round(content[m], 3)})
                reasons.append(f"Text similarity of {content[m]:.2f} to " + ("your request." if query else "the reference movies."))
            if m in cf:
                evidence.append({"source": "collaborative", "similar_users": support[m]})
                reasons.append(f"{support[m]} users with similar ratings saw it and on balance rated it above their average.")
            out.append({**self.movie(m), "score": round(scores[m], 3), "reasons": reasons, "evidence": evidence,
                        "breakdown": {n: round(w * p.get(m, 0), 3) for n, w, p in
                                      zip(("collaborative", "graph", "content"), weights, parts)}})
        return out

def load_engine() -> Engine:
    from app.core.config import PROCESSED_DIR
    from app.embeddings.vector_store import Vectors
    from app.graph.neo4j_store import Graph
    ratings = pd.read_parquet(PROCESSED_DIR / "ratings.parquet", columns=["user_id", "movie_id", "rating"])
    return Engine(pd.read_parquet(PROCESSED_DIR / "catalog.parquet").pipe(to_lists), ratings, Graph(), Vectors())

def to_lists(df):
    """Parquet returns nested lists as arrays; store them as JSON text and decode here."""
    import json
    for c in ("genres", "keywords", "cast", "directors", "production_companies", "production_countries"):
        df[c] = df[c].map(json.loads)
    return df
