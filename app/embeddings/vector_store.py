"""ChromaDB store of movie documents."""
import os
import chromadb
import numpy as np

def document(r) -> str:
    names = lambda xs: ", ".join(x["name"] for x in xs)
    overview = r["overview"] if isinstance(r["overview"], str) else ""
    return (f"{r['title']}. {overview} Genres: {names(r['genres'])}. Keywords: {names(r['keywords'][:15])}. "
            f"Director: {names(r['directors'])}. Cast: {names(r['cast'][:5])}.")

class Vectors:
    def __init__(self, embed=None):
        if embed is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
            embed = lambda texts: model.encode(texts, normalize_embeddings=True).tolist()
        self.embed = embed
        client = chromadb.PersistentClient(path=os.getenv("CHROMA_PERSIST_DIRECTORY", "data/chroma"))
        self.col = client.get_or_create_collection("movies", metadata={"hnsw:space": "cosine"})

    def build(self, catalog, size=500):
        for i in range(0, len(catalog), size):
            rows = catalog.iloc[i:i + size].to_dict("records")
            docs = [document(r) for r in rows]
            self.col.upsert(ids=[str(r["movie_id"]) for r in rows], documents=docs, embeddings=self.embed(docs),
                            metadatas=[{"movie_id": int(r["movie_id"])} for r in rows])

    def _query(self, vector, k):
        res = self.col.query(query_embeddings=[vector], n_results=k)
        return {int(i): 1 - d for i, d in zip(res["ids"][0], res["distances"][0])}

    def search(self, text, k=100):
        return self._query(self.embed([text])[0], k)

    def similar(self, seeds, k=100):
        got = self.col.get(ids=[str(s) for s in seeds], include=["embeddings"])["embeddings"]
        return self._query(np.mean(got, axis=0).tolist(), k) if len(got) else {}
