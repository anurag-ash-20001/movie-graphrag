# Architecture and implementation plan

## Flow
CSVs -> validate/clean -> Parquet -> {Neo4j, ChromaDB, sparse rating matrix}
Query -> intent router -> {graph, vector, CF} -> normalise -> weighted rank -> diversity re-rank
-> evidence builder -> LLM (wording only) -> claim check -> FastAPI -> Streamlit

## Decisions
- **IDs:** Movie.movie_id = TMDB id. ratings.movieId is a MovieLens id and is joined only through links.csv. Ambiguous or IMDb-conflicting links are excluded.
- **Source of truth:** Neo4j for relationships; Chroma holds text plus movie_id metadata.
- **CF:** user-based, mean-centred cosine on a SciPy sparse matrix, neighbours computed on demand, with minimum overlap and similarity thresholds. Not an all-pairs user matrix.
- **Neo4j ratings:** load a configurable, reproducible user sample first; full ratings stay in Parquet.
- **Ranking:** per-query min-max of each score; a missing score is 0. Weights tuned on validation only. MMR for diversity.
- **Routing:** fixed intents mapped to parameterised Cypher templates. The LLM never writes Cypher.
- **Embeddings:** all-MiniLM-L6-v2 truncates long input (256 word pieces), so overview, genres and keywords go first and cast is capped.
- **Evidence:** typed records (graph, semantic, collaborative, interpretation). Each explanation claim cites a record id; uncited claims are dropped.
- **Evaluation:** global time cutoffs (train/validation/test), so no user's future informs another's past. vote_average, vote_count and popularity are snapshots that can leak future data, so they are excluded from offline ranking features.
- **Memory:** keep recent turns plus structured state (last movies, filters).

## Phases and exit checks
1. Inspection and cleaning: quality report reviewed on real data.
2. Neo4j: constraints, idempotent batched MERGE; counts match Parquet.
3. CF and graph recommenders: no seen movies returned.
4. Embeddings: every document id exists in Neo4j.
5. Hybrid retrieval: deduplicated, evidence attached.
6. Explanations: unsupported claim rate measured.
7. Chat with OpenAI/Ollama adapter: follow-ups resolve.
8. FastAPI and Streamlit: contract tests.
9. Experiments: three models, fixed seeds, tables and plots.
10. Docker Compose and docs: clean-machine run.
