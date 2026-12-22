"""Neo4j schema, batched idempotent loading and parameterised retrieval."""
import os
from neo4j import GraphDatabase

# label: (key, relationship, points_to_movie, catalog column, source id field)
LINKS = {"Actor": ("actor_id", "ACTED_IN", True, "cast", "id"),
    "Director": ("director_id", "DIRECTED", True, "directors", "id"),
    "Genre": ("genre_id", "HAS_GENRE", False, "genres", "id"),
    "Keyword": ("keyword_id", "HAS_KEYWORD", False, "keywords", "id"),
    "ProductionCompany": ("company_id", "PRODUCED_BY", False, "production_companies", "id"),
    "ProductionCountry": ("country_code", "PRODUCED_IN", False, "production_countries", "iso_3166_1"),
    "Language": ("language_code", "ORIGINALLY_IN", False, "original_language", "code")}
PROPS = ["movie_id", "title", "original_title", "overview", "release_date", "release_year", "runtime",
         "budget", "revenue", "popularity", "vote_average", "vote_count", "imdb_id", "poster_path"]
RELATED = """
MATCH (s:Movie)--(x:Actor|Director|Keyword)--(m:Movie)
WHERE s.movie_id IN $seeds AND m <> s AND NOT m.movie_id IN $exclude
WITH s, m, collect(DISTINCT x) AS xs
OPTIONAL MATCH (s)-[:HAS_GENRE]->(g:Genre)<-[:HAS_GENRE]-(m)
WITH s, m, xs + collect(DISTINCT g) AS shared
UNWIND shared AS x
WITH m, collect({type: labels(x)[0], name: x.name, seed: s.title}) AS evidence
RETURN m.movie_id AS movie_id, evidence, reduce(t = 0.0, e IN evidence |
  t + CASE e.type WHEN 'Director' THEN 3 WHEN 'Actor' THEN 2 ELSE 1 END) AS score
ORDER BY score DESC LIMIT $limit
"""

class Graph:
    def __init__(self):
        self.driver = GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            auth=(os.getenv("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"]))

    def run(self, query, **params):
        return [r.data() for r in self.driver.execute_query(query, parameters_=params).records]

    def batches(self, query, rows, size=2000):
        for i in range(0, len(rows), size):
            self.run(query, rows=rows[i:i + size])

    def load(self, catalog, ratings):
        keys = {"Movie": "movie_id", "User": "user_id", **{k: v[0] for k, v in LINKS.items()}}
        for label, key in keys.items():
            self.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE")
        movies = catalog[PROPS].astype(object).where(catalog[PROPS].notna(), None).to_dict("records")
        self.batches("UNWIND $rows AS r MERGE (m:Movie {movie_id: r.movie_id}) SET m += r", movies)
        for label, (key, rel, inward, col, field) in LINKS.items():
            rows = []
            for movie_id, values in zip(catalog["movie_id"], catalog[col]):
                if col == "original_language":
                    values = [{"code": values, "name": values}] if isinstance(values, str) else []
                rows += [{"m": int(movie_id), "id": v[field], "name": v.get("name")} for v in values if v.get(field)]
            pattern = f"(n)-[:{rel}]->(m)" if inward else f"(m)-[:{rel}]->(n)"
            self.batches(f"UNWIND $rows AS r MATCH (m:Movie {{movie_id: r.m}}) "
                         f"MERGE (n:{label} {{{key}: r.id}}) SET n.name = r.name MERGE {pattern}", rows)
        self.batches("UNWIND $rows AS r MATCH (m:Movie {movie_id: r.movie_id}) "
                     "MERGE (u:User {user_id: r.user_id}) MERGE (u)-[x:RATED]->(m) "
                     "SET x.rating = r.rating, x.timestamp = r.timestamp", ratings.to_dict("records"))

    def related(self, seeds, exclude, limit=100):
        return self.run(RELATED, seeds=list(seeds), exclude=list(exclude), limit=limit)
