"""Rule-based intent routing; the optional LLM only rewords retrieved facts."""
import os
import re
import requests

def llm(question, facts):
    provider = os.getenv("LLM_PROVIDER", "none")
    if provider == "none":
        return None
    messages = [{"role": "system", "content": "Answer using only the FACTS. Never add movies, attributes or reasons. "
                 "If the facts are insufficient, say so."},
                {"role": "user", "content": f"QUESTION: {question}\nFACTS:\n{facts}"}]
    body = {"model": os.getenv("LLM_MODEL"), "messages": messages, "stream": False}
    try:
        if provider == "openai":
            r = requests.post("https://api.openai.com/v1/chat/completions", json=body, timeout=60,
                              headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        r = requests.post(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434") + "/api/chat", json=body, timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"]
    except (requests.RequestException, KeyError):
        return None

def chat(engine, message, user_id=None, state=None):
    state = dict(state or {})
    text = message.lower().strip(" ?.!")
    profile = engine.profile(user_id) if user_id else {}
    compare = re.search(r"compare (.+?) (?:and|with|vs\.?) (.+)", text)
    similar = re.search(r"(?:similar to|movies like) (.+?)(?: that | but |$)", text)
    seed = engine.find(similar.group(1)) if similar else None
    results = []
    if compare:
        ids = [engine.find(t) for t in compare.groups()]
        if None in ids:
            facts = "One of those titles was not found."
        else:
            a, b = (engine.movie(i) for i in ids)
            facts = "\n".join(f"{m['title']} ({m['year']}): genres {m['genres']}, directors {m['directors']}, cast {m['cast']}" for m in (a, b))
            facts += "\n" + "\n".join(f"Shared {f}: {sorted(set(a[f]) & set(b[f])) or 'none'}" for f in ("genres", "directors", "cast"))
    elif re.match(r"(why|explain)", text):
        target = next((m for m in state.get("last", []) if engine.movie(m)["title"].lower() in text),
                      (state.get("last") or [None])[0])
        results = engine.recommend(profile, state.get("seeds"), state.get("query"), 1, user_id, only=target) if target else []
        facts = "\n".join(f"{r['title']}: {' '.join(r['reasons'])}" for r in results) or "No earlier recommendation to explain."
    else:
        genre = next((g for g in ("Thriller", "Comedy", "Horror", "Drama", "Action", "Romance", "Animation")
                      if g.lower() in text), "Science Fiction" if re.search("sci-?fi|science.fiction", text) else None)
        personal = bool(re.search(r"\bmy\b|\bi (enjoy|like|liked|watched)\b|similar preferences", text))
        if personal and not profile and not seed:
            return {"answer": "Please choose a user ID first.", "results": [], "state": state}
        query = None if personal or (seed and " that " not in text) else message
        results = engine.recommend(profile, [seed] if seed else None, query, 5, user_id,
                                   genre=genre, underrated="underrated" in text)
        state = {"seeds": [seed] if seed else None, "query": query, "last": [r["movie_id"] for r in results]}
        facts = "\n".join(f"{r['title']}: {' '.join(r['reasons'])}" for r in results) or "No supported matches were found."
    return {"answer": llm(message, facts) or facts, "results": results, "state": state}
