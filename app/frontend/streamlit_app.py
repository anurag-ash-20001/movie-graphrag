import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

def call(path, body=None):
    r = requests.request("POST" if body is not None else "GET", API + path, json=body, timeout=600)
    if not r.ok:
        st.error(r.json().get("detail", r.text) if "json" in r.headers.get("content-type", "") else r.text)
        st.stop()
    return r.json()

def show(results):
    if not results:
        st.info("No supported matches found.")
    for m in results:
        a, b = st.columns([1, 4])
        if m["poster_path"]:
            a.image("https://image.tmdb.org/t/p/w200" + m["poster_path"])
        b.subheader(f"{m['title']} ({m['year'] or '?'}) · id {m['movie_id']}")
        b.caption(f"{', '.join(m['genres'])} · score {m['score']}")
        for reason in m["reasons"]:
            b.write("• " + reason)
        with b.expander("Evidence and score breakdown"):
            st.plotly_chart(px.bar(x=list(m["breakdown"]), y=list(m["breakdown"].values())), key=f"c{m['movie_id']}")
            if m["evidence"]:
                st.dataframe(pd.DataFrame(m["evidence"]))

page = st.sidebar.radio("Section", ["Dashboard", "Discover", "For you", "Chat"])
user = st.sidebar.number_input("User ID (0 = none)", 0, step=1) or None
if page == "Dashboard":
    s = call("/stats")
    for col, key in zip(st.columns(5), ["movies", "users", "ratings", "actors", "directors"]):
        col.metric(key.title(), f"{s[key]:,}")
    st.plotly_chart(px.bar(x=list(s["genres"]), y=list(s["genres"].values())))
elif page == "Discover":
    q = st.text_input("Describe what you want (title, genre or theme)")
    mid = st.number_input("Or find movies similar to movie ID", 0, step=1)
    if st.button("Search") and (mid or len(q) > 1):
        show(call("/recommendations/similar", {"movie_id": mid})["results"] if mid
             else call("/search/semantic", {"query": q})["results"])
elif page == "For you":
    st.write("Pick a user ID, or simulate a profile as `movie_id:rating` pairs.")
    text = st.text_input("Simulated profile", placeholder="27205:5, 157336:4")
    if st.button("Recommend") and (user or text):
        ratings = {int(a): float(b) for a, b in (p.split(":") for p in text.split(",") if ":" in p)}
        show(call("/recommendations/personalized", {"user_id": user, "ratings": ratings or None})["results"])
else:
    history = st.session_state.setdefault("history", [])
    for role, msg in history:
        st.chat_message(role).write(msg)
    if msg := st.chat_input("Recommend movies similar to Interstellar"):
        out = call("/chat", {"message": msg, "user_id": user, "state": st.session_state.get("state")})
        st.session_state["state"] = out["state"]
        history += [("user", msg), ("assistant", out["answer"])]
        st.chat_message("user").write(msg)
        st.chat_message("assistant").write(out["answer"])
        show(out["results"]) if out["results"] else None
