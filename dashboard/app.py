"""Streamlit dashboard. Run from the project root:  streamlit run dashboard/app.py

Monitoring tabs read logs/monitoring.db and data/index/registry.json directly, so they work
without the API. The "Ask" tab needs the API running (python scripts/serve_api.py).
"""

import pandas as pd
import requests
import streamlit as st

from shrag.config import get_settings
from shrag.monitoring.health import HealthPolicy, compute_health, degradation_reason
from shrag.monitoring.store import HealingStore
from shrag.retrieval.registry import IndexRegistry, RegistryError

st.set_page_config(page_title="Self-healing RAG", layout="wide")
settings = get_settings()
DB = settings.log_dir / "monitoring.db"

st.title("Self-healing RAG monitor")
with st.sidebar:
    window = st.slider("Questions to analyse", 10, 500, 50, step=10)
    api_url = st.text_input("API address", "http://127.0.0.1:8000")
    st.button("Refresh")  # any click re-runs the script, which re-reads the files

monitor_tab, index_tab, ask_tab = st.tabs(["Health", "Indexes", "Ask"])

with monitor_tab:
    if not DB.exists():
        st.info("No monitoring data yet. Ask questions with scripts/ask_healing.py or the Ask tab.")
    else:
        store = HealingStore(DB)
        rows = store.recent_questions(window)
        snap = compute_health(rows)
        reason = degradation_reason(snap, HealthPolicy())
        if reason:
            st.error(f"Degraded: {reason}. Consider: python scripts/optimize_index.py --if-degraded")
        elif snap.n < HealthPolicy().min_questions:
            st.caption(f"Only {snap.n} question(s) so far: too few to judge health (needs {HealthPolicy().min_questions}).")
        cols = st.columns(5)
        cols[0].metric("Questions", snap.n)
        cols[1].metric("Answered first time", snap.ok)
        cols[2].metric("Healed", snap.healed, f"{snap.heal_rate:.0%}", delta_color="off")
        cols[3].metric("Fallback", snap.fallback, f"{snap.fallback_rate:.0%}", delta_color="off")
        cols[4].metric("p95 latency (ms)", f"{snap.p95_total_ms:.0f}")

        left, right = st.columns(2)
        with left:
            st.subheader("Outcomes per day")
            daily = pd.DataFrame(store.daily_outcomes())
            if not daily.empty:
                st.bar_chart(daily.pivot_table(index="day", columns="outcome", values="n", aggfunc="sum").fillna(0))
        with right:
            st.subheader("First problem detected")
            if snap.failure_counts:
                st.bar_chart(pd.Series(snap.failure_counts, name="questions"))
            else:
                st.caption("No failures detected in this window.")

        st.subheader("Recovery actions")
        stats = store.attempt_stats()
        if stats:
            table = pd.DataFrame(stats).T
            table["accept rate"] = (table["accepted"] / table["tried"]).round(2)
            st.dataframe(table)
        else:
            st.caption("No recovery attempts recorded yet.")

        st.subheader("Recent questions")
        if rows:
            view = pd.DataFrame(rows)[["ts", "index_name", "question", "outcome", "initial_failure",
                                       "final_failure", "n_attempts", "total_ms"]]
            st.dataframe(view, hide_index=True)

with index_tab:
    try:
        registry = IndexRegistry(settings.index_dir / "registry.json")
        st.metric("Live index", registry.active_name() or "none")
        versions = registry.versions()
        if versions:
            st.dataframe(pd.DataFrame([
                {"name": v.name, "status": v.status, "size": v.chunk_size, "overlap": v.chunk_overlap,
                 "chunks": v.n_chunks, "dev hit": v.metrics.get("dev_hit_at_context"),
                 "dev MRR": v.metrics.get("dev_mrr"), "note": v.note} for v in versions]), hide_index=True)
        st.caption("Promote or roll back with: python scripts/manage_index.py")
    except RegistryError as exc:
        st.error(str(exc))
    if DB.exists():
        st.subheader("Index events")
        events = HealingStore(DB).index_events(30)
        if events:
            st.dataframe(pd.DataFrame(events).assign(detail=lambda d: d["detail"].astype(str)), hide_index=True)

with ask_tab:
    question = st.text_input("Question about your documents")
    if st.button("Ask") and question.strip():
        try:
            with st.spinner("Thinking (the first question loads the models and can take a minute)..."):
                reply = requests.post(f"{api_url}/ask", json={"question": question}, timeout=600)
            if reply.ok:
                data = reply.json()
                st.write(data["answer"])
                st.caption(f"{data['outcome']} | index {data['index_name']} | {data['total_ms']:.0f} ms | "
                           f"first problem: {data['initial_failure']}")
                for c in data["citations"]:
                    st.write(f"[{c['number']}] {c['source']}" + (f" p.{c['page']}" if c["page"] else ""))
                for p in data["closest_passages"]:
                    st.info(f"Low-confidence passage from {p['source']}: {p['text']}")
                if data["attempts"]:
                    st.dataframe(pd.DataFrame(data["attempts"]), hide_index=True)
            else:
                st.error(f"API said {reply.status_code}: {reply.json().get('detail', reply.text)}")
        except requests.RequestException:
            st.error("Cannot reach the API. Start it with: python scripts/serve_api.py")
