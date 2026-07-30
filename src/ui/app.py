from __future__ import annotations

from pathlib import Path

import streamlit as st
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.agents.graph import HRAgent
from src.config import settings
from src.database import get_engine


@st.cache_resource
def get_agent() -> HRAgent:
    return HRAgent()


def database_counts() -> dict[str, int]:
    db_path = Path(settings.db_path)
    if not db_path.exists():
        return {}
    try:
        with get_engine().connect() as connection:
            return {
                table: int(connection.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one())
                for table in ("employees", "candidates", "positions", "hr_policies")
            }
    except SQLAlchemyError:
        return {}


def render_sidebar() -> None:
    st.sidebar.header("Agent settings")
    st.sidebar.caption(f"Model: {settings.llm_model}")
    st.sidebar.caption(f"Embedding: {settings.embedding_model}")
    st.sidebar.caption("Routing: policy, database, or hybrid")
    if st.sidebar.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.sidebar.divider()
    st.sidebar.subheader("Local data")
    counts = database_counts()
    if counts:
        for table, count in counts.items():
            st.sidebar.metric(table.replace("_", " ").title(), count)
    else:
        st.sidebar.warning("Database not initialized. Run `python -m src.data_generator`.")


def render_app() -> None:
    st.set_page_config(page_title="Autonomous HR Intelligence Agent", page_icon="🧭", layout="wide")
    render_sidebar()
    st.title("Autonomous HR Intelligence Agent")
    st.caption("Ask about HR policies, employees, candidates, positions, or a combination of both.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("details"):
                with st.expander("Agent details"):
                    st.json(message["details"])

    question = st.chat_input("Example: How many employees work in each department?")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Routing and analyzing your question..."):
            try:
                result = get_agent().ask(question)
                answer = result["final_answer"]
                details = {
                    "route": result.get("route"),
                    "sql_query": result.get("sql_query"),
                    "sql_results": result.get("sql_results"),
                    "sources": result.get("sources", []),
                }
                st.markdown(answer)
                with st.expander("Agent details"):
                    st.json(details)
            except Exception as exc:
                answer = f"I could not process that request: {exc}"
                details = {"error": str(exc)}
                st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer, "details": details})


if __name__ == "__main__":
    render_app()
