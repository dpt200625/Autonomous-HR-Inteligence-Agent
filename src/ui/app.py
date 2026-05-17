from __future__ import annotations

import json
import os
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any

import streamlit as st
from sqlalchemy import create_engine, text

from src.config import settings


def get_sqlite_engine(db_path: Path):
    return create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
        future=True,
    )


def check_sqlite_status(db_path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "exists": db_path.exists(),
        "path": str(db_path),
        "record_counts": {},
        "message": "",
    }

    if not db_path.exists():
        result["message"] = "SQLite file not found. Run the init container first."
        return result

    try:
        engine = get_sqlite_engine(db_path)
        with engine.connect() as conn:
            for table in ["employees", "candidates", "hr_policies"]:
                count = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                result["record_counts"][table] = int(count.scalar_one())
        result["message"] = "SQLite database is accessible."
    except Exception as exc:
        result["message"] = f"SQLite connection failed: {exc}"

    return result


def _chroma_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("CHROMADB_API_KEY")
    if not key:
        key = getattr(settings, "chromadb_api_key", None)
    if key:
        headers["x-chroma-token"] = key
    return headers


def check_chromadb_status(host: str, port: int) -> dict[str, Any]:
    url = f"http://{host}:{port}/api/v2/heartbeat"
    status: dict[str, Any] = {"url": url, "healthy": False, "message": ""}

    try:
        req = urllib.request.Request(url, headers=_chroma_headers())
        with urllib.request.urlopen(req, timeout=5) as response:
            status["healthy"] = response.status == 200
            status["message"] = response.reason
    except urllib.error.HTTPError as exc:
        status["message"] = f"HTTP error {exc.code}: {exc.reason}"
    except urllib.error.URLError as exc:
        status["message"] = f"URL error: {exc.reason}"
    except Exception as exc:
        status["message"] = str(exc)

    return status


def check_chroma_collection_status(host: str, port: int, collection_name: str) -> dict[str, Any]:
    status: dict[str, Any] = {
        "collection_name": collection_name,
        "available": False,
        "vector_count": 0,
        "message": "",
    }

    try:
        url = f"http://{host}:{port}/api/v2/tenants/default/databases/default/collections"
        req = urllib.request.Request(url, headers=_chroma_headers())
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.load(response)

        collections = []
        if isinstance(data, dict):
            collections = data.get("collections") or []
            if not collections and "result" in data and isinstance(data["result"], dict):
                collections = data["result"].get("collections", [])

        for collection in collections:
            if collection.get("name") == collection_name or collection.get("id") == collection_name:
                status["available"] = True
                status["message"] = "Collection found"
                collection_id = collection.get("id") or collection.get("collection_id") or collection.get("uuid")
                if collection_id:
                    count_url = f"http://{host}:{port}/api/v2/tenants/default/databases/default/collections/{collection_id}/count"
                    count_req = urllib.request.Request(count_url, headers=_chroma_headers())
                    with urllib.request.urlopen(count_req, timeout=5) as count_resp:
                        count_data = json.load(count_resp)
                        status["vector_count"] = count_data.get("count") or 0
                break
    except Exception as exc:
        status["message"] = str(exc)

    return status


def render_status_dashboard() -> None:
    st.set_page_config(page_title="Autonomous HR Agent Status", layout="wide")

    st.title("Autonomous HR Intelligence Agent - Status Dashboard")
    st.markdown(
        "Use this dashboard to verify the local SQLite DB and ChromaDB container health."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("SQLite status")
        db_path = Path(settings.db_path)
        sqlite_status = check_sqlite_status(db_path)
        st.write("Path:", sqlite_status["path"])
        st.write("Exists:", sqlite_status["exists"])
        st.write("Message:", sqlite_status["message"])

        if sqlite_status["record_counts"]:
            st.markdown("**Record counts**")
            st.table(sqlite_status["record_counts"])

    with col2:
        st.subheader("ChromaDB status")
        chroma_status = check_chromadb_status(settings.chromadb_host, settings.chromadb_port)
        st.write("URL:", chroma_status["url"])
        st.write("Healthy:", chroma_status["healthy"])
        st.write("Message:", chroma_status["message"])

        if chroma_status["healthy"]:
            collection_status = check_chroma_collection_status(
                settings.chromadb_host,
                settings.chromadb_port,
                settings.chromadb_collection,
            )
            st.markdown("**Vector store collection**")
            st.write("Collection:", collection_status["collection_name"])
            st.write("Available:", collection_status["available"])
            st.write("Vector count:", collection_status["vector_count"])
            st.write("Message:", collection_status["message"])

    st.divider()

    st.subheader("Service details")
    st.write("Streamlit app port:", "8501")
    st.write("ChromaDB port (local):", settings.chromadb_port)
    st.write("Ollama base URL:", settings.ollama_base_url)

    if st.button("Refresh status"):
        st.experimental_rerun()


if __name__ == "__main__":
    render_status_dashboard()
