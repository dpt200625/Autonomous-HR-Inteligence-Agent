from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, Optional

import chromadb
from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.config import settings
from src.database import HRPolicy, get_engine
from src.rag.embeddings import embed_texts

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def _base_url() -> str:
    # allow direct env override to handle runtime changes or different shells
    primary_host = os.environ.get("CHROMADB_HOST") or settings.chromadb_host
    port = os.environ.get("CHROMADB_PORT") or settings.chromadb_port
    try:
        port = int(port)
    except Exception:
        logger.debug("Invalid CHROMADB_PORT '%s', using default %s", port, settings.chromadb_port)
        port = settings.chromadb_port

    candidates = [str(primary_host), "localhost", "127.0.0.1", "host.docker.internal"]
    seen: set[str] = set()
    candidates = [host for host in candidates if host not in seen and not seen.add(host)]

    for host in candidates:
        try:
            socket.getaddrinfo(host, port)
            base = f"http://{host}:{port}"
            logger.info("ChromaDB base URL: %s", base)
            return base
        except OSError:
            logger.debug("ChromaDB host '%s' not resolvable, trying next candidate.", host)

    fallback = f"http://{primary_host}:{port}"
    logger.warning("Falling back to configured ChromaDB host: %s", fallback)
    return fallback


def _cloud_api_key() -> Optional[str]:
    return (
        os.environ.get("CHROMA_API_KEY")
        or os.environ.get("CHROMADB_API_KEY")
        or getattr(settings, "chromadb_api_key", None)
    )


def _headers() -> dict:
    hdrs = {"Content-Type": "application/json"}
    key = _cloud_api_key()
    if key:
        hdrs["x-chroma-token"] = key
        logger.info("Using ChromaDB API key header: x-chroma-token (present, masked)")
    else:
        logger.info("No ChromaDB API key present; requests will be unauthenticated")
    return hdrs


def _http_post(path: str, payload: dict) -> dict:
    url = _base_url() + path
    data = json.dumps(payload).encode("utf-8")
    headers = _headers()
    logger.debug("HTTP POST %s headers=%s payload_keys=%s", url, list(headers.keys()), list(payload.keys()))
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="ignore")
        logger.error("HTTP POST %s failed: %s %s", url, exc, body)
        raise
    except Exception:
        logger.exception("HTTP POST %s failed", url)
        raise


def _http_get(path: str) -> dict:
    url = _base_url() + path
    headers = _headers()
    logger.debug("HTTP GET %s headers=%s", url, list(headers.keys()))
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="ignore")
        logger.error("HTTP GET %s failed: %s %s", url, exc, body)
        raise
    except Exception as exc:
        logger.debug("HTTP GET %s failed: %s", url, exc)
        raise


def wait_for_chromadb(tries: int = 30, interval: int = 5) -> bool:
    path = "/api/v2/heartbeat"
    # Build list of candidate hosts to try (primary, localhost, etc.)
    primary_host = os.environ.get("CHROMADB_HOST") or settings.chromadb_host
    primary_port = os.environ.get("CHROMADB_PORT") or settings.chromadb_port
    try:
        primary_port = int(primary_port)
    except Exception:
        primary_port = settings.chromadb_port

    candidates = [str(primary_host), "localhost", "127.0.0.1", "host.docker.internal"]
    # de-duplicate while preserving order
    seen = set()
    candidates = [h for h in candidates if not (h in seen or seen.add(h))]

    for attempt in range(1, tries + 1):
        for host in candidates:
            url = f"http://{host}:{primary_port}{path}"
            try:
                logger.info("Checking ChromaDB heartbeat at %s (attempt %s/%s)", url, attempt, tries)
                with urllib.request.urlopen(url, timeout=5) as response:
                    if response.status == 200:
                        logger.info("ChromaDB is healthy at %s", url)
                        return True
                    logger.warning("Unexpected ChromaDB status: %s (url=%s)", response.status, url)
            except (urllib.error.HTTPError, urllib.error.URLError) as exc:
                logger.debug("ChromaDB health check failed at %s (%s): %s", url, attempt, exc)
            except Exception as exc:
                logger.debug("ChromaDB health check exception at %s (%s): %s", url, attempt, exc)

        logger.info("Waiting for ChromaDB (%s/%s)...", attempt, tries)
        time.sleep(interval)

    logger.error("ChromaDB did not become healthy after %s attempts", tries)
    return False


def extract_text_from_pdf(pdf_path: Path) -> str:
    if not pdf_path.exists():
        logger.warning("PDF not found: %s", pdf_path)
        return ""

    try:
        reader = PdfReader(str(pdf_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(page.strip() for page in pages if page and page.strip())
    except Exception as exc:
        logger.warning("Failed to extract text from %s: %s", pdf_path, exc)
        return ""


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    tokens = text.split()
    if not tokens:
        return []

    if chunk_size <= 0:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = " ".join(tokens[start:end])
        chunks.append(chunk)
        if end == len(tokens):
            break
        start += max(chunk_size - overlap, 1)

    return chunks


def get_chroma_client() -> chromadb.CloudClient:
    api_key = _cloud_api_key()
    if not api_key:
        raise RuntimeError("No ChromaDB API key configured. Use CHROMADB_API_KEY or CHROMA_API_KEY.")

    tenant = os.environ.get("CHROMADB_CLOUD_TENANT") or settings.chromadb_cloud_tenant or "default"
    database = os.environ.get("CHROMADB_CLOUD_DATABASE") or settings.chromadb_cloud_database or "default"
    logger.info("Initializing ChromaDB CloudClient with tenant=%s database=%s", tenant, database)
    return chromadb.CloudClient(api_key=api_key, tenant=tenant, database=database)


def fetch_policy_documents(engine=None) -> list[dict[str, str]]:
    engine = engine or get_engine()
    with Session(engine) as session:
        statement = select(HRPolicy)
        result = session.execute(statement).scalars().all()

    documents: list[dict[str, str]] = []
    for record in result:
        pdf_path = Path(record.pdf_path)
        text = extract_text_from_pdf(pdf_path) or record.summary
        source = str(pdf_path) if pdf_path.exists() else "database"
        documents.append(
            {
                "id": str(record.id),
                "title": record.title,
                "text": text,
                "metadata": {
                    "title": record.title,
                    "pdf_path": str(pdf_path),
                    "summary": record.summary,
                    "created_at": record.created_at.isoformat(),
                    "source": source,
                },
            }
        )

    return documents


def ingest_hr_policies(engine=None) -> int:
    if not wait_for_chromadb():
        raise RuntimeError("ChromaDB is not available for ingestion.")

    engine = engine or get_engine()
    documents = fetch_policy_documents(engine=engine)
    if not documents:
        logger.warning("No policy documents found for ingestion.")
        return 0

    vector_chunks: list[str] = []
    vector_ids: list[str] = []
    vector_metadatas: list[dict[str, str]] = []
    for record in documents:
        chunks = split_text(record["text"], settings.chunk_size, settings.chunk_overlap) or [record["text"]]
        for index, chunk in enumerate(chunks, start=1):
            vector_ids.append(f"policy-{record['id']}-chunk-{index}")
            vector_chunks.append(chunk)
            vector_metadatas.append({**record["metadata"], "chunk_index": index, "chunk_length": len(chunk.split())})

    logger.info("Computing embeddings for %s document chunks.", len(vector_chunks))
    embeddings = embed_texts(vector_chunks, model_name=settings.embedding_model, batch_size=settings.embedding_batch_size)

    # Ensure database exists (create if needed) and then collection
    tenant = "default"
    database = "default"
    # create database if missing
    try:
        db_payload = {"name": database}
        _http_post(f"/api/v2/tenants/{tenant}/databases", db_payload)
        logger.info("Ensured database '%s' exists for tenant '%s'", database, tenant)
    except urllib.error.HTTPError as exc:
        # 400/409/other may be returned if already exists or invalid; log and continue
        logger.debug("Database creation returned HTTP error: %s", exc)
    except Exception:
        logger.debug("Database creation request failed; proceeding to collection creation")

    # Ensure collection exists (get_or_create)
    create_payload = {"name": settings.chromadb_collection, "get_or_create": True, "metadata": {"source": "hr_policies"}}
    resp = _http_post(f"/api/v2/tenants/{tenant}/databases/{database}/collections", create_payload)
    collection_id = resp.get("id") or resp.get("collection_id") or resp.get("uuid")
    if not collection_id:
        # If response contains nested id object, try to extract
        if isinstance(resp, dict) and "id" in resp and isinstance(resp["id"], dict):
            collection_id = resp["id"].get("id") or resp["id"].get("uuid")

    if not collection_id:
        raise RuntimeError("Failed to create or get ChromaDB collection; response=%s" % (resp,))

    upsert_payload = {
        "ids": vector_ids,
        "embeddings": embeddings,
        "documents": vector_chunks,
        "metadatas": vector_metadatas,
    }
    _http_post(f"/api/v2/tenants/{tenant}/databases/{database}/collections/{collection_id}/upsert", upsert_payload)

    logger.info("Ingested %s policy chunks into ChromaDB collection '%s'.", len(vector_chunks), settings.chromadb_collection)
    return len(vector_chunks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest HR policy documents into ChromaDB.")
    parser.add_argument(
        "--status",
        action="store_true",
        help="Check ChromaDB health and collection status without ingesting.",
    )
    return parser.parse_args()


def report_collection_status() -> None:
    if not wait_for_chromadb():
        raise RuntimeError("ChromaDB health check failed.")

    tenant = "default"
    database = "default"
    try:
        resp = _http_get(f"/api/v2/tenants/{tenant}/databases/{database}/collections")
    except Exception:
        logger.error("Failed to list collections from ChromaDB.")
        return

    collections = []
    # response may include collections in various keys
    if isinstance(resp, dict) and "collections" in resp:
        collections = resp["collections"]
    elif isinstance(resp, dict) and "result" in resp and isinstance(resp["result"], dict):
        collections = resp["result"].get("collections", [])
    elif isinstance(resp, list):
        collections = resp

    found = None
    for c in collections:
        if c.get("name") == settings.chromadb_collection or c.get("id") == settings.chromadb_collection:
            found = c
            break

    if not found:
        logger.info("ChromaDB collection '%s' not found.", settings.chromadb_collection)
        return

    collection_id = found.get("id") or found.get("collection_id") or found.get("uuid")
    if not collection_id:
        logger.info("Found collection entry but could not determine id: %s", found)
        return

    # try count endpoint
    try:
        count_resp = _http_get(f"/api/v2/tenants/{tenant}/databases/{database}/collections/{collection_id}/count")
        count = None
        if isinstance(count_resp, dict):
            count = count_resp.get("count") or count_resp.get("result") or count_resp.get("n")
        logger.info("ChromaDB collection '%s' exists with %s vector entries.", settings.chromadb_collection, count)
    except Exception:
        logger.info("ChromaDB collection '%s' exists (id=%s). Could not fetch count.", settings.chromadb_collection, collection_id)


def main() -> None:
    args = parse_args()
    if args.status:
        report_collection_status()
        return

    inserted = ingest_hr_policies()
    logger.info("Finished ingestion with %s vectors indexed.", inserted)


if __name__ == "__main__":
    main()
