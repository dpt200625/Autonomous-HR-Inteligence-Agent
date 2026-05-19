from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.config import settings
from src.rag.embeddings import embed_texts
from src.rag import ingestion
import logging

logger = logging.getLogger(__name__)


def _normalize_value(value: Any) -> Any:
    if isinstance(value, list):
        if len(value) == 1 and isinstance(value[0], list):
            return value[0]
        return [item for item in value]
    return value


def _unwrap_result_list(value: Any) -> Any:
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        return value[0]
    return value


class ChromaRetriever:
    def __init__(self, collection_name: Optional[str] = None, tenant: str = "default", database: str = "default"):
        self.collection_name = collection_name or settings.chromadb_collection
        self.tenant = tenant
        self.database = database
        self.collection_id: Optional[str] = None

    def get_collection_id(self) -> Optional[str]:
        if self.collection_id:
            return self.collection_id

        try:
            resp = ingestion._http_get(f"/api/v2/tenants/{self.tenant}/databases/{self.database}/collections")
        except Exception as exc:
            logger.error("Failed to list collections: %s", exc)
            return None

        collections = []
        if isinstance(resp, dict) and "collections" in resp:
            collections = resp["collections"]
        elif isinstance(resp, list):
            collections = resp
        elif isinstance(resp, dict) and "result" in resp and isinstance(resp["result"], dict):
            collections = resp["result"].get("collections", [])

        for c in collections:
            if c.get("name") == self.collection_name or c.get("id") == self.collection_name:
                self.collection_id = c.get("id") or c.get("collection_id") or c.get("uuid")
                return self.collection_id

        logger.info("Collection '%s' not found among %s collections", self.collection_name, len(collections))
        return None

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        col_id = self.get_collection_id()
        if not col_id:
            raise RuntimeError("Collection not found: %s" % self.collection_name)

        embeddings = embed_texts([query], model_name=settings.embedding_model, batch_size=1)
        if not embeddings:
            raise RuntimeError("Failed to compute embedding for query")

        payload = {
            "query_embeddings": embeddings,
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }

        resp = ingestion._http_post(
            f"/api/v2/tenants/{self.tenant}/databases/{self.database}/collections/{col_id}/query",
            payload,
        )

        results = []
        if isinstance(resp, dict):
            if "ids" in resp and ("documents" in resp or "metadatas" in resp):
                ids = _normalize_value(resp.get("ids"))
                documents = _normalize_value(resp.get("documents"))
                metadatas = _normalize_value(resp.get("metadatas"))
                distances = _normalize_value(resp.get("distances"))

                for index in range(len(ids or [])):
                    results.append({
                        "id": ids[index] if ids else None,
                        "documents": documents[index] if documents else None,
                        "metadatas": metadatas[index] if metadatas else None,
                        "distance": distances[index] if distances else None,
                    })
                return results

            if "result" in resp and isinstance(resp["result"], dict):
                res = resp["result"].get("results") or resp["result"].get("records")
            else:
                res = resp.get("results") or resp.get("records") or resp.get("result")

            if isinstance(res, list):
                res = _unwrap_result_list(res)
                for r in res:
                    if isinstance(r, list) and len(r) == 1 and isinstance(r[0], dict):
                        r = r[0]
                    results.append({
                        "id": _normalize_value(r.get("id") or r.get("ids") or r.get("record_id")),
                        "documents": _normalize_value(r.get("document") or r.get("documents")),
                        "metadatas": _normalize_value(r.get("metadata") or r.get("metadatas")),
                        "distance": _normalize_value(r.get("distance") or r.get("distances")),
                    })
                return results

        return [resp]


# Simple convenience function
def simple_retrieve(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    r = ChromaRetriever()
    return r.retrieve(query, top_k)
