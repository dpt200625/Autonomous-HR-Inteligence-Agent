from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None

from src.config import settings
from src.rag.embeddings import embed_texts
from src.rag import ingestion

logger = logging.getLogger(__name__)
_CHROMA_RETRY_AFTER = 0.0


def _tokenize_text(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def _normalize_value(value: Any) -> Any:
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        return value[0]
    return value


def _parse_result_entry(entry: Any) -> Optional[Dict[str, Any]]:
    if isinstance(entry, list) and len(entry) == 1 and isinstance(entry[0], dict):
        entry = entry[0]
    if not isinstance(entry, dict):
        return None

    return {
        "id": _normalize_value(entry.get("id") or entry.get("ids") or entry.get("record_id")),
        "documents": _normalize_value(entry.get("document") or entry.get("documents")),
        "metadatas": _normalize_value(entry.get("metadata") or entry.get("metadatas")),
        "distance": _normalize_value(entry.get("distance") or entry.get("distances")),
    }


def _score_from_distance(distance: Any) -> float:
    try:
        dist = float(distance)
        return 1.0 / (1.0 + max(dist, 0.0))
    except Exception:
        return 0.0


def _normalize_scores(results: list[Dict[str, Any]], score_field: str = "score") -> None:
    max_score = max((res.get(score_field, 0.0) or 0.0) for res in results) or 1.0
    for res in results:
        res[f"normalized_{score_field}"] = float(res.get(score_field, 0.0) or 0.0) / max_score


def _matches_metadata(metadata: Any, metadata_filter: dict[str, Any] | None) -> bool:
    if not metadata_filter:
        return True
    if not isinstance(metadata, dict):
        return False
    for key, value in metadata_filter.items():
        if metadata.get(key) != value:
            return False
    return True


class ChromaRetriever:
    def __init__(self, collection_name: Optional[str] = None, tenant: str = "default", database: str = "default"):
        self.collection_name = collection_name or settings.chromadb_collection
        self.tenant = tenant
        self.database = database
        self.collection_id: Optional[str] = None
        self._collection_checked = False

    def get_collection_id(self) -> Optional[str]:
        global _CHROMA_RETRY_AFTER
        if self.collection_id:
            return self.collection_id
        if self._collection_checked:
            return None
        if time.monotonic() < _CHROMA_RETRY_AFTER:
            self._collection_checked = True
            return None
        self._collection_checked = True

        try:
            resp = ingestion._http_get(f"/api/v2/tenants/{self.tenant}/databases/{self.database}/collections")
        except Exception as exc:
            _CHROMA_RETRY_AFTER = time.monotonic() + 60
            logger.info("ChromaDB is unavailable; using local retrieval: %s", exc)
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

    def _query_chroma(self, payload: dict[str, Any]) -> list[Dict[str, Any]]:
        col_id = self.get_collection_id()
        if not col_id:
            raise RuntimeError("Collection not found: %s" % self.collection_name)

        resp = ingestion._http_post(
            f"/api/v2/tenants/{self.tenant}/databases/{self.database}/collections/{col_id}/query",
            payload,
        )

        return self._parse_chroma_response(resp)

    def _parse_chroma_response(self, resp: Any) -> list[Dict[str, Any]]:
        results: list[Dict[str, Any]] = []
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
                        "score": _score_from_distance(distances[index] if distances else None),
                    })
                return results

            if "result" in resp and isinstance(resp["result"], dict):
                candidates = resp["result"].get("results") or resp["result"].get("records")
            else:
                candidates = resp.get("results") or resp.get("records") or resp.get("result")

            if isinstance(candidates, list):
                candidates = _normalize_value(candidates)
                for candidate in candidates:
                    entry = _parse_result_entry(candidate)
                    if entry is None:
                        continue
                    entry["score"] = _score_from_distance(entry.get("distance"))
                    results.append(entry)
                return results

        return results

    def _local_sparse_search(
        self,
        query: str,
        top_k: int,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Dict[str, Any]]:
        documents = ingestion.fetch_policy_documents()
        filtered_documents = [doc for doc in documents if _matches_metadata(doc.get("metadata"), metadata_filter)]
        if not filtered_documents:
            return []

        corpus = [doc.get("text", "") for doc in filtered_documents]
        tokenized_corpus = [_tokenize_text(text) for text in corpus]
        query_tokens = _tokenize_text(query)
        if not query_tokens:
            return []

        scores: list[float]
        if BM25Okapi is not None:
            bm25 = BM25Okapi(tokenized_corpus)
            scores = bm25.get_scores(query_tokens)
        else:
            logger.warning("rank_bm25 is not installed; using lexical fallback for sparse search.")
            query_lower = " ".join(query_tokens)
            scores = [float(text.lower().count(query_lower)) for text in corpus]

        scored_results = []
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        for idx in [index for index in ranked_indices if scores[index] > 0][:top_k]:
            score = float(scores[idx])
            scored_results.append(
                {
                    "id": filtered_documents[idx]["id"],
                    "documents": filtered_documents[idx]["text"],
                    "metadatas": filtered_documents[idx].get("metadata"),
                    "distance": 1.0 / (1.0 + score),
                    "score": score,
                }
            )

        _normalize_scores(scored_results, score_field="score")
        return scored_results

    def retrieve_sparse(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Dict[str, Any]]:
        # Current Chroma REST API may require embeddings instead of raw query text.
        embeddings = embed_texts([query], model_name=settings.embedding_model, batch_size=1)
        if not embeddings:
            logger.warning("Failed to compute query embedding for sparse retrieval; using local BM25 fallback.")
            return self._local_sparse_search(query, top_k, metadata_filter)

        payload = {
            "query_embeddings": embeddings,
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if metadata_filter:
            payload["where"] = metadata_filter

        try:
            results = self._query_chroma(payload)
            if results:
                return results
            logger.info("Sparse Chroma query returned no results, falling back to local BM25 search.")
        except Exception as exc:
            logger.warning("Chroma sparse search failed (%s), falling back to local BM25 search.", exc)

        return self._local_sparse_search(query, top_k, metadata_filter)

    def _local_dense_search(
        self,
        query: str,
        top_k: int,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Dict[str, Any]]:
        documents = ingestion.fetch_policy_documents()
        filtered_documents = [doc for doc in documents if _matches_metadata(doc.get("metadata"), metadata_filter)]
        if not filtered_documents:
            return []

        texts = [doc.get("text", "") for doc in filtered_documents]
        if not texts:
            return []

        query_embedding = embed_texts([query], model_name=settings.embedding_model, batch_size=1)
        document_embeddings = embed_texts(texts, model_name=settings.embedding_model, batch_size=settings.embedding_batch_size)
        if not query_embedding or len(document_embeddings) != len(texts):
            return []

        query_vector = np.array(query_embedding[0], dtype=float)
        scores = [float(np.dot(query_vector, np.array(doc_vec, dtype=float))) for doc_vec in document_embeddings]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in ranked:
            score = scores[idx]
            results.append(
                {
                    "id": filtered_documents[idx]["id"],
                    "documents": filtered_documents[idx]["text"],
                    "metadatas": filtered_documents[idx].get("metadata"),
                    "distance": 1.0 / (1.0 + score) if score >= 0 else 1.0,
                    "score": score,
                }
            )

        _normalize_scores(results, score_field="score")
        return results

    def retrieve_dense(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Dict[str, Any]]:
        embeddings = embed_texts([query], model_name=settings.embedding_model, batch_size=1)
        if not embeddings:
            raise RuntimeError("Failed to compute embedding for query")

        payload = {
            "query_embeddings": embeddings,
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if metadata_filter:
            payload["where"] = metadata_filter

        try:
            results = self._query_chroma(payload)
            if results:
                return results
            logger.info("Dense Chroma query returned no results; falling back to local dense search.")
        except Exception as exc:
            logger.warning("Dense Chroma search failed (%s); falling back to local dense search.", exc)

        return self._local_dense_search(query, top_k, metadata_filter)

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        alpha: float = 0.5,
    ) -> list[Dict[str, Any]]:
        dense_results = self.retrieve_dense(query, top_k=top_k, metadata_filter=metadata_filter)
        sparse_results = self.retrieve_sparse(query, top_k=top_k, metadata_filter=metadata_filter)

        combined: dict[str, Dict[str, Any]] = {}
        _normalize_scores(dense_results, score_field="score")
        _normalize_scores(sparse_results, score_field="score")

        for result in dense_results:
            result_id = str(result.get("id") or result.get("documents") or len(combined))
            combined[result_id] = {
                **result,
                "combined_score": alpha * float(result.get("normalized_score", 0.0)),
            }

        for result in sparse_results:
            result_id = str(result.get("id") or result.get("documents") or len(combined))
            if result_id in combined:
                combined[result_id]["combined_score"] = combined[result_id].get("combined_score", 0.0) + (
                    (1.0 - alpha) * float(result.get("normalized_score", 0.0))
                )
            else:
                combined[result_id] = {
                    **result,
                    "combined_score": (1.0 - alpha) * float(result.get("normalized_score", 0.0)),
                }

        merged = sorted(combined.values(), key=lambda item: item.get("combined_score", 0.0), reverse=True)
        return merged[:top_k]

    def _rerank_results(
        self,
        query: str,
        results: list[Dict[str, Any]],
        method: str = "bm25",
    ) -> list[Dict[str, Any]]:
        if not results:
            return []

        candidates = []
        for item in results:
            documents = item.get("documents")
            if isinstance(documents, list):
                documents = " ".join(str(doc) for doc in documents)
            candidates.append(str(documents or ""))

        if method == "bm25" and BM25Okapi is not None:
            tokenized_corpus = [_tokenize_text(doc_text) for doc_text in candidates]
            query_tokens = _tokenize_text(query)
            if query_tokens and any(tokenized_corpus):
                bm25 = BM25Okapi(tokenized_corpus)
                scores = bm25.get_scores(query_tokens)
            else:
                scores = [0.0] * len(candidates)
        else:
            if method == "bm25":
                logger.warning("rank_bm25 is not installed; using lexical fallback for reranking.")
            query_lower = query.lower()
            scores = [float(doc.lower().count(query_lower)) for doc in candidates]

        reranked = []
        for idx, item in enumerate(results):
            score = float(scores[idx])
            new_item = {**item, "rerank_score": score}
            reranked.append(new_item)

        ranked = sorted(reranked, key=lambda item: item.get("rerank_score", 0.0), reverse=True)
        max_score = float(ranked[0].get("rerank_score", 0.0)) if ranked else 0.0
        if max_score <= 0:
            return ranked
        threshold = max_score * settings.rag_re_rank_threshold
        return [item for item in ranked if float(item.get("rerank_score", 0.0)) >= threshold]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        metadata_filter: dict[str, Any] | None = None,
        rerank: bool = False,
        rerank_method: str = "bm25",
        alpha: float = 0.5,
    ) -> list[Dict[str, Any]]:
        if mode == "dense":
            results = self.retrieve_dense(query, top_k=top_k, metadata_filter=metadata_filter)
        elif mode == "sparse":
            results = self.retrieve_sparse(query, top_k=top_k, metadata_filter=metadata_filter)
        elif mode == "hybrid":
            results = self.retrieve_hybrid(query, top_k=top_k, metadata_filter=metadata_filter, alpha=alpha)
        else:
            raise ValueError("Unknown retrieval mode: %s" % mode)

        if rerank:
            return self._rerank_results(query, results, method=rerank_method)
        return results


def simple_retrieve(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    retriever = ChromaRetriever()
    return retriever.retrieve(query, top_k=top_k)
