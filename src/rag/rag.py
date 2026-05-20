from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from src.config import settings
from src.rag.retriever import ChromaRetriever

logger = logging.getLogger(__name__)


def _ollama_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if settings.ollama_api_key:
        headers["Authorization"] = f"Bearer {settings.ollama_api_key}"
    return headers


def _ollama_predict_url() -> str:
    return settings.ollama_base_url.rstrip("/") + "/api/predict"


def _ollama_models_url() -> str:
    return settings.ollama_base_url.rstrip("/") + "/api/models"


def _call_ollama(prompt: str) -> str:
    payload = json.dumps({"model": settings.llm_model, "prompt": prompt}).encode("utf-8")
    req = urllib.request.Request(
        _ollama_predict_url(),
        data=payload,
        headers=_ollama_headers(),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=settings.ollama_timeout) as resp:
            body = resp.read()
            data = json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="ignore")
        logger.error("Ollama request failed: %s %s", exc, body)
        raise
    except Exception as exc:
        logger.error("Ollama request error: %s", exc)
        raise

    results = data.get("results")
    if isinstance(results, list):
        output = []
        for item in results:
            if item.get("type") == "message":
                for block in item.get("content", []):
                    if isinstance(block, dict) and block.get("type") == "output_text":
                        output.append(block.get("text", ""))
        if output:
            return "".join(output)

    if isinstance(data.get("output"), str):
        return data["output"]
    if isinstance(data.get("text"), str):
        return data["text"]
    return json.dumps(data)


def test_ollama_connection() -> dict[str, Any]:
    if not settings.ollama_api_key:
        raise RuntimeError("OLLAMA_API_KEY is not configured.")

    url = _ollama_models_url()
    req = urllib.request.Request(url, headers=_ollama_headers(), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=settings.ollama_timeout) as resp:
            data = json.load(resp)
            return {"status": resp.status, "data": data}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="ignore")
        logger.error("Ollama model list HTTP error: %s %s", exc, body)
        raise
    except Exception as exc:
        logger.error("Ollama connection error: %s", exc)
        raise


class RAGAssistant:
    def __init__(self, collection_name: Optional[str] = None, tenant: str = "default", database: str = "default"):
        self.retriever = ChromaRetriever(collection_name=collection_name, tenant=tenant, database=database)

    def _build_prompt(self, query: str, results: List[Dict[str, Any]]) -> str:
        prompt_lines = [
            "You are an HR intelligence assistant. Use the retrieved policy documents to answer the user's question.",
            "If the answer is not contained in the retrieved documents, say you cannot answer from the provided information.",
            "",
            "User query:",
            query,
            "",
            "Retrieved documents:",
        ]

        for idx, result in enumerate(results, start=1):
            documents = result.get("documents") or []
            if isinstance(documents, list) and len(documents) == 1 and isinstance(documents[0], list):
                documents = documents[0]
            metadatas = result.get("metadatas") or result.get("metadata")
            if isinstance(metadatas, list) and len(metadatas) == 1 and isinstance(metadatas[0], dict):
                metadatas = metadatas[0]

            prompt_lines.append(f"Document {idx} metadata: {metadatas}")
            if isinstance(documents, list):
                for text in documents:
                    prompt_lines.append(str(text))
            else:
                prompt_lines.append(str(documents))
            prompt_lines.append("---")

        prompt_lines.append("Answer with a concise HR response and cite relevant document text where possible.")
        return "\n".join(prompt_lines)

    def generate_answer(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        metadata_filter: dict[str, Any] | None = None,
        rerank: bool = False,
        rerank_method: str = "bm25",
        alpha: float = 0.5,
    ) -> dict[str, Any]:
        retrieved = self.retriever.retrieve(
            query,
            top_k=top_k,
            mode=mode,
            metadata_filter=metadata_filter,
            rerank=rerank,
            rerank_method=rerank_method,
            alpha=alpha,
        )
        prompt = self._build_prompt(query, retrieved)
        answer = _call_ollama(prompt)
        return {
            "query": query,
            "answer": answer,
            "retrieved": retrieved,
            "prompt": prompt,
        }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run a RAG query against ChromaDB and Ollama.")
    parser.add_argument("--query", required=False, help="Question to answer.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved documents.")
    parser.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default="hybrid", help="Retrieval mode.")
    parser.add_argument("--rerank", action="store_true", help="Apply reranking to the retrieved results.")
    parser.add_argument("--rerank-method", choices=["bm25", "lexical"], default="bm25", help="Reranking method.")
    parser.add_argument("--alpha", type=float, default=0.5, help="Hybrid fusion weight for dense retrieval.")
    parser.add_argument(
        "--metadata",
        type=str,
        default=None,
        help="Optional JSON metadata filter, for example '{\"source\":\"hr_policies\"}'.",
    )
    parser.add_argument("--test-ollama", action="store_true", help="Test Ollama API connectivity instead of running a query.")

    args = parser.parse_args()

    if args.test_ollama:
        try:
            result = test_ollama_connection()
            print("Ollama connectivity OK. Model list response keys:", list(result.get("data", {}).keys()) if isinstance(result.get("data"), dict) else "unknown")
        except Exception as exc:
            print("Ollama connectivity test failed:", exc)
        return

    if not args.query:
        parser.error("--query is required unless --test-ollama is provided.")

    metadata_filter = None
    if args.metadata:
        try:
            metadata_filter = json.loads(args.metadata)
        except json.JSONDecodeError:
            raise ValueError("Invalid JSON for --metadata")

    assistant = RAGAssistant()
    result = assistant.generate_answer(
        args.query,
        top_k=args.top_k,
        mode=args.mode,
        metadata_filter=metadata_filter,
        rerank=args.rerank,
        rerank_method=args.rerank_method,
        alpha=args.alpha,
    )
    print("Answer:\n", result["answer"])
    print("\nRetrieved results:")
    for idx, item in enumerate(result["retrieved"], start=1):
        print(f"{idx}. id={item.get('id')} score={item.get('score')} rerank={item.get('rerank_score')} metadata={item.get('metadatas')}")


if __name__ == "__main__":
    main()
