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


def _ollama_url() -> str:
    return settings.ollama_base_url.rstrip("/") + "/api/predict"


def _call_ollama(prompt: str) -> str:
    payload = json.dumps({"model": settings.llm_model, "prompt": prompt}).encode("utf-8")
    req = urllib.request.Request(
        _ollama_url(),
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

    # Ollama response contains a results array with text outputs.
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

    # fallback to any top-level output text or message
    if isinstance(data.get("output"), str):
        return data["output"]
    if isinstance(data.get("text"), str):
        return data["text"]
    return json.dumps(data)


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
            metadata = result.get("metadata")
            if isinstance(metadata, list) and len(metadata) == 1 and isinstance(metadata[0], dict):
                metadata = metadata[0]

            prompt_lines.append(f"Document {idx} metadata: {metadata}")
            if isinstance(documents, list):
                for text in documents:
                    prompt_lines.append(text)
            else:
                prompt_lines.append(str(documents))
            prompt_lines.append("---")

        prompt_lines.append("Answer with a concise HR response and cite relevant document text where possible.")
        return "\n".join(prompt_lines)

    def generate_answer(self, query: str, top_k: int = 5) -> dict[str, Any]:
        retrieved = self.retriever.retrieve(query, top_k)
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
    parser.add_argument("--query", required=True, help="Question to answer.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved documents.")
    args = parser.parse_args()

    assistant = RAGAssistant()
    result = assistant.generate_answer(args.query, args.top_k)
    print("Answer:\n", result["answer"])
    print("\nRetrieved metadata:")
    for item in result["retrieved"]:
        print(item.get("metadata"))


if __name__ == "__main__":
    main()
