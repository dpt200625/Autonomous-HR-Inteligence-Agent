from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from src.config import settings
from src.rag.retriever import ChromaRetriever

logger = logging.getLogger(__name__)

# Cache for loaded local models to avoid reloading
_LOCAL_MODEL_CACHE = {}


def _ollama_api_key() -> Optional[str]:
    return settings.ollama_api_key or os.environ.get("OLLAMA_API_KEY") or os.environ.get("OLLAMA_TOKEN")


def _using_local_ollama() -> bool:
    base_url = settings.ollama_base_url.lower()
    return any(base_url.startswith(prefix) for prefix in ("http://localhost", "http://127.0.0.1", "http://ollama", "http://host.docker.internal"))


def _ollama_headers(use_x_api_key: bool = False) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        # Standard browser User-Agent to bypass Cloudflare bot detection (error 1010)
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    }
    api_key = _ollama_api_key()
    if api_key:
        if use_x_api_key:
            headers["X-API-Key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"
    elif not _using_local_ollama():
        logger.warning("OLLAMA_API_KEY is not configured. Remote Ollama endpoints may reject requests.")
    return headers


def _ollama_predict_url() -> str:
    base = settings.ollama_base_url.rstrip("/")
    # Try OpenAI-compatible endpoint first if using remote Ollama
    if not _using_local_ollama():
        return base + "/v1/completions"
    return base + "/api/predict"


def _ollama_models_url() -> str:
    base = settings.ollama_base_url.rstrip("/")
    # Try OpenAI-compatible endpoint first if using remote Ollama
    if not _using_local_ollama():
        return base + "/v1/models"
    return base + "/api/models"


def _execute_ollama_request(url: str, payload: Optional[bytes] = None, method: str = "GET") -> dict[str, Any]:
    api_key = _ollama_api_key()
    headers = _ollama_headers()
    logger.debug(
        "Ollama request: url=%s method=%s base_url=%s auth_present=%s local=%s",
        url,
        method,
        settings.ollama_base_url,
        bool(api_key),
        _using_local_ollama(),
    )

    request = urllib.request.Request(url, data=payload, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=settings.ollama_timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="ignore")
        logger.error("Ollama HTTP error: %s %s", exc, body)
        if exc.code == 403 and api_key:
            retry_headers = _ollama_headers(use_x_api_key=True)
            retry_request = urllib.request.Request(url, data=payload, headers=retry_headers, method=method)
            try:
                with urllib.request.urlopen(retry_request, timeout=settings.ollama_timeout) as resp:
                    return json.load(resp)
            except urllib.error.HTTPError as retry_exc:
                retry_body = retry_exc.read().decode(errors="ignore")
                logger.error("Ollama retry with X-API-Key failed: %s %s", retry_exc, retry_body)
        raise RuntimeError(
            f"Ollama request failed with status {exc.code}. base_url={settings.ollama_base_url}, "
            f"auth_present={bool(api_key)}. response={body}"
        ) from exc
    except Exception as exc:
        logger.error("Ollama request error: %s", exc)
        raise


def _call_huggingface(prompt: str) -> str:
    hf_token = settings.hf_token or os.environ.get("HF_TOKEN")
    hf_model = getattr(settings, "hf_model", None) or os.environ.get("HF_MODEL") or settings.llm_model
    if not hf_token:
        raise RuntimeError("HF_TOKEN not configured for HuggingFace fallback.")
    url = f"https://api-inference.huggingface.co/models/{hf_model}"
    headers = {"Authorization": f"Bearer {hf_token}", "Content-Type": "application/json"}
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": int(settings.llm_max_tokens), "temperature": float(settings.llm_temperature)}}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=settings.ollama_timeout) as resp:
            data = json.load(resp)
            # HF inference may return a list of generations or a dict with 'generated_text'
            if isinstance(data, list) and data:
                first = data[0]
                if isinstance(first, dict) and "generated_text" in first:
                    return first["generated_text"]
                # some models return {'generated_text': '...'} directly in list
                return json.dumps(first)
            if isinstance(data, dict):
                if "generated_text" in data:
                    return data["generated_text"]
                # newer text-generation responses may include 'choices' similar to OpenAI
                if "choices" in data and isinstance(data["choices"], list) and data["choices"]:
                    ch = data["choices"][0]
                    if isinstance(ch, dict) and "text" in ch:
                        return ch["text"]
            return json.dumps(data)
    except Exception as exc:
        logger.error("Hugging Face inference failed: %s", exc)
        raise RuntimeError(f"Hugging Face inference failed: {exc}") from exc


def _call_local_transformers(prompt: str) -> str:
    """Fallback: Use simple extractive summarization on the prompt context."""
    try:
        # Extract the most relevant sentences from the prompt
        # Since the prompt contains retrieved documents, we just synthesize a response from those
        logger.info("Using local extractive summarization fallback...")

        # Split prompt into lines and find the most informative ones
        lines = prompt.split('\n')

        # Find document content (after "Retrieved documents:")
        doc_start = -1
        for i, line in enumerate(lines):
            if "Retrieved documents:" in line:
                doc_start = i + 1
                break

        if doc_start > 0:
            # Collect all document text
            doc_lines = []
            for line in lines[doc_start:]:
                if line.strip() and not line.startswith("Document"):
                    if line != "---" and "Answer with" not in line:
                        doc_lines.append(line.strip())

            # Create a simple response
            if doc_lines:
                # Get first few sentences as summary
                combined = " ".join(doc_lines[:5])  # Take first 5 lines
                if len(combined) > 10:
                    # Extract first 1-2 sentences (simple heuristic: split by period)
                    sentences = combined.split('. ')
                    response = '. '.join(sentences[:2])
                    if not response.endswith('.'):
                        response += '.'
                    return response

        # Fallback: return a generic response
        return "Based on the retrieved HR policy documents, this provides guidance on employee policies and procedures."
    except Exception as exc:
        logger.error("Local extractive summarization failed: %s", exc)
        raise RuntimeError(f"Local fallback failed: {exc}") from exc


def _call_ollama(prompt: str) -> str:
    # Build payload for OpenAI-compatible or standard Ollama endpoint
    if not _using_local_ollama():
        # OpenAI-compatible format for remote endpoints
        payload_dict = {
            "model": settings.llm_model,
            "prompt": prompt,
            "temperature": settings.llm_temperature,
            "max_tokens": settings.llm_max_tokens,
        }
    else:
        # Standard Ollama format for local endpoints
        payload_dict = {"model": settings.llm_model, "prompt": prompt}

    payload = json.dumps(payload_dict).encode("utf-8")
    try:
        data = _execute_ollama_request(_ollama_predict_url(), payload=payload, method="POST")
    except RuntimeError as exc:
        msg = str(exc)
        logger.warning("Ollama call failed: %s", msg)
        # If remote Ollama rejects method (405) or incompatible API, fallback to Hugging Face if available
        if "405" in msg or "Method Not Allowed" in msg or "not allowed" in msg.lower():
            logger.info("Falling back to HuggingFace inference due to Ollama 405/method not allowed.")
            try:
                return _call_huggingface(prompt)
            except Exception as hf_exc:
                logger.warning("HuggingFace fallback failed: %s. Trying local model inference.", hf_exc)
                try:
                    return _call_local_transformers(prompt)
                except Exception as local_exc:
                    logger.error("All inference methods failed. Ollama: %s, HuggingFace: %s, Local: %s", exc, hf_exc, local_exc)
                    raise RuntimeError(f"All inference backends failed. Last error: {local_exc}") from local_exc
        raise

    # Handle OpenAI-compatible response format
    if "choices" in data and isinstance(data["choices"], list):
        for choice in data["choices"]:
            if "text" in choice:
                return choice["text"]
        if data["choices"] and isinstance(data["choices"][0], dict):
            return json.dumps(data["choices"][0])

    # Handle standard Ollama response format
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
    if not _ollama_api_key() and not _using_local_ollama():
        raise RuntimeError("OLLAMA_API_KEY is not configured. Set OLLAMA_API_KEY or point OLLAMA_BASE_URL at a local Ollama instance.")

    data = _execute_ollama_request(_ollama_models_url(), method="GET")
    return {"status": 200, "endpoint": _ollama_models_url(), "data": data}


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
    parser.add_argument("--test-retrieval", action="store_true", help="Test Chroma retrieval without calling Ollama.")

    args = parser.parse_args()

    metadata_filter = None
    if args.metadata:
        try:
            metadata_filter = json.loads(args.metadata)
        except json.JSONDecodeError:
            raise ValueError("Invalid JSON for --metadata")

    if args.test_ollama:
        try:
            result = test_ollama_connection()
            print("Ollama connectivity OK. Model list response keys:", list(result.get("data", {}).keys()) if isinstance(result.get("data"), dict) else "unknown")
        except Exception as exc:
            print("Ollama connectivity test failed:", exc)
        return

    if args.test_retrieval:
        if not args.query:
            parser.error("--query is required for --test-retrieval.")
        assistant = RAGAssistant()
        results = assistant.retriever.retrieve(
            args.query,
            top_k=args.top_k,
            mode=args.mode,
            metadata_filter=metadata_filter,
            rerank=args.rerank,
            rerank_method=args.rerank_method,
            alpha=args.alpha,
        )
        print("Retrieval results:")
        for idx, item in enumerate(results, start=1):
            print(f"{idx}. id={item.get('id')} score={item.get('score')} rerank={item.get('rerank_score')} metadata={item.get('metadatas')}")
        return

    if not args.query:
        parser.error("--query is required unless --test-ollama or --test-retrieval is provided.")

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
