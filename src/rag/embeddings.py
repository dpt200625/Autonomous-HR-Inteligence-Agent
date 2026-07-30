from __future__ import annotations

import logging
import hashlib
import re
from functools import lru_cache
from typing import Iterable

import numpy as np

from src.config import settings

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None

logger = logging.getLogger(__name__)
_FAILED_MODELS: set[tuple[str, str | None]] = set()


@lru_cache(maxsize=2)
def _load_model(model_name: str, token: str | None, local_files_only: bool):
    if SentenceTransformer is None:
        return None
    kwargs = {"local_files_only": local_files_only}
    if token:
        kwargs["token"] = token
    return SentenceTransformer(model_name, **kwargs)


def _fallback_embedding(text: str) -> list[float]:
    """Return a deterministic, dependency-free hashing-vector embedding."""
    vector = np.zeros(384, dtype=float)
    tokens = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % len(vector)
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = np.linalg.norm(vector)
    if norm:
        vector /= norm
    return vector.tolist()


def embed_texts(
    texts: Iterable[str],
    model_name: str,
    batch_size: int,
) -> list[list[float]]:
    """Compute embeddings for a list of text chunks.

    Falls back to deterministic hashing-vector embeddings if the model is unavailable.
    """
    clean_texts = [text for text in texts if text and text.strip()]
    if not clean_texts:
        return []

    if SentenceTransformer is None:
        logger.warning(
            "sentence-transformers is not installed. Falling back to hashing-vector embeddings."
        )
        return [_fallback_embedding(text) for text in clean_texts]

    model_key = (model_name, settings.hf_token)
    if model_key in _FAILED_MODELS:
        return [_fallback_embedding(text) for text in clean_texts]

    try:
        model = _load_model(model_name, settings.hf_token, settings.embedding_local_files_only)
        embeddings = model.encode(
            clean_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        if hasattr(embeddings, "tolist"):
            return embeddings.tolist()
        return [list(map(float, vec)) for vec in embeddings]
    except Exception as exc:
        _FAILED_MODELS.add(model_key)
        logger.warning(
            "Failed to load HuggingFace embedding model '%s': %s. Falling back to hashing-vector embeddings.",
            model_name,
            exc,
        )
        return [_fallback_embedding(text) for text in clean_texts]
