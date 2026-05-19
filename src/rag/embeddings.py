from __future__ import annotations

import logging
from typing import Iterable

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None

logger = logging.getLogger(__name__)


def embed_texts(
    texts: Iterable[str],
    model_name: str,
    batch_size: int,
) -> list[list[float]]:
    """Compute embeddings for a list of text chunks.

    Falls back to random embeddings if the sentence-transformers model is unavailable.
    """
    clean_texts = [text for text in texts if text and text.strip()]
    if not clean_texts:
        return []

    if SentenceTransformer is None:
        logger.warning(
            "sentence-transformers is not installed. Falling back to deterministic random embeddings."
        )
        return [np.random.default_rng(42).random(384).tolist() for _ in clean_texts]

    try:
        model = SentenceTransformer(model_name)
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
        logger.warning(
            "Failed to load HuggingFace embedding model '%s': %s. Falling back to random embeddings.",
            model_name,
            exc,
        )
        return [np.random.default_rng(42).random(384).tolist() for _ in clean_texts]
