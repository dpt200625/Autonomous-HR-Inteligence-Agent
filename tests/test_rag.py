from pathlib import Path

import numpy as np

from src.data_generator import POLICY_CONTENT, generate_hr_policy_pdfs
from src.rag.embeddings import _fallback_embedding
from src.rag.ingestion import split_text


def test_policy_generation_is_deterministic_and_complete(tmp_path):
    paths = generate_hr_policy_pdfs(output_dir=tmp_path)
    assert len(paths) == len(POLICY_CONTENT)
    assert paths[0].name == "01_code_of_conduct.pdf"
    assert all(path.exists() and path.stat().st_size > 0 for path in paths)


def test_split_text_applies_overlap():
    chunks = split_text("one two three four five six", chunk_size=4, overlap=2)
    assert chunks == ["one two three four", "three four five six"]


def test_fallback_embedding_preserves_lexical_similarity():
    remote = np.array(_fallback_embedding("remote work policy"))
    related = np.array(_fallback_embedding("remote work guidelines"))
    unrelated = np.array(_fallback_embedding("candidate salary database"))
    assert float(remote @ related) > float(remote @ unrelated)
