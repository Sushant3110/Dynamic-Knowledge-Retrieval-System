"""Optional real Sentence Transformers smoke test (loads actual all-MiniLM-L6-v2)."""

import math
import os

import pytest

from backend.app.retrieval.embeddings import clear_embedding_cache, embed_query, embed_texts

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_EMBEDDING_SMOKE") != "1",
    reason="Set RUN_EMBEDDING_SMOKE=1 to run the real SentenceTransformer model smoke test.",
)


@pytest.mark.smoke
def test_real_all_minilm_l6_v2_embeddings_smoke() -> None:
    """Verify the real all-MiniLM-L6-v2 model generates normalised 384-dim vectors."""
    clear_embedding_cache()
    vectors = embed_texts(
        [
            "Employees are entitled to 24 days of paid annual leave.",
            "Leave requests must be approved by the reporting manager.",
        ],
        model_name="all-MiniLM-L6-v2",
        device="cpu",
        batch_size=2,
    )
    query_vec = embed_query(
        "How many paid leaves do employees receive?",
        model_name="all-MiniLM-L6-v2",
        device="cpu",
    )

    assert len(vectors) == 2
    assert len(vectors[0]) == 384
    assert len(query_vec) == 384
    assert math.isclose(math.sqrt(sum(x * x for x in query_vec)), 1.0, rel_tol=1e-4)
    clear_embedding_cache()
