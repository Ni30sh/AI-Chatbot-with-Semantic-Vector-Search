import pytest
import numpy as np
from langchain_core.documents import Document

import rag_core


class FakeEmbedder:
    def encode(self, texts):
        return [[float(len(text)), 1.0] for text in texts]


class FixedQueryEmbedder:
    def encode(self, texts):
        return np.array([[2.0, 0.0]], dtype=np.float32)


def test_uploading_documents_with_same_chunk_count_keeps_both(tmp_path):
    store = rag_core.VectorStore("test_upload_ids", tmp_path)

    first = [Document(page_content="first document", metadata={"source": "first.txt"})]
    second = [Document(page_content="other document", metadata={"source": "second.txt"})]

    assert rag_core.add_documents_to_store(store.collection, first, FakeEmbedder()) == 1
    assert rag_core.add_documents_to_store(store.collection, second, FakeEmbedder()) == 1

    assert store.count() == 2
    assert set(store.collection.get(include=["documents"])["documents"]) == {
        "first document",
        "other document",
    }


def test_retrieve_reports_cosine_similarity_not_transformed_l2_distance(tmp_path):
    store = rag_core.VectorStore("test_similarity", tmp_path)
    store.add(
        ids=["same-direction"],
        documents=["matching document"],
        metadatas=[{"source": "matching.txt"}],
        embeddings=[[1.0, 0.0]],
    )

    result = rag_core.retrieve(store, FixedQueryEmbedder(), "matching", top_k=1)[0]

    assert result["similarity"] == 1.0
    assert result["distance"] == 1.0


def test_reindex_clears_stale_vectors_when_no_documents_exist(monkeypatch, tmp_path):
    store = rag_core.VectorStore("test_empty_reindex", tmp_path)
    store.add(
        ids=["stale"],
        documents=["old document"],
        metadatas=[{"source": "old.txt"}],
        embeddings=[[1.0, 0.0]],
    )
    monkeypatch.setattr(rag_core, "find_documents", lambda: [])

    rag_core.build_or_update_index(FakeEmbedder(), store)

    assert store.count() == 0


def test_failed_reindex_preserves_existing_vectors(monkeypatch, tmp_path):
    store = rag_core.VectorStore("test_failed_reindex", tmp_path)
    store.add(
        ids=["existing"],
        documents=["existing document"],
        metadatas=[{"source": "existing.txt"}],
        embeddings=[[1.0, 0.0]],
    )
    monkeypatch.setattr(
        rag_core,
        "find_documents",
        lambda: [Document(page_content="replacement document", metadata={})],
    )

    def fail_add(**kwargs):
        raise RuntimeError("simulated Chroma failure")

    monkeypatch.setattr(store, "add", fail_add)
    with pytest.raises(RuntimeError, match="simulated Chroma failure"):
        rag_core.build_or_update_index(FakeEmbedder(), store)

    assert store.collection.get(include=["documents"])["documents"] == [
        "existing document"
    ]
