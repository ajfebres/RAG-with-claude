import pytest

from rag.bm25 import BM25Index
from rag.retriever import Retriever


@pytest.fixture
def ids(sample_chunks):
    """Ids de sample_chunks en su orden: [999, 5, 42]."""
    return [chunk["id"] for chunk in sample_chunks]

@pytest.mark.parametrize("position", [0, 1, 2])
def test_hybrid_search_with_real_indexes_finds_each_sample_chunk(
    position, isolated_storage, qdrant_index, sample_chunks
):
    """Integración: sample_chunks por Qdrant (falso) + BM25 real, fusionados con RRF."""
    retriever = Retriever(qdrant_index, BM25Index())
    retriever.add_documents(sample_chunks)

    expected = sample_chunks[position]
    result = retriever.search(expected["content"], k=3)

    assert result[0] == expected["id"]
    assert set(result) <= {chunk["id"] for chunk in sample_chunks}
