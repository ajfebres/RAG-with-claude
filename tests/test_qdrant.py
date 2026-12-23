import pytest

from rag.qdrant import QdrantIndex


def test_add_documents_requires_content(isolated_storage):
    with pytest.raises(TypeError):
        QdrantIndex().add_documents(["no soy dict"])

    with pytest.raises(TypeError):
        QdrantIndex().add_documents([{"id": 1, "source": "a.md", "content": 123}])


def test_search_finds_exact_text(qdrant_index, sample_chunks):
    qdrant_index.add_documents(sample_chunks)

    ids = [point_id for point_id, _ in qdrant_index.search(sample_chunks[1]["content"], k=1)]
    assert ids == [5]

    records = qdrant_index.retrieve(ids)
    assert records[0].payload["source"] == "settings.md"
    assert records[0].payload["content"] == sample_chunks[1]["content"]

