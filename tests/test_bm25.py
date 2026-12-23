import json

import pytest

from rag import bm25 as bm25_module
from rag.bm25 import BM25Index


@pytest.fixture
def bm25_dir(isolated_storage):
    return isolated_storage / "bm25"

def test_documentrequires_keys():
    with pytest.raises(ValueError, match="content"):
        BM25Index().add_documents([{"id": 1}])

    with pytest.raises(ValueError, match="id"):
        BM25Index().add_documents([{"content": "hola"}])

def test_save_writes_position_to_id_mapping(bm25_dir, sample_chunks):
    BM25Index().add_documents(sample_chunks)
    stored = json.loads((bm25_dir / bm25_module.IDS_FILE).read_text(encoding="utf-8"))
    assert stored == [999, 5, 42]

def test_reset_directory(bm25_dir):
    index = BM25Index()
    index.reset()

    assert not bm25_dir.exists()
    assert index._ids is None
