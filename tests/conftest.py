"""Fixtures compartidas. Ningún test usa red, la API de Anthropic ni el modelo real de fastembed."""
import hashlib

import numpy as np
import pytest

from rag import bm25 as bm25_module
from rag import qdrant as qdrant_module
from rag.config import EMBEDDING_DIM
from rag.qdrant import QdrantIndex


class FakeEmbedder:
    """Vectores de 384 dims deterministas: el mismo texto produce siempre el mismo vector."""

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return [_vector(text) for text in texts]


def _vector(text: str) -> np.ndarray:
    # fastembed devuelve arrays de numpy (el código llama a .tolist() sobre ellos).
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
    raw = np.random.default_rng(seed).standard_normal(EMBEDDING_DIM)
    return (raw / np.linalg.norm(raw)).astype(np.float32)


@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    """Redirige Qdrant y BM25 a tmp_path y sustituye el embedder por el falso."""
    monkeypatch.setattr(qdrant_module, "QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setattr(bm25_module, "BM25_PATH", str(tmp_path / "bm25"))
    monkeypatch.setattr(qdrant_module, "get_embedder", lambda: FakeEmbedder())
    return tmp_path


@pytest.fixture
def sample_chunks():
    return [
        {"id": 999, "source": "migration.md", "content": "migración de versiones"},
        {"id": 5, "source": "settings.md", "content": "configuración de impuestos y certificados"},
        {
            "id": 42,
            "source": "settings.md",
            "content": "pasos para habilitar facturación electrónica",
        },
    ]


@pytest.fixture
def qdrant_index(isolated_storage):
    index = QdrantIndex()
    index.reset()
    yield index
    index.close()
