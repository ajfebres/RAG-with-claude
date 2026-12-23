from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from .config import EMBEDDING_MODEL


class Embedder:
    def __init__(self):
        self.embedder = TextEmbedding(model_name=EMBEDDING_MODEL)

    def embed(self, texts: list[str] | str) -> list[np.ndarray]:
        return list(self.embedder.embed(texts))


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
