import json
import shutil
from pathlib import Path
from typing import Any

import bm25s

from . import config
from .validation import validate_documents

BM25_PATH: str = str(config.BM25_PATH)
IDS_FILE = "bm25s_ids.json"


class BM25Index:
    def __init__(self):
        self.bm25 = bm25s.BM25()
        self._ids: list[int] | None = None  # caché: se carga del disco una sola vez

    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        validate_documents(documents, required=("content", "id"))
        self.save(
            [document["content"] for document in documents],
            [document["id"] for document in documents],
        )

    def _load(self) -> None:
        if self._ids is None:
            self.bm25 = bm25s.BM25.load(BM25_PATH)
            self._ids = self._load_ids()

    def search(self, query: str, k: int = 1) -> list[tuple[int, float]]:
        self._load()
        if not self._ids:
            return []
        # bm25s lanza ValueError si k supera el tamaño del corpus.
        k = min(k, len(self._ids))
        tokens = bm25s.tokenize(query, stopwords="es", show_progress=False)
        positions, scores = self.bm25.retrieve(
            tokens,
            k=k,
            show_progress=False,
            return_as="tuple"
        )
        return [
            (self._ids[int(pos)], float(score))
            for pos, score in zip(positions[0], scores[0], strict=True)
            if score > 0
        ]

    def save(self, texts: list[str], ids: list[int]) -> None:
        bm25 = bm25s.BM25()
        tokens = bm25s.tokenize(texts, stopwords="es", show_progress=False)
        bm25.index(tokens, show_progress=False)
        bm25.save(BM25_PATH)
        # bm25s devuelve posiciones, no ids: se guarda el mapeo posición -> id.
        (Path(BM25_PATH) / IDS_FILE).write_text(json.dumps(ids), encoding="utf-8")
        self.bm25 = bm25
        self._ids = list(ids)

    def _load_ids(self) -> list[int]:
        return json.loads((Path(BM25_PATH) / IDS_FILE).read_text(encoding="utf-8"))

    def reset(self) -> None:
        if Path(BM25_PATH).exists():
            shutil.rmtree(BM25_PATH, ignore_errors=True)
        self._ids = None
