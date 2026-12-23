from typing import Any, Protocol

from .config import TOP_K_RETRIEVAL


class SearchIndex(Protocol):
    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        ...

    def search(self, query: Any, k: int = 1) -> list[tuple[Any, float]]:
        ...


class Retriever:
    """Búsqueda híbrida: vectorial (Qdrant local) + léxica (BM25) fusionadas con RRF."""

    def __init__(self, *indexes: SearchIndex):
        self.indexes = indexes

    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        for index in self.indexes:
            index.add_documents(documents)

    def search(self, query: str, k: int = TOP_K_RETRIEVAL) -> list[int]:
        all_results = [index.search(query, k=k) for index in self.indexes]
        doc_ranks: dict[Any, dict[str, Any]] = {}
        for idx, results in enumerate(all_results):
            for rank, (doc_id, _) in enumerate(results):
                if doc_id not in doc_ranks:
                    doc_ranks[doc_id] = {
                        "doc_id": doc_id,
                        "ranks": [float("inf")] * len(self.indexes),
                    }
                doc_ranks[doc_id]["ranks"][idx] = rank + 1

        def calc_rrf_score(ranks: list[float], k_rrf: int = 60) -> float:
            return sum(1.0 / (k_rrf + r) for r in ranks if r != float("inf"))

        scored_docs: list[tuple[Any, float]] = [
            (ranks["doc_id"], calc_rrf_score(ranks["ranks"]))
            for ranks in doc_ranks.values()
        ]
        filtered_docs = [
            (doc, score) for doc, score in scored_docs if score > 0
        ]
        filtered_docs.sort(key=lambda x: x[1], reverse=True)

        return [int(id) for id, _ in filtered_docs][:k]
