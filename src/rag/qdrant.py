from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, Record, VectorParams

from .config import COLLECTION_NAME, EMBEDDING_DIM, QDRANT_PATH
from .embedder import get_embedder
from .validation import validate_documents


class QdrantIndex:
    def __init__(self):
        self.client = QdrantClient(path=str(QDRANT_PATH))

    def close(self) -> None:
        self.client.close()

    def create_collection(self) -> None:
        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )

    def reset(self) -> None:
        if self.client.collection_exists(COLLECTION_NAME):
            self.client.delete_collection(COLLECTION_NAME)
        self.create_collection()

    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        validate_documents(documents, required=("content", "id", "source"))
        vectors = get_embedder().embed([document["content"] for document in documents])
        points = [
            PointStruct(
                id=document["id"],
                vector=np.asarray(vector, dtype=float).tolist(),
                payload={"source": document["source"], "content": document["content"]},
            )
            for vector, document in zip(vectors, documents, strict=True)
        ]
        self.client.upsert(collection_name=COLLECTION_NAME, points=points)

    def search(self, query: str, k: int = 1) -> list[tuple[int, float]]:
        query_vector = get_embedder().embed(query)[0].tolist()
        result = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=k,
        )
        return [(int(point.id), point.score) for point in result.points]

    def retrieve(self, ids: list[int]) -> list[Record]:
        return self.client.retrieve(
            collection_name=COLLECTION_NAME,
            ids=ids,
            with_vectors=False,
            with_payload=True,
        )
