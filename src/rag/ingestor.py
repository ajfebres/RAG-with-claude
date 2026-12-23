import hashlib
import re
from pathlib import Path


def make_chunk_id(source: str, content: str) -> int:
    """Id estable derivado del archivo y del contenido, no del orden de ingesta."""
    digest = hashlib.sha256(f"{source}\0{content}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1  # entero positivo de 63 bits


class Ingestor:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir

    def load_documents(self) -> list[dict]:
        """Lee los .md del directorio y devuelve dicts con 'source' y 'text'."""
        documents: list[dict] = []

        for path in sorted(self.data_dir.rglob("*")):
            suffix = path.suffix.lower()
            if suffix != ".md":
                continue
            text = path.read_text(encoding="utf-8")
            if text.strip():
                documents.append({"source": path.name, "text": text})

        return documents

    def chunk_text(self, text: str) -> list[str]:
        return re.split(pattern = r"\n## ", string=text)

    def build_chunks(self, documents: list[dict]) -> list[dict]:
        chunks: list[dict] = []
        seen: set[int] = set()
        for document in documents:
            for piece in self.chunk_text(document["text"]):
                chunk_id = make_chunk_id(document["source"], piece)
                if chunk_id in seen:
                    continue  # mismo archivo y mismo contenido: no duplicar
                seen.add(chunk_id)
                chunks.append(
                    {
                        "id": chunk_id,
                        "source": document["source"],
                        "content": piece
                    }
                )
        return chunks
