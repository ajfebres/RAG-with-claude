from pathlib import Path

from rag.ingestor import Ingestor


def test_chunk_text():
    ingestor = Ingestor(Path("."))
    assert ingestor.chunk_text(
        "intro\n## Sección A\nTexto de sección A\n## Sección B\nTexto Sección B"
    ) == ["intro", "Sección A\nTexto de sección A", "Sección B\nTexto Sección B"]

def test_count_chunks():
    docs = [
        {"source": "a.md", "text": "intro\n## Sección A\nx"},
        {"source": "b.md", "text": "intro\n## Sección A\nx"},
    ]
    chunks = Ingestor(Path(".")).build_chunks(docs)
    assert len(chunks) == 4
    assert len({c["id"] for c in chunks}) == 4
