from collections.abc import Iterable
from typing import Any


def validate_documents(documents: Iterable[Any], required: tuple[str, ...]) -> None:
    """Valida una lista de documentos antes de indexarlos.

    Cada elemento debe ser un dict con las claves de `required`, y `content` debe ser str.
    Lanza TypeError o ValueError con un mensaje que indica el índice del documento.
    """
    for i, document in enumerate(documents):
        if not isinstance(document, dict):
            raise TypeError(f"Document at index {i} must be a dictionary.")
        for key in required:
            if key not in document:
                raise ValueError(f"Document at index {i} must contain a '{key}' key.")
        if "content" in required and not isinstance(document["content"], str):
            raise TypeError(f"Document 'content' at index {i} must be a string.")
