import argparse
import os
import sys

from .bm25 import BM25Index
from .chat import Chat
from .config import DATA_DIR, LLM_MODEL
from .context import build_context
from .ingestor import Ingestor
from .qdrant import QdrantIndex
from .retriever import Retriever

EXIT_WORDS = {"salir", "exit", "quit", "q"}


def cmd_ingest() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ingestor = Ingestor(DATA_DIR)
    documents = ingestor.load_documents()
    if not documents:
        print(f"No se encontraron documentos (.md) en {DATA_DIR}")
        return 1

    chunks = ingestor.build_chunks(documents)
    print(f"{len(documents)} documentos -> {len(chunks)} chunks")
    print("Generando embeddings e índices (la primera vez descarga el modelo)...")

    qdrant_index = QdrantIndex()
    bm25_index = BM25Index()
    try:
        qdrant_index.reset()
        bm25_index.reset()
        retriever = Retriever(qdrant_index, bm25_index)
        retriever.add_documents(chunks)
    finally:
        qdrant_index.close()
    print("Índice creado correctamente. Ya puedes ejecutar: rag chat")
    return 0


def cmd_chat() -> int:
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("Falta ANTHROPIC_API_KEY. Copia .env.example a .env y complétalo.")
        return 1

    qdrant_index = QdrantIndex()
    bm25_index = BM25Index()
    retriever = Retriever(qdrant_index, bm25_index)
    print("RAG listo. Escribe tu pregunta ('salir' para terminar).\n")

    try:
        while True:
            try:
                question = input("Pregunta> ").strip()
            except EOFError:
                break
            if not question:
                continue
            if question.lower() in EXIT_WORDS:
                break

            chunks_ids = retriever.search(question)
            chunks = qdrant_index.retrieve(chunks_ids)
            print("\nRespuesta:\n")
            chat = Chat(model=LLM_MODEL)
            message = build_context(chunks, question)
            chat.add_user_message(message)
            for fragment in chat.chat():
                print(fragment, end="", flush=True)

            print("\n\nFuentes:")
            for i, chunk in enumerate(chunks, start=1):
                source = (chunk.payload or {})["source"]
                print(f"[{i}] from:{source} \n")
    except KeyboardInterrupt:
        print("\nSesión interrumpida.")
    finally:
        qdrant_index.close()

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rag", description="RAG híbrido con Claude por consola"
    )
    parser.add_argument(
        "command",
        choices=["ingest", "chat"],
        help="ingest: indexa data/raw | chat: conversa con tus documentos",
    )
    args = parser.parse_args()

    handlers = {"ingest": cmd_ingest, "chat": cmd_chat}
    sys.exit(handlers[args.command]())
