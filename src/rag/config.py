from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Routes
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
STORAGE_DIR = ROOT / "storage"
QDRANT_PATH = STORAGE_DIR / "qdrant"
BM25_PATH = STORAGE_DIR / "bm25"

# Qdrant
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
EMBEDDING_DIM = 1024  # dimensión de EMBEDDING_MODEL; debe coincidir con él

# Recuperación
TOP_K_RETRIEVAL = 5   # candidatos por cada método (vectorial y BM25)

# Generation
MAX_TOKENS = 8000  # tokens máximos de salida por respuesta
LLM_MODEL = "claude-sonnet-5-5"  # modelo de lenguaje para generación de respuestas
