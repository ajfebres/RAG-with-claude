# RAG-with-claude

Asistente de preguntas y respuestas sobre tus propios documentos, por consola. Combina búsqueda vectorial y léxica, fusiona los resultados y genera respuestas citadas con Claude.

- **Búsqueda híbrida:** vectores densos (Qdrant local) + BM25, fusionados con *Reciprocal Rank Fusion*.
- **Respuestas con fuentes:** cada afirmación cita el documento que la respalda, con streaming en tiempo real.
- **Sin servicios externos para la búsqueda:** índices locales en disco. Solo la generación llama a la API de Anthropic.

## Arquitectura

```mermaid
flowchart LR
    A[data/raw/*.md] --> B[Ingestor<br/>split por sección ##]
    B --> C[Embeddings<br/>fastembed]
    B --> D[Índice BM25<br/>bm25s]
    C --> E[(Qdrant local)]
    Q[Pregunta] --> E
    Q --> D
    E --> F[RRF<br/>fusión]
    D --> F
    F --> G[Contexto<br/>documentos numerados]
    G --> H[Claude<br/>respuesta con citas]
```

### Decisiones de diseño

- **Chunks por sección `##`.** Cada sección de un `.md` es un chunk. Es simple y predecible, y las secciones suelen tener un tema propio.
- **Ids estables.** El id de un chunk es un hash de su archivo y de su contenido, no su posición. Reingestar produce los mismos ids, y los chunks duplicados se omiten.
- **Reconstrucción completa en cada ingesta.** `rag ingest` borra y recrea ambos índices. Así Qdrant y BM25 nunca quedan desincronizados ni con chunks obsoletos.
- **Mapeo explícito en BM25.** `bm25s` devuelve posiciones, no ids. El índice guarda un `bm25s_ids.json` que traduce cada posición al id real, para que RRF pueda fusionar ambos resultados.
- **Qdrant en modo local.** No hace falta levantar un servidor: la colección vive en `storage/qdrant`.
- **Un solo cliente y un solo modelo por proceso.** El modelo de embeddings y el índice BM25 se cargan una vez y se reutilizan en cada pregunta.

## Requisitos

- Python 3.11 o superior
- Una API key de Anthropic
- Unos pocos GB de espacio libre para el modelo de embeddings (se descarga en la primera ingesta)

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # ".[dev]" añade pytest, ruff y mypy
cp .env.example .env             # y reemplaza el valor de ANTHROPIC_API_KEY
```

## Uso

1. Copia tus documentos en formato Markdown (`.md`) en `data/raw/`. Solo se leen archivos `.md`; los vacíos se ignoran.
2. Indexa los documentos:
   ```bash
   rag ingest
   ```
3. Haz preguntas:
   ```bash
   rag chat
   ```
   Escribe tu pregunta y pulsa Enter. Para salir, escribe `salir`, `exit`, `quit` o `q`, o pulsa Ctrl+C.

`rag` también puede invocarse como `python -m rag ingest` y `python -m rag chat`.

Cada respuesta termina con la lista de fuentes numeradas (`[1]`, `[2]`…), que corresponden a los números citados en el texto.

## Configuración

Los parámetros están en `src/rag/config.py`:

| Parámetro | Valor | Qué controla |
|---|---|---|
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-large` | Modelo de embeddings (fastembed) |
| `EMBEDDING_DIM` | `1024` | Dimensión de los vectores. Debe coincidir con el modelo |
| `TOP_K_RETRIEVAL` | `5` | Candidatos que devuelve cada índice antes de fusionar |
| `MAX_TOKENS` | `2048` | Longitud máxima de cada respuesta |

La constante de RRF (`RRF_K = 60`) está en `src/rag/retriever.py`. El modelo de Claude se define en `src/rag/chat.py`.

Si cambias el modelo de embeddings, cambia también `EMBEDDING_DIM` y vuelve a ejecutar `rag ingest`: la colección de Qdrant se recrea con la nueva dimensión.

## Pruebas y calidad de código

```bash
pytest           # tests unitarios e integración ligera (sin red ni API)
ruff check src tests
mypy             # revisa src/rag según pyproject.toml
```

Los tests usan un embedder falso y directorios temporales. No llaman a la API de Anthropic, no descargan el modelo y no tocan `storage/`.

## Estructura

```
src/rag/
├── cli.py          # comandos ingest y chat
├── ingestor.py     # lectura de .md, división en chunks e ids estables
├── embedder.py     # modelo de embeddings (carga única)
├── qdrant.py       # índice vectorial en Qdrant local
├── bm25.py         # índice léxico BM25 con mapeo posición -> id
├── retriever.py    # búsqueda híbrida y fusión RRF
├── context.py      # construcción del prompt con documentos numerados
├── chat.py         # cliente de Claude con streaming
├── validation.py   # validación de documentos antes de indexar
└── config.py       # rutas y parámetros
tests/              # pytest
data/raw/           # tus documentos fuente
storage/            # índices generados (ignorado por git)
```

## Limitaciones

- Solo se indexan archivos `.md`.
- El chat responde cada pregunta de forma independiente: no guarda historial entre preguntas.
- No hay reranking: el orden final lo decide únicamente la fusión RRF.
- Los chunks se dividen solo por secciones `##`. Una sección muy larga produce un único chunk grande.
- La calidad del retrieval todavía no está medida con un conjunto de preguntas de referencia.

## Próximos pasos

- Evaluación de recuperación (recall@k y MRR) sobre un conjunto de preguntas de referencia.
- Chunking más fino: límite de tamaño y solape entre chunks.
- Reranking opcional sobre los candidatos fusionados.
- Historial de conversación en `rag chat`.

## Licencia

MIT. Ver [LICENSE](LICENSE).
