from typing import Any


def build_context(chunks: list[Any], question: str) -> str:
    # Numeración 1..n: el mismo orden que la lista "Fuentes" que imprime cli.py.
    joined_docs = "\n".join(
        [
            f"""
                <document index="{i}">
                <source>{chunk.payload["source"]}</source>
                <document_content>{chunk.payload["content"]}</document_content>
                </document>
            """
            for i, chunk in enumerate(chunks, start=1)
        ]
    )
    prompt = f"""
        Responde a la pregunta del usuario usando únicamente los documentos siguientes.
        Cita cada afirmación con el número del documento que la respalda, por ejemplo [1] o [2].

        Esta es la pregunta del usuario:
        <question>
            {question}
        </question>

        Estos son los documentos:
        <documents>
            {joined_docs}
        </documents>
    """
    return prompt
