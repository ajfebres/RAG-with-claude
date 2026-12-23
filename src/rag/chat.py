from collections.abc import Iterator
from typing import Any

import anthropic
from anthropic.types import Message

from .config import MAX_TOKENS

SYSTEM_PROMPT = (
    "Eres un asistente que responde SOLO con la información de los documentos "
    "proporcionados. Si la respuesta no está en ellos, dilo claramente sin "
    "inventar o suponer nada. Cita las fuentes con el formato [n]. "
    "Responde en el mismo idioma de la pregunta."
)


class Chat:
    def __init__(self):
        self.client = anthropic.Anthropic()
        self.messages: list[dict[str, Any]] = []

    def add_user_message(self, message: str | Message) -> None:
        user_message = {
            "role": "user",
            "content": message.content if isinstance(message, Message) else message
        }
        self.messages.append(user_message)

    def add_assistant_message(self, message: str | Message) -> None:
        assistant_message = {
            "role": "assistant",
            "content": message.content if isinstance(message, Message) else message,
        }
        self.messages.append(assistant_message)

    def chat(
        self,
        stop_sequences: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[str]:
        params: dict[str, Any] = {
            "model": "claude-sonnet-5-5",
            "max_tokens": MAX_TOKENS,
            "messages": self.messages,
            "system": SYSTEM_PROMPT
        }

        if stop_sequences:
            params["stop_sequences"] = stop_sequences
        if tools:
            params["tools"] = tools

        with self.client.messages.stream(**params) as stream:
            yield from stream.text_stream
