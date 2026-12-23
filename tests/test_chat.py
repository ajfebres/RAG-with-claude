import pytest

from rag.chat import Chat


class FakeStream:
    def __init__(self, fragments):
        self.text_stream = iter(fragments)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeAnthropic:
    """Sustituto del cliente de Anthropic: registra los parámetros y devuelve fragmentos fijos."""

    def __init__(self, fragments=("Hola", " mundo")):
        self.calls = []
        self._fragments = fragments
        self.messages = self

    def stream(self, **params):
        self.calls.append(params)
        return FakeStream(self._fragments)


@pytest.fixture
def fake_api(monkeypatch):
    fake = FakeAnthropic()
    monkeypatch.setattr("rag.chat.anthropic.Anthropic", lambda: fake)
    return fake

def test_chat_yields_text_fragments(fake_api):
    chat = Chat()
    chat.add_user_message("hola")
    assert list(chat.chat()) == ["Hola", " mundo"]


def test_stored_messages(fake_api):
    chat = Chat()
    chat.add_user_message("pregunta")
    chat.add_assistant_message("respuesta")
    assert chat.messages == [
        {"role": "user", "content": "pregunta"},
        {"role": "assistant", "content": "respuesta"},
    ]
