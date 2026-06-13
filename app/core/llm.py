from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.embeddings import Embeddings
from app.core.config import get_settings


class FakeDeterministicEmbeddings(Embeddings):
    """Small deterministic embedding class for local tests without an API key."""

    size: int = 64

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for index, char in enumerate(text.lower()):
            vector[(ord(char) + index) % self.size] += 1.0
        norm = sum(value * value for value in vector) ** 0.5 or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings() -> Embeddings:
    settings = get_settings()
    if settings.use_fake_embeddings or not settings.openai_api_key:
        return FakeDeterministicEmbeddings()
    return OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key)


def get_chat_model() -> ChatOpenAI:
    settings = get_settings()
    return ChatOpenAI(model=settings.openai_model, temperature=0.1, api_key=settings.openai_api_key)
