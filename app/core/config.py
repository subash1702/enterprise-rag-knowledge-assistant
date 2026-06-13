from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_embedding_model: str = Field(default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL")
    mongodb_uri: str = Field(default="mongodb://localhost:27017", alias="MONGODB_URI")
    mongodb_db: str = Field(default="enterprise_rag", alias="MONGODB_DB")
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    sqlite_path: str = Field(default="data/enterprise.db", alias="SQLITE_PATH")
    vector_index_dir: str = Field(default="data/index", alias="VECTOR_INDEX_DIR")
    raw_docs_dir: str = Field(default="data/raw", alias="RAW_DOCS_DIR")
    api_base_url: str = Field(default="http://localhost:8000", alias="API_BASE_URL")
    similarity_threshold: float = Field(default=0.25, alias="SIMILARITY_THRESHOLD")
    top_k: int = Field(default=8, alias="TOP_K")
    rerank_top_k: int = Field(default=5, alias="RERANK_TOP_K")
    use_fake_embeddings: bool = Field(default=False, alias="USE_FAKE_EMBEDDINGS")

    @property
    def index_path(self) -> Path:
        return Path(self.vector_index_dir)

    @property
    def raw_docs_path(self) -> Path:
        return Path(self.raw_docs_dir)


@lru_cache
def get_settings() -> Settings:
    return Settings()
