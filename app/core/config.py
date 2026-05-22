"""Application configuration loaded from environment variables."""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed application settings sourced from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    service_name: str = Field(default="retriever-pipeline")
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    http_timeout_seconds: float = Field(default=30.0)

    # Database
    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/rag"
    )

    # Embedding model (hosted; OpenAI-compatible /embeddings endpoint).
    # NVIDIA's variant additionally requires ``input_type`` and accepts an
    # ``encoding_format`` / ``truncate`` field.
    embedding_api_url: str = Field(
        default="https://integrate.api.nvidia.com/v1/embeddings"
    )
    embedding_model: str = Field(default="nvidia/llama-3.2-nv-embedqa-1b-v2")
    embedding_dim: int = Field(default=1024)
    embedding_api_key: str = Field(default="")
    # NVIDIA-style extras. Set ``embedding_input_type`` to empty string to omit
    # these fields entirely (e.g. when talking to a plain OpenAI endpoint).
    embedding_input_type: str = Field(default="query")  # "query" | "passage"
    embedding_encoding_format: str = Field(default="float")
    embedding_truncate: str = Field(default="NONE")  # "NONE" | "START" | "END"

    # Reranker model (LOCAL cross-encoder via sentence-transformers).
    # ``rerank_model`` is either a HF repo id (downloaded on first use) or a
    # local filesystem path that already contains the model weights.
    rerank_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    rerank_device: str = Field(default="cpu")  # "cpu", "cuda", or "mps"
    rerank_max_length: int = Field(default=512)

    # Answer synthesis model (hosted; OpenAI-compatible /chat/completions)
    answer_synthesis_api_url: str = Field(
        default="https://integrate.api.nvidia.com/v1/chat/completions"
    )
    answer_synthesis_model: str = Field(
        default="nvidia/llama-3.1-nemotron-nano-vl-8b-v1"
    )
    answer_synthesis_api_key: str = Field(default="")

    assistant_id: str = Field(default="retrieval-service-assistant")

    # Retrieval parameters
    hybrid_topk_per_leg: int = Field(default=20)
    rrf_k: int = Field(default=60)
    rerank_topn: int = Field(default=5)
    cache_sim_threshold: float = Field(default=0.97)

    # Resiliency
    max_retries: int = Field(default=3)
    retry_base_delay_seconds: float = Field(default=0.5)

    # Circuit breaker
    cb_fail_max: int = Field(default=5)
    cb_reset_timeout: int = Field(default=30)

    # Langfuse
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="https://cloud.langfuse.com")
    langfuse_enabled: bool = Field(default=False)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
