"""Central configuration, read from environment variables and .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All tunable values live here so experiments are reproducible."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    llm_model: str = "qwen3.5:4b"
    ollama_host: str = "http://localhost:11434"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    chunk_size: int = Field(256, gt=0, le=512, description="Tokens per chunk")
    chunk_overlap: int = Field(40, ge=0, description="Tokens shared by neighbours")
    top_k: int = Field(20, gt=0, description="Candidates from the first search")
    rerank_top_n: int = Field(5, gt=0, description="Chunks kept after reranking")
    max_recovery_attempts: int = Field(2, ge=0)
    log_level: str = "INFO"

    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    eval_dir: Path = PROJECT_ROOT / "data" / "eval"
    log_dir: Path = PROJECT_ROOT / "logs"

    @model_validator(mode="after")
    def check_consistency(self) -> "Settings":
        """Reject combinations that cannot work."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.rerank_top_n > self.top_k:
            raise ValueError("RERANK_TOP_N cannot exceed TOP_K")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return one shared Settings instance."""
    return Settings()
