from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INDEX_DIR = PROJECT_ROOT / "indexes"
EVAL_DIR = DATA_DIR / "eval"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    llm_api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_api_key: str = ""
    llm_model: str = "qwen3.7-plus"

    embedding_api_base: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-v3"
    embedding_batch_size: int = 10
    use_local_embedding: bool = True
    use_fallback_embedding: bool = True
    local_embedding_model: str = "BAAI/bge-small-zh-v1.5"

    chunk_size: int = 400
    chunk_overlap: int = 80
    semantic_threshold: float = 0.82
    top_k_recall: int = 30
    top_k_rerank: int = 10
    rerank_score_threshold: float = 0.3
    use_reranker: bool = False
    agent_max_iterations: int = 5
    eval_sample_limit: int = 10

    database_url: str = f"sqlite:///{BASE_DIR / 'tcm_rag.db'}"
    cors_origins: str = "http://localhost:3008,http://127.0.0.1:3008"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
