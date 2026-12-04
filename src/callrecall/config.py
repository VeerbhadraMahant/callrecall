from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://callrecall:callrecall@localhost:5433/callrecall"
    pool_min_size: int = 4
    pool_max_size: int = 16
    pool_timeout: float = 5.0

    # retrieval
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"
    embed_batch_size: int = 256
    batch_max_size: int = 64
    batch_max_wait_ms: float = 3.0
    cache_size: int = 10_000
    candidates_n: int = 50
    rerank_m: int = 20
    ef_search: int = 64
    warmup: bool = True
